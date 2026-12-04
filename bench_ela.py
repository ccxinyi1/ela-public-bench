# ELA 公开基准迁移实验 (12-04): iTransformer vs +ELA(交替闭式锚) vs RLinear参照
# 协议: Autoformer正典切分(ETTh 8640/2880/2880小时, ETTm 34560/11520/11520十五分钟), seq=96, H∈{96,192,336,720}
# 归一: dataset级z标准化(train段拟合)——Autoformer/Informer评测正典(inverse=False), 指标=该z空间MSE/MAE
# ELA: 锚=Linear(96C→C*H)读展平z窗, t=0闭式岭初始化(α=1中心化)+requires_grad=False+每epoch对深度残差重解
#   变体: ELA_FREEZE=1 锚冻结(隔离重解干扰) | ELA_GATE=1 锚输出乘零init门(起点≡base, gra式)
# 用法: env DATA=etth1 H=96 ARM=base|ela|rlinear SEED=0 [ELA_FREEZE|ELA_GATE] python -I bench_ela.py
import os, json, time, sys
import numpy as np

DATA=os.environ['DATA']; H=int(os.environ['H']); ARM=os.environ['ARM']; SEED=int(os.environ.get('SEED','0'))
ELA_FREEZE=os.environ.get('ELA_FREEZE')=='1'
ELA_GATE=os.environ.get('ELA_GATE')=='1'
ELA_TIED=os.environ.get('ELA_TIED')=='1'  # 通道共享锚: W(S,C,H)每通道独立线性映射, 闭式解规模与C无关
ELA_EVERY=int(os.environ.get('ELA_EVERY','1'))  # 每N个epoch重解一次(ECL大矩阵省时)
SMOKE=os.environ.get('SMOKE')=='1'  # CPU冒烟: 400窗2epoch
REARF=float(os.environ.get('REARF','0.2'))  # elarv后窗哨兵占比(时间尾段)
SEQ=96; D=512; EL=2; LR=1e-3; BS=int(os.environ.get('BS','256')); EPMAX=100; PAT=10; ALPHA=float(os.environ.get('ELA_ALPHA','1.0'))
np.random.seed(SEED); t0=time.time()

# ---------- 数据 (Autoformer正典切分) ----------
raw=np.genfromtxt(f'data/{DATA}.csv',delimiter=',',skip_header=1)[:,1:].astype(np.float32)
if DATA in ('weather','illness','ecl'):
    # iTransformer custom-data协议: ratio 0.7/0.1/0.2 (边界回退SEQ)
    n=len(raw); num_train=int(n*0.7); num_test=int(n*0.2); num_val=n-num_train-num_test
elif DATA.startswith('etth'):
    num_train=12*30*24; num_val=4*30*24; num_test=4*30*24
else:
    num_train=12*30*24*4; num_val=4*30*24*4; num_test=4*30*24*4
b1=[0, num_train-SEQ, num_train+num_val-SEQ]
b2=[num_train, num_train+num_val, num_train+num_val+num_test]
C=raw.shape[1]
def windows(r1,r2,cap=0):
    idx=np.arange(r1, r2-SEQ-H+1)
    if cap: idx=idx[:cap]
    X=np.stack([raw[i:i+SEQ] for i in idx])
    Y=np.stack([raw[i+SEQ:i+SEQ+H] for i in idx])
    return X,Y
gmu_d=raw[:num_train].mean(axis=0); gsd_d=raw[:num_train].std(axis=0)+1e-8
def gz(A): return ((A-gmu_d)/gsd_d).astype(np.float32)
CAPT=400 if SMOKE else 0; CAPV=200 if SMOKE else 0
if SMOKE: EPMAX=2; PAT=10**9
ARMTAG = 'ela_frz' if (ARM=='ela' and ELA_FREEZE) else ARM  # 冻结锚臂独立命名, 不覆盖交替臂结果
print(f'{DATA} C={C} H={H} ARM={ARMTAG} seed={SEED} BS={BS}{" SMOKE" if SMOKE else ""}{" TIED" if ELA_TIED else ""}',flush=True)
if ARM=='rlinear' and not SMOKE and SEQ*C>12000: raise SystemExit(f'rlinear Gram {SEQ*C}^2 不可解 — 大C用ELA_TIED臂')

# ---------- RLinear参照臂: 纯闭式线性 ----------
if ARM=='rlinear':
    Xt,Yt=windows(b1[0],b2[0],CAPT); Xe,Ye=windows(b1[2],b2[2],CAPV)
    F=gz(Xt).reshape(len(Xt),-1).astype(np.float64); T=gz(Yt).reshape(len(Yt),-1).astype(np.float64)
    del Xt,Yt
    Fm=F.mean(0); Tm=T.mean(0); Fc=F-Fm; Tc=T-Tm
    Wt=np.linalg.solve(Fc.T@Fc+ALPHA*np.eye(Fc.shape[1]), Fc.T@Tc)
    Yne=gz(Ye)
    pr=((gz(Xe).reshape(len(Xe),-1).astype(np.float64)-Fm)@Wt+Tm).reshape(len(Xe),H,C).astype(np.float32)
    mse=float(((pr-Yne)**2).mean()); mae=float(np.abs(pr-Yne).mean())
    res=dict(data=DATA,H=H,arm=ARM,seed=SEED,mse=round(mse,5),mae=round(mae,5),minutes=round((time.time()-t0)/60,2))
    json.dump(res,open(f"res_{'smoke_' if SMOKE else ''}{DATA}_H{H}_{ARMTAG}_s{SEED}.json",'w'),indent=1)
    print(json.dumps(res),flush=True); sys.exit(0)

# ---------- 深度模型 (紧凑iTransformer) ----------
import torch, torch.nn as nn
if hasattr(torch.backends,'mha'): torch.backends.mha.set_fastpath_enabled(False)  # 融合fastpath单次分配3.76GB(321tok)在共享8GB卡上OOM, SDPA常规核小一个量级
torch.manual_seed(SEED); np.random.seed(SEED)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
if SMOKE: DEV='cpu'
class iT(nn.Module):
    def __init__(self,C,D=512,EL=2,FF=512,DO=0.1):
        super().__init__()
        self.emb=nn.Linear(SEQ,D)
        layer=nn.TransformerEncoderLayer(D,8,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL)
        self.head=nn.Linear(D,H)
    def forward(self,xn):
        t=self.emb(xn.permute(0,2,1))
        t=self.enc(t)
        return self.head(t).permute(0,2,1)
model=iT(C).to(DEV)
ELARV = (ARM=='elarv')  # 后窗验证门: 基座训练→锚仅前段闭式拟合→后20%窗哨兵比较锚vs深度→硬门, 治盲门
ela=None
if ARM in ('ela','elarv','rver') and not ELA_TIED:
    ela=nn.Linear(SEQ*C,C*H,bias=True).to(DEV)
    nn.init.zeros_(ela.weight); nn.init.zeros_(ela.bias)
    for p in ela.parameters(): p.requires_grad_(False)
# 通道共享锚buffers: W(S,C,H) 每通道独立96→H线性, 共享输入特征 → Gram=96×96与C无关; requires_grad=False不入优化器
ela_w=ela_b=ela_xm=None
if ARM=='ela' and ELA_TIED:
    ela_w=torch.zeros(SEQ,C,H,device=DEV); ela_b=torch.zeros(H,C,device=DEV); ela_xm=torch.zeros(SEQ,device=DEV)
ela_gate=None
if ARM=='ela' and ELA_GATE:
    ela_gate=nn.Parameter(torch.zeros(1,device=DEV))
if ELARV or ARM=='rver':
    ela_gate=nn.Parameter(torch.zeros(1,device=DEV))  # rver: 恒0保持_pred纯深度(专家指标显式计算); elarv: 后窗哨兵定值; 均不入优化器
opt=torch.optim.Adam(model.parameters(),lr=LR)
if ARM=='ela' and ela_gate is not None: opt=torch.optim.Adam([{'params':model.parameters()},{'params':[ela_gate],'weight_decay':0.0}],lr=LR)
msef=nn.MSELoss()
def load_xy(r1,r2,cap=0,dev=DEV):
    # 按集合构建→z标准化→上dev→即释放CPU副本(峰值内存减半); Y存(n,H,C)
    X,Y=windows(r1,r2,cap)
    n=len(X)
    Xg=torch.from_numpy(gz(X)).to(dev); del X
    Yg=torch.from_numpy(gz(Y)).to(dev).view(n,H,C); del Y
    return Xg,Yg,n
def dev(t): return t if t.device.type==DEV else t.to(DEV)
try:
    Xg,Yg,ntr=load_xy(b1[0],b2[0],CAPT)
except RuntimeError as ex:
    if 'CUDA' not in str(ex) and 'cuda' not in str(ex): raise
    print('VRAM不足: 训练集驻留CPU按批搬运(数学不变)',flush=True)
    Xg,Yg,ntr=load_xy(b1[0],b2[0],CAPT,'cpu')
VX,VY,nva=load_xy(b1[1],b2[1],CAPV,'cpu')
TX,TY,nte=load_xy(b1[2],b2[2],CAPV,'cpu')
PH_MEANS=None
if ARM=='rver':
    # 昼相位气候专家表(weather 10-min采样, P=144): train段每通道z值按 row%144 的均值(须在del raw前)
    assert DATA=='weather', 'rver目前面向weather(P=144)'
    ztr=(raw[:num_train]-gmu_d)/gsd_d
    PH_MEANS=np.stack([ztr[np.arange(num_train)%144==p].mean(0) for p in range(144)]).astype(np.float32)
del raw
print(f'train/val/test={ntr}/{nva}/{nte}',flush=True)

def _pred(xb):
    o=model(xb)
    if ela is not None:
        a=ela(xb.reshape(len(xb),-1)).view(-1,H,C)
        o=o+(ela_gate*a if ela_gate is not None else a)
    elif ela_w is not None:
        Fc=xb-ela_xm[None,:,None]
        a=torch.einsum('bsc,sch->bhc',Fc,ela_w)+ela_b  # (B,S,C)x(S,C,H)->(B,H,C) 对齐模型输出
        o=o+(ela_gate*a if ela_gate is not None else a)
    return o
def evalset(Xn,Yn):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(Xn),2048):
            xb=Xn[k:k+2048]
            if xb.device.type!=DEV: xb=xb.to(DEV)
            out.append(_pred(xb))
    pr=torch.cat(out).cpu()
    return float(((pr-Yn)**2).mean()), float((pr-Yn).abs().mean())
def anchor_solve_tied():
    # 通道共享闭式重解: 置零锚→深度base→残差T(N,H,C)→G=Σ_{n,c}fc fᵀ(S×S, 特征=每通道自身窗), Bm=Σ_{n,c}fc⊗Tc(S,H·C) chunk累积
    # 求解 W=(G+αI)⁻¹Bm → ela_w(S,C,H)每通道独立96→H映射, ela_b[c,:]=Tm_c; fp32 GPU累积 + 96×96 CPU fp64小解
    ela_w.zero_(); ela_b.zero_()
    model.eval(); N=len(Xg)
    tm=torch.zeros(H,C,device=DEV); xm=torch.zeros(SEQ,device=DEV)
    with torch.no_grad():
        for k in range(0,N,2048):
            xb=dev(Xg[k:k+2048]); base=model(xb)
            T=dev(Yg[k:k+2048])-base
            tm+=T.sum(0); xm+=xb.sum(0).mean(1)
    tm/=N; xm/=N  # tm (H,C): 每通道残差均值
    G=torch.zeros(SEQ,SEQ,device=DEV); Bm=torch.zeros(SEQ,H*C,device=DEV)
    with torch.no_grad():
        for k in range(0,N,2048):
            xb=dev(Xg[k:k+2048]); base=model(xb)
            Tc=dev(Yg[k:k+2048])-base-tm
            Fc=xb-xm[None,:,None]  # 每通道自身窗中心化: (n,S,C)
            G+=torch.einsum('nsc,ndc->sd',Fc,Fc)  # 对 n,c 双收缩
            Bm+=torch.einsum('nsc,nhc->shc',Fc,Tc).reshape(SEQ,H*C)  # h-major: 索引=h*C+c
    Gd=G.double().cpu().numpy(); Bd=Bm.double().cpu().numpy()
    Wt=np.linalg.solve(Gd+ALPHA*np.eye(SEQ), Bd)  # (S, H*C)
    with torch.no_grad():
        ela_w.copy_(torch.from_numpy(np.ascontiguousarray(Wt.reshape(SEQ,H,C).transpose(0,2,1)).astype(np.float32)).to(DEV))
        ela_b.copy_(tm)  # (H,C) 直接对齐锚输出 (B,H,C)
        ela_xm.copy_(xm)

def anchor_solve():
    if ELA_TIED: return anchor_solve_tied()
    # 闭式重解: 置零锚→深度base→对残差岭回归(α=1中心化, float64)
    W0=ela.weight.data.clone(); b0=ela.bias.data.clone()
    ela.weight.data.zero_(); ela.bias.data.zero_()
    model.eval(); base=[]
    with torch.no_grad():
        for k in range(0,len(Xg),2048): base.append(model(dev(Xg[k:k+2048])))
    base=torch.cat(base).to(Yg.device)  # (n,H,C) 与Yg同域
    ela.weight.data.copy_(W0); ela.bias.data.copy_(b0)
    T=(Yg-base).cpu().numpy().astype(np.float64).reshape(len(Yg),-1)
    F=Xg.reshape(len(Xg),-1).cpu().numpy().astype(np.float64)
    Fm=F.mean(0); Tm=T.mean(0); Fc=F-Fm; Tc=T-Tm
    Wt=np.linalg.solve(Fc.T@Fc+ALPHA*np.eye(Fc.shape[1]), Fc.T@Tc)
    with torch.no_grad():
        ela.weight.copy_(torch.from_numpy(Wt.T.astype(np.float32)).to(DEV))
        ela.bias.copy_(torch.from_numpy((Tm - Fm@Wt).astype(np.float32)).to(DEV))
def anchor_only_te():
    # t=0 锚单独评测 = 通道共享(或全展平)闭式线性参照, 白送RLinear基线行
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(TX),2048):
            xb=TX[k:k+2048]
            if xb.device.type!=DEV: xb=xb.to(DEV)
            if ELA_TIED:
                a=torch.einsum('bsc,sch->bhc',xb-ela_xm[None,:,None],ela_w)+ela_b
            else:
                a=ela(xb.reshape(len(xb),-1)).view(-1,H,C)
            out.append(a)
    pr=torch.cat(out).cpu()
    return float(((pr-TY)**2).mean()), float((pr-TY).abs().mean())
def fit_anchor_front(nf):
    # 锚仅在前nf个训练窗上闭式拟合(中心化岭回归α=1, float64) — 后窗留给哨兵, 防锚自己吃掉哨兵信号
    model.eval(); base=[]
    with torch.no_grad():
        for k in range(0,nf,2048): base.append(model(dev(Xg[k:min(k+2048,nf)])))
    base=torch.cat(base).to(Yg.device)
    T=(Yg[:nf]-base).cpu().numpy().astype(np.float64).reshape(nf,-1)
    F=Xg[:nf].reshape(nf,-1).cpu().numpy().astype(np.float64)
    Fm=F.mean(0); Tm=T.mean(0); Fc=F-Fm; Tc=T-Tm
    Wt=np.linalg.solve(Fc.T@Fc+ALPHA*np.eye(Fc.shape[1]), Fc.T@Tc)
    with torch.no_grad():
        ela.weight.copy_(torch.from_numpy(Wt.T.astype(np.float32)).to(DEV))
        ela.bias.copy_(torch.from_numpy((Tm - Fm@Wt).astype(np.float32)).to(DEV))
def block_mse(Xn,Yn,mode):
    # 指定块上: mode0=深度单独, mode1=深度+锚, mode2=锚单独
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(Xn),2048):
            xb=dev(Xn[k:k+2048]); o=model(xb)
            if mode==1 and ela is not None: o=o+ela(xb.reshape(len(xb),-1)).view(-1,H,C)
            elif mode==2 and ela is not None: o=ela(xb.reshape(len(xb),-1)).view(-1,H,C)
            out.append(o)
    pr=torch.cat(out).cpu()
    return float(((pr-Yn.cpu())**2).mean())
best=1e9; bad=0
if ARM=='ela':
    print('anchor t=0 solving...',flush=True)
    anchor_solve()  # ★t=0闭式初始化: 起点=最强线性+未训练深度
    A0M,A0E=anchor_only_te(); print(f'anchor-only test mse {A0M:.5f} mae {A0E:.5f} (闭式线性参照)',flush=True)
    print('anchor t=0 ok',flush=True)
for ep in range(EPMAX):
    model.train()
    perm=torch.randperm(len(Xg),generator=torch.Generator().manual_seed(SEED*1000+ep))
    tot=0.0
    for k in range(0,len(Xg),BS):
        idx=perm[k:k+BS].to(Xg.device)
        xb=dev(Xg[idx]); yb=dev(Yg[idx])
        loss=msef(_pred(xb),yb)
        opt.zero_grad(); loss.backward(); opt.step()
        tot+=float(loss)*len(idx)
    if ARM=='ela' and not ELA_FREEZE and (ep+1)%ELA_EVERY==0: anchor_solve()
    vm,_=evalset(VX,VY)
    mark=''
    if vm<best: best=vm; bad=0; torch.save(model.state_dict(),f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train {tot/len(Xg):.4f} val_mse {vm:.4f}{mark} ({time.time()-t0:.0f}s)',flush=True)
    if bad>=PAT: print('early stop',flush=True); break
    if (ep+1)%25==0:
        for g in opt.param_groups: g['lr']*=0.5
model.load_state_dict(torch.load(f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt'))
RV={}
if ELARV:
    # 后窗验证门: 锚仅前(1-REARF)段拟合 → 后REARF段哨兵比较锚vs深度 → 硬门+软门双记录
    nf=int(len(Xg)*(1-REARF)); nr=len(Xg)-nf
    fit_anchor_front(nf)
    rb=block_mse(Xg[nf:],Yg[nf:],0); ra=block_mse(Xg[nf:],Yg[nf:],1)
    g=1.0 if ra<rb else 0.0
    gs=max(0.0,min(1.0,1.0-ra/rb)) if rb>1e-12 else 0.0
    with torch.no_grad(): ela_gate.fill_(g)
    te_mse,te_mae=evalset(TX,TY)
    with torch.no_grad(): ela_gate.fill_(gs)
    te_mse_soft,_=evalset(TX,TY)
    with torch.no_grad(): ela_gate.fill_(g)
    A0M,A0E=anchor_only_te()
    RV=dict(rear_base=round(rb,5),rear_anchor=round(ra,5),gate_soft=round(gs,4),mse_soft=round(te_mse_soft,5),rear_frac=REARF,rear_n=nr)
    print(f'rear sentinel: base {rb:.5f} vs anchor {ra:.5f} -> hard gate {g} soft {gs:.3f} | test {te_mse:.5f} (soft {te_mse_soft:.5f})',flush=True)
elif ARM=='rver':
    # 后窗路由专家行: {deep, 闭式线性(仅前段拟合), persist(末值), clim(昼相位均值)} 后窗argmin → 胜者部署
    # 副产品: rear选择 vs test真值 对照表 = 哨兵路由准确率的直接量化
    nf=int(len(Xg)*(1-REARF)); nr=len(Xg)-nf
    fit_anchor_front(nf)
    rb=block_mse(Xg[nf:],Yg[nf:],0); ra=block_mse(Xg[nf:],Yg[nf:],2)
    Ynr_=Yg[nf:].cpu().numpy(); last=Xg[nf:][:,-1,:].cpu().numpy()
    rp=float(((last[:,None,:]-Ynr_)**2).mean())
    phr=((nf+np.arange(nr))[:,None]+SEQ+np.arange(H)[None,:])%144
    rc=float(((PH_MEANS[phr]-Ynr_)**2).mean())
    rear={'deep':rb,'linear':ra,'persist':rp,'clim':rc}
    td,tdm=evalset(TX,TY); ta,tam=anchor_only_te(); A0M=ta
    Yte=TY.cpu().numpy(); lastt=TX[:,-1,:].cpu().numpy()
    tep=float(((lastt[:,None,:]-Yte)**2).mean()); teap=float(np.abs(lastt[:,None,:]-Yte).mean())
    pht=((b1[2]+np.arange(len(TX)))[:,None]+SEQ+np.arange(H)[None,:])%144
    tec=float(((PH_MEANS[pht]-Yte)**2).mean()); teac=float(np.abs(PH_MEANS[pht]-Yte).mean())
    te_all={'deep':td,'linear':ta,'persist':tep,'clim':tec}
    mae_all={'deep':tdm,'linear':tam,'persist':teap,'clim':teac}
    bestc=min(rear,key=rear.get)
    te_mse=te_all[bestc]; te_mae=mae_all[bestc]
    RV=dict(rear={k:round(v,5) for k,v in rear.items()},routed=bestc,test_all={k:round(v,5) for k,v in te_all.items()})
    print(f'RVER rear={RV["rear"]} -> route {bestc}; test_all={RV["test_all"]}',flush=True)
else:
    te_mse,te_mae=evalset(TX,TY)
os.remove(f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt')
res=dict(data=DATA,H=H,arm=ARMTAG,seed=SEED,mse=round(te_mse,5),mae=round(te_mae,5),val_mse=round(best,5),minutes=round((time.time()-t0)/60,2))
if ela_gate is not None: res['gate']=round(float(ela_gate),4)
if ARM in ('ela','elarv','rver'): res['anchor0_mse']=round(A0M,5)
res.update(RV)
if ELA_TIED: res['tied']=1
if ELA_EVERY>1: res['every']=ELA_EVERY
json.dump(res,open(f"res_{'smoke_' if SMOKE else ''}{DATA}_H{H}_{ARMTAG}_s{SEED}.json",'w'),indent=1)
print(json.dumps(res),flush=True)
