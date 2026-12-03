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
SEQ=96; D=512; EL=2; LR=1e-3; BS=256; EPMAX=100; PAT=10; ALPHA=float(os.environ.get('ELA_ALPHA','1.0'))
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
def windows(r1,r2):
    idx=np.arange(r1, r2-SEQ-H+1)
    X=np.stack([raw[i:i+SEQ] for i in idx])
    Y=np.stack([raw[i+SEQ:i+SEQ+H] for i in idx])
    return X,Y
gmu_d=raw[:num_train].mean(axis=0); gsd_d=raw[:num_train].std(axis=0)+1e-8
def gz(A): return ((A-gmu_d)/gsd_d).astype(np.float32)
Xtr,Ytr=windows(b1[0],b2[0]); Xva,Yva=windows(b1[1],b2[1]); Xte,Yte=windows(b1[2],b2[2])
Xntr,Yntr=gz(Xtr),gz(Ytr); Xnva,Ynva=gz(Xva),gz(Yva); Xnte,Ynte=gz(Xte),gz(Yte)
print(f'{DATA} C={C} train/val/test={len(Xtr)}/{len(Xva)}/{len(Xte)} H={H} ARM={ARM} seed={SEED}',flush=True)

# ---------- RLinear参照臂: 纯闭式线性 ----------
if ARM=='rlinear':
    F=Xntr.reshape(len(Xntr),-1).astype(np.float64); T=Yntr.reshape(len(Yntr),-1).astype(np.float64)
    Fm=F.mean(0); Tm=T.mean(0); Fc=F-Fm; Tc=T-Tm
    Wt=np.linalg.solve(Fc.T@Fc+ALPHA*np.eye(Fc.shape[1]), Fc.T@Tc)
    pr=((Xnte.reshape(len(Xnte),-1).astype(np.float64)-Fm)@Wt+Tm).reshape(len(Xnte),H,C).astype(np.float32)
    mse=float(((pr-Ynte)**2).mean()); mae=float(np.abs(pr-Ynte).mean())
    res=dict(data=DATA,H=H,arm=ARM,seed=SEED,mse=round(mse,5),mae=round(mae,5),minutes=round((time.time()-t0)/60,2))
    json.dump(res,open(f'res_{DATA}_H{H}_{ARM}_s{SEED}.json','w'),indent=1)
    print(json.dumps(res),flush=True); sys.exit(0)

# ---------- 深度模型 (紧凑iTransformer) ----------
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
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
ela=None
if ARM=='ela':
    ela=nn.Linear(SEQ*C,C*H,bias=True).to(DEV)
    nn.init.zeros_(ela.weight); nn.init.zeros_(ela.bias)
    for p in ela.parameters(): p.requires_grad_(False)
ela_gate=None
if ARM=='ela' and ELA_GATE:
    ela_gate=nn.Parameter(torch.zeros(1,device=DEV))
opt=torch.optim.Adam(model.parameters(),lr=LR)
if ela_gate is not None: opt=torch.optim.Adam([{'params':model.parameters()},{'params':[ela_gate],'weight_decay':0.0}],lr=LR)
msef=nn.MSELoss()
Xg=torch.from_numpy(Xntr).to(DEV); Yg=torch.from_numpy(Yntr.reshape(len(Yntr),H*C)).to(DEV)
VX=torch.from_numpy(Xnva).to(DEV); VY=torch.from_numpy(Ynva).to(DEV)
TX=torch.from_numpy(Xnte).to(DEV); TY=torch.from_numpy(Ynte).to(DEV)
def _pred(xb):
    o=model(xb)
    if ela is not None:
        a=ela(xb.reshape(len(xb),-1)).view(-1,H,C)
        o=o+(ela_gate*a if ela_gate is not None else a)
    return o
def evalset(Xn,Yn):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(Xn),2048): out.append(_pred(Xn[k:k+2048]))
    pr=torch.cat(out)
    return float(((pr-Yn)**2).mean()), float((pr-Yn).abs().mean())
def anchor_solve():
    # 闭式重解: 置零锚→深度base→对残差岭回归(α=1中心化, float64)
    W0=ela.weight.data.clone(); b0=ela.bias.data.clone()
    ela.weight.data.zero_(); ela.bias.data.zero_()
    model.eval(); base=[]
    with torch.no_grad():
        for k in range(0,len(Xg),2048): base.append(model(Xg[k:k+2048]).reshape(len(Xg[k:k+2048]),-1))
    base=torch.cat(base).double().cpu().numpy()
    ela.weight.data.copy_(W0); ela.bias.data.copy_(b0)
    T=Yg.double().cpu().numpy()-base
    F=Xg.reshape(len(Xg),-1).double().cpu().numpy()
    Fm=F.mean(0); Tm=T.mean(0); Fc=F-Fm; Tc=T-Tm
    Wt=np.linalg.solve(Fc.T@Fc+ALPHA*np.eye(Fc.shape[1]), Fc.T@Tc)
    with torch.no_grad():
        ela.weight.copy_(torch.from_numpy(Wt.T.astype(np.float32)).to(DEV))
        ela.bias.copy_(torch.from_numpy((Tm - Fm@Wt).astype(np.float32)).to(DEV))
best=1e9; bad=0
if ARM=='ela': anchor_solve()  # ★t=0闭式初始化: 起点=最强线性+未训练深度
for ep in range(EPMAX):
    model.train()
    perm=torch.randperm(len(Xg),generator=torch.Generator().manual_seed(SEED*1000+ep)).to(DEV)
    tot=0.0
    for k in range(0,len(Xg),BS):
        idx=perm[k:k+BS]
        loss=msef(_pred(Xg[idx]),Yg[idx].view(-1,H,C))
        opt.zero_grad(); loss.backward(); opt.step()
        tot+=float(loss)*len(idx)
    if ARM=='ela' and not ELA_FREEZE: anchor_solve()
    vm,_=evalset(VX,VY)
    mark=''
    if vm<best: best=vm; bad=0; torch.save(model.state_dict(),f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train {tot/len(Xg):.4f} val_mse {vm:.4f}{mark} ({time.time()-t0:.0f}s)',flush=True)
    if bad>=PAT: print('early stop',flush=True); break
    if (ep+1)%25==0:
        for g in opt.param_groups: g['lr']*=0.5
model.load_state_dict(torch.load(f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt'))
te_mse,te_mae=evalset(TX,TY)
os.remove(f'ckpt_tmp_{ARM}_{DATA}_{H}_{SEED}.pt')
res=dict(data=DATA,H=H,arm=ARM,seed=SEED,mse=round(te_mse,5),mae=round(te_mae,5),val_mse=round(best,5),minutes=round((time.time()-t0)/60,2))
if ela_gate is not None: res['gate']=round(float(ela_gate),4)
json.dump(res,open(f'res_{DATA}_H{H}_{ARM}_s{SEED}.json','w'),indent=1)
print(json.dumps(res),flush=True)
