# ECL grid v2: 显存闸门(等≥1.5GB配合bench自动降级)+每run独立日志+重试3次+跑完报数
# rlinear臂在ECL不可解(30784^2 Gram) — 线性参照由ela臂的anchor0_mse免费给出(=通道共享RLinear等价)
Set-Location C:\Users\hp\ela-public-bench
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:PYTHONUNBUFFERED='1'
# 冻结锚解剖臂(H336×3种子, 已跑则跳过)
foreach ($s in 0,1,2) {
    $j = "res_weather_H336_ela_frz_s$s.json"
    if (Test-Path $j) { continue }
    $env:DATA='weather'; $env:H='336'; $env:SEED=[string]$s; $env:BS='256'
    $env:ARM='ela'; $env:ELA_TIED='0'; $env:ELA_FREEZE='1'; $env:ELA_GATE='1'; $env:ELA_EVERY='1'
    Write-Host "=== weather ela_frz H=336 s=$s ==="
    python -X utf8 -I bench_ela.py *> "log_w_336_frz_s$s.txt"
    if (Test-Path $j) { Get-Content $j -Raw | Write-Host } else { Write-Host "NO JSON" }
}
foreach ($H in 96,192,336,720) { foreach ($s in 0,1,2) { foreach ($a in 'base','ela') {
    $j = "res_ecl_H${H}_${a}_s$s.json"
    for ($try=1; $try -le 3; $try++) {
        if (Test-Path $j) { break }
        # 显存闸门: 每5分钟查一次free, 等≥1500MiB, 最长6h
        $ok=$false
        for ($i=0; $i -lt 72; $i++) {
            $free=[long](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
            if ($free -ge 1500) { $ok=$true; break }
            Start-Sleep 300
        }
        if (-not $ok) { Write-Host "VRAM wait timeout H=$H s=$s t=$try"; continue }
        $env:DATA='ecl'; $env:H=[string]$H; $env:SEED=[string]$s; $env:BS='128'
        $env:ARM=$a
        if ($a -eq 'ela') { $env:ELA_TIED='1'; $env:ELA_GATE='1'; $env:ELA_EVERY='2'; $env:ELA_FREEZE='0' } else { $env:ELA_TIED='0'; $env:ELA_GATE='0'; $env:ELA_EVERY='1'; $env:ELA_FREEZE='0' }
        Write-Host "=== ecl $a H=$H s=$s try=$try $(Get-Date -Format HH:mm:ss) ==="
        python -X utf8 -I bench_ela.py *> "log_ecl_${H}_${a}_s${s}_t$try.txt"
        if (Test-Path $j) { Get-Content $j -Raw | Write-Host } else { Write-Host "NO JSON - retry" }
        Start-Sleep 10
    }
} } }
$done=(Get-ChildItem res_ecl_H*.json).Count
Write-Host "ECL GRID DONE: $done/24"
