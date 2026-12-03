# ECL grid (自动等weather网格收尾后串行开跑): 4H×3种子×2臂, 通道共享锚(ELA_TIED), BS=128防attention缓冲爆
# rlinear臂在ECL不可解(30784^2 Gram) — 线性参照由ela臂的anchor0_mse免费给出(=通道共享RLinear等价)
Set-Location C:\Users\hp\ela-public-bench
while ($true) {
    $busy = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_weather_grid|rerun_h192s2' }
    if (-not $busy) { break }
    Start-Sleep 300
}
$miss = @()
foreach ($H in 96,192,336,720) { foreach ($s in 0,1,2) { foreach ($a in 'base','ela') {
    if (-not (Test-Path "res_weather_H${H}_${a}_s$s.json")) { $miss += "w-$H-$s-$a" }
} } }
if ($miss.Count -gt 0) { Write-Host ("weather still missing: " + ($miss -join ' ')) }
# 冻结锚解剖臂: H336×3种子, 预注册——重解是长horizon元凶⇒门关到0/test≈base; 锚本身有害⇒门开/test维持变差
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
    if (Test-Path $j) { continue }
    $env:DATA='ecl'; $env:H=[string]$H; $env:SEED=[string]$s; $env:BS='128'
    $env:ARM=$a
    if ($a -eq 'ela') { $env:ELA_TIED='1'; $env:ELA_GATE='1'; $env:ELA_EVERY='2'; $env:ELA_FREEZE='0' } else { $env:ELA_TIED='0'; $env:ELA_GATE='0'; $env:ELA_EVERY='1'; $env:ELA_FREEZE='0' }
    Write-Host "=== ecl $a H=$H s=$s ==="
    python -X utf8 -I bench_ela.py 2>$null | Select-Object -Last 1
} } }
$done = (Get-ChildItem res_ecl_H*.json).Count
Write-Host "ECL GRID DONE: $done/24"
