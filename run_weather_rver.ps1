# RVER后窗路由专家行网格: weather 4H×3种子 — {deep,线性锚,persist,clim} 后窗argmin路由
# 等elarv网格(12/12)完成后自动开跑; 显存闸门≥1000MiB
Set-Location C:\Users\hp\ela-public-bench
while ((Get-ChildItem res_weather_H*_elarv_s*.json -ErrorAction SilentlyContinue).Count -lt 12) { Start-Sleep 300 }
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:PYTHONUNBUFFERED='1'
$env:DATA='weather'; $env:ARM='rver'; $env:BS='256'
foreach ($H in 96,192,336,720) { foreach ($s in 0,1,2) {
    $j = "res_weather_H${H}_rver_s$s.json"
    for ($try=1; $try -le 3; $try++) {
        if (Test-Path $j) { break }
        $ok=$false
        for ($i=0; $i -lt 72; $i++) {
            $free=[long](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
            if ($free -ge 1000) { $ok=$true; break }
            Start-Sleep 300
        }
        if (-not $ok) { Write-Host "VRAM wait timeout H=$H s=$s"; continue }
        $env:H=[string]$H; $env:SEED=[string]$s
        Write-Host "=== weather rver H=$H s=$s try=$try $(Get-Date -Format HH:mm:ss) ==="
        python -X utf8 -I bench_ela.py *> "log_rvr_${H}_s${s}_t$try.txt"
        if (Test-Path $j) { Get-Content $j -Raw | Write-Host } else { Write-Host "NO JSON - retry" }
        Start-Sleep 10
    }
} }
$done=(Get-ChildItem res_weather_H*_rver_s*.json).Count
Write-Host "RVER GRID DONE: $done/12"
