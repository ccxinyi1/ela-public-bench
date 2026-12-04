# RVG(后窗验证门)网格: weather 4H×3种子, elarv臂 — 哨兵自动判定锚适用性(治盲门)
# 预注册: H336门应关(test≈base,有害消除); H96/192门应开(增益保留) ⇒ "带自检的机制"
# 显存闸门≥1000MiB(weather run小) 与ECL队列(≥1500)自串行
Set-Location C:\Users\hp\ela-public-bench
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:PYTHONUNBUFFERED='1'
$env:DATA='weather'; $env:ARM='elarv'; $env:BS='256'
foreach ($H in 96,192,336,720) { foreach ($s in 0,1,2) {
    $j = "res_weather_H${H}_elarv_s$s.json"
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
        Write-Host "=== weather elarv H=$H s=$s try=$try $(Get-Date -Format HH:mm:ss) ==="
        python -X utf8 -I bench_ela.py *> "log_rv_${H}_s${s}_t$try.txt"
        if (Test-Path $j) { Get-Content $j -Raw | Write-Host } else { Write-Host "NO JSON - retry" }
        Start-Sleep 10
    }
} }
$done=(Get-ChildItem res_weather_H*_elarv_s*.json).Count
Write-Host "ELARV GRID DONE: $done/12"
