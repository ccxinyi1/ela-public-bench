# Weather grid 补缺队列 (detached): H192残缺+H336+H720, 3种子×2臂, 串行防内存挤兑
Set-Location C:\Users\hp\ela-public-bench
$combos = @()
foreach ($H in 192,336,720) { foreach ($s in 0,1,2) { foreach ($a in 'base','ela') {
    $j = "res_weather_H${H}_${a}_s$s.json"
    if (-not (Test-Path $j)) { $combos += ,@($H,$s,$a) }
} } }
foreach ($c in $combos) {
    $env:DATA='weather'; $env:H=[string]$c[0]; $env:SEED=[string]$c[1]; $env:ARM=$c[2]
    $env:ELA_GATE='1'; $env:ELA_FREEZE='0'
    Write-Host "=== $($c[2]) H=$($c[0]) s=$($c[1]) ==="
    python -X utf8 -I bench_ela.py 2>$null | Select-Object -Last 1
}
Write-Host "GRID DONE"
