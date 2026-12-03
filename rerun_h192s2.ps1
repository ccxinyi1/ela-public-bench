# H192-ela-s2 补跑包装(带重试): 静默死亡(OOM杀)后自动重发, 直到json落地, 最多6次
Set-Location C:\Users\hp\ela-public-bench
$j = "res_weather_H192_ela_s2.json"
for ($i = 1; $i -le 6; $i++) {
    if (Test-Path $j) { Write-Host "already done"; break }
    Write-Host "=== attempt $i $(Get-Date -Format HH:mm:ss) ==="
    $env:DATA='weather'; $env:H='192'; $env:SEED='2'; $env:ARM='ela'
    $env:ELA_GATE='1'; $env:ELA_FREEZE='0'
    python -X utf8 -I bench_ela.py 2>$null | Select-Object -Last 1
    Start-Sleep 20
}
Write-Host "RERUN DONE"
