# Weather grid v2 (串行+直写日志+自动重试3次): 修复v2问题——并行双run致VRAM超售(sysmem fallback, epoch 20-30min),
# Select-Object管道缓冲日志看不到epoch。串行一次一个; 跑完自动接ECL队列。
Set-Location C:\Users\hp\ela-public-bench
$env:DATA='weather'; $env:ELA_GATE='1'; $env:ELA_FREEZE='0'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:PYTHONUNBUFFERED='1'
$combos = @(@(336,0,'ela'),@(336,1,'ela'),@(336,2,'ela'),@(336,1,'base'),@(336,2,'base'),@(192,2,'ela'),@(720,0,'base'),@(720,1,'base'),@(720,2,'base'),@(720,0,'ela'),@(720,1,'ela'),@(720,2,'ela'))
foreach ($c in $combos) {
    $H=[string]$c[0]; $s=[string]$c[1]; $a=$c[2]
    $j = "res_weather_H${H}_${a}_s$s.json"
    for ($try=1; $try -le 3; $try++) {
        if (Test-Path $j) { break }
        Write-Host "=== weather $a H=$H s=$s try=$try $(Get-Date -Format HH:mm:ss) ==="
        $env:H=$H; $env:SEED=$s; $env:ARM=$a
        python -X utf8 -I bench_ela.py *> "log_w_${H}_${a}_s${s}_t$try.txt"
        if (Test-Path $j) { Get-Content $j -Raw | Write-Host } else { Write-Host "NO JSON - retrying" }
        Start-Sleep 10
    }
}
Write-Host "WEATHER2 DONE $(Get-Date -Format HH:mm:ss)"
Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','run_ecl_grid.ps1' -WindowStyle Hidden -RedirectStandardOutput ecl_grid.log -RedirectStandardError ecl_grid.err
Write-Host "ECL queue launched"
