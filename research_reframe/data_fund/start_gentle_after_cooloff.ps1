# Waits until 2026-12-10 00:41 (cool-off ends 00:40), then runs the BaoStock gentle worker ONCE.
# The worker itself makes a single probe login; on 10001011 it stops and reports (no retry).
$target = Get-Date '2026-12-10 00:41:00'
$log = 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\bs_gentle_launcher.log'
"$(Get-Date -Format s) waiting until $($target.ToString('s'))" | Out-File -Append -Encoding utf8 $log
while ((Get-Date) -lt $target) { Start-Sleep -Seconds 60 }
"$(Get-Date -Format s) starting gentle worker" | Out-File -Append -Encoding utf8 $log
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\quant\research_reframe\data_fund'
& 'D:\quant\.venv\Scripts\python.exe' -u pull_baostock.py gentle *>> 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\bs_gentle.out'
"$(Get-Date -Format s) gentle worker exited with $LASTEXITCODE" | Out-File -Append -Encoding utf8 $log
