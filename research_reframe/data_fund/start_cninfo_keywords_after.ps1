# Runs the restatement keyword pulls (kjcc, zstz, gz) after the main cninfo run logs ALL DONE (one cninfo client at a time).
$log = 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\cninfo.log'
while (-not (Select-String -LiteralPath $log -SimpleMatch 'ALL DONE' -Quiet)) { Start-Sleep -Seconds 120 }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\quant\research_reframe\data_fund'
& 'D:\quant\.venv\Scripts\python.exe' -u pull_cninfo.py kjcc zstz gz *>> 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\cninfo2.out'
