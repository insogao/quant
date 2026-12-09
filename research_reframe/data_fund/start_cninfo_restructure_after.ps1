# Runs restructuring keyword pulls after the restatement keyword run (cninfo2) logs ALL DONE.
$out2 = 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\cninfo2.out'
while (-not ((Test-Path $out2) -and (Select-String -LiteralPath $out2 -SimpleMatch 'ALL DONE' -Quiet))) { Start-Sleep -Seconds 120 }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\quant\research_reframe\data_fund'
& 'D:\quant\.venv\Scripts\python.exe' -u pull_cninfo.py zdcz jk fxgm *>> 'D:\quant\research_reframe\holdout\data\fund\_raw\logs\cninfo3.out'
