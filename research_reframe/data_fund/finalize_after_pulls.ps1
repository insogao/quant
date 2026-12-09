# Waits for the restructuring keyword run (cninfo3) and the QMT Capital pull to log ALL DONE, then runs the
# final build chain once: build_fund -> build_capital -> BaoStock reprioritize -> audit -> tests.
$L = 'D:\quant\research_reframe\holdout\data\fund\_raw\logs'
function Done($f) { (Test-Path $f) -and (Select-String -LiteralPath $f -SimpleMatch 'ALL DONE' -Quiet) }
while (-not ((Done "$L\cninfo3.out") -and (Done "$L\qmt_capital.log"))) { Start-Sleep -Seconds 300 }
$env:PYTHONIOENCODING = 'utf-8'
Set-Location 'D:\quant\research_reframe\data_fund'
$py = 'D:\quant\.venv\Scripts\python.exe'
"$(Get-Date -Format s) finalize start" | Out-File -Append -Encoding utf8 "$L\finalize.log"
& $py -u build_fund.py *>> "$L\finalize.log"; "build_fund exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
& $py -u build_capital.py *>> "$L\finalize.log"; "build_capital exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
& $py -u pull_baostock.py reprioritize *>> "$L\finalize.log"; "reprioritize exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
& $py -u audit_fund.py *> "$L\audit_stdout.log"; "audit exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
Set-Location 'D:\quant'
& $py -m pytest -q research_reframe/common/tests/test_fund_data.py -p no:cacheprovider -rs *>> "$L\finalize.log"; "pytest exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
"$(Get-Date -Format s) FINALIZE DONE" | Out-File -Append -Encoding utf8 "$L\finalize.log"
