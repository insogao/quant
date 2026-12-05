$env:PYTHONUTF8='1'
Wait-Process -Id 476108 -ErrorAction SilentlyContinue
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -m pytest research_reframe/tests research_reframe/l4/tests -q -s' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance_final.stdout.txt' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance_final.stderr.txt' -PassThru
$p.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance_final.pid'
