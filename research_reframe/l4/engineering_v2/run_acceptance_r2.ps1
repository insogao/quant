$env:PYTHONUTF8='1'
Wait-Process -Id 459208 -ErrorAction SilentlyContinue
$pidFile='D:\quant\research_reframe\l4\engineering_v2\results\frozen_final.pid'
if (Test-Path -LiteralPath $pidFile) { $frozenPid=[int](Get-Content -LiteralPath $pidFile); Wait-Process -Id $frozenPid -ErrorAction SilentlyContinue }
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -m pytest research_reframe/tests research_reframe/l4/tests -q -s' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.stdout.txt' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.stderr.txt' -PassThru
$p.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.pid'

