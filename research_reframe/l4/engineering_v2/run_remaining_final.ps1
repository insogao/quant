$env:PYTHONUTF8='1'
$env:L4_POWER_MODE='quiet_user_confirmed'
Wait-Process -Id 463048 -ErrorAction SilentlyContinue
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -u -m research_reframe.l4.engineering_v2.production_profile --steps 20' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\production_final_r2_resume.stdout.log' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\production_final_r2_resume.stderr.log' -PassThru
$p.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\production_final_resume.pid'
Wait-Process -Id $p.Id -ErrorAction SilentlyContinue
$t=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -m pytest research_reframe/tests research_reframe/l4/tests -q -s' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.stdout.txt' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.stderr.txt' -PassThru
$t.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\tests_acceptance.pid'
