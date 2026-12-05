$env:PYTHONUTF8='1'
$env:L4_POWER_MODE='quiet_user_confirmed'
Wait-Process -Id 434180 -ErrorAction SilentlyContinue
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -u -m research_reframe.l4.engineering_v2.frozen_profile' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\frozen_final.stdout.log' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\frozen_final.stderr.log' -PassThru
$p.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\frozen_final.pid'

