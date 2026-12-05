$env:PYTHONUTF8='1'
$env:L4_POWER_MODE='quiet_user_confirmed'
Wait-Process -Id 483052 -ErrorAction SilentlyContinue
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -u -m research_reframe.l4.engineering_v2.bounded_probe' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput 'D:\quant\research_reframe\l4\engineering_v2\results\bounded_probe.stdout.log' -RedirectStandardError 'D:\quant\research_reframe\l4\engineering_v2\results\bounded_probe.stderr.log' -PassThru
$p.Id | Set-Content 'D:\quant\research_reframe\l4\engineering_v2\results\bounded_probe.pid'
