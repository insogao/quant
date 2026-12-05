$env:PYTHONUTF8='1'
$env:L4_POWER_MODE='quiet_user_confirmed'
$env:L4_TREE_LIMIT_GIB='11'
$env:POLARS_MAX_THREADS='4'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$root='D:\quant\research_reframe\l4\runs\grid_E_engineering_v2'
$stamp=(Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfff')
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X utf8 -u -m research_reframe.l4.engineering_v2.grid --run' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput ($root+'\queue_stdout_'+$stamp+'.log') -RedirectStandardError ($root+'\queue_stderr_'+$stamp+'.log') -PassThru
$p.Id | Set-Content ($root+'\queue_pid_'+$stamp+'.txt')
Write-Output ('QUEUE_PID '+$p.Id+' STAMP '+$stamp)
