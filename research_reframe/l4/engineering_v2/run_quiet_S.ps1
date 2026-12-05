$ErrorActionPreference='Stop'
$taskRoot='D:\quant\research_reframe\l4\engineering_v2'
$taskPython='D:\quant\.venv\Scripts\python.exe'
Set-Location -LiteralPath 'D:\quant'
# Do not overlap the prior mode-transition measurement with this GPU workload.
while (-not (Test-Path -LiteralPath "$taskRoot\results\speed_S_r2\10M\result.json")) {
    $taskRunning=Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*engineering_v2.speed_trial*' }
    if (-not $taskRunning) { throw 'Prior S process stopped; inspect logs before quiet measurements.' }
    Start-Sleep -Seconds 5
}
$env:L4_POWER_MODE='quiet_user_confirmed_2026-11-30'
$env:L4_S_OUTPUT='speed_S_quiet_final'
$taskTest=Start-Process -FilePath $taskPython -ArgumentList '-X','utf8','-m','pytest','research_reframe/l4/tests/test_shared_daily.py','-q','-s' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput "$taskRoot\results\quiet_final_equivalence_tests.txt" -RedirectStandardError "$taskRoot\results\quiet_final_equivalence_tests.stderr.log" -Wait -PassThru
if ($taskTest.ExitCode -ne 0) { throw 'Quiet equivalence tests failed.' }
$taskRun=Start-Process -FilePath $taskPython -ArgumentList '-X','utf8','-m','research_reframe.l4.engineering_v2.speed_trial' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput "$taskRoot\results\speed_S_quiet_final.stdout.log" -RedirectStandardError "$taskRoot\results\speed_S_quiet_final.stderr.log" -Wait -PassThru
if ($taskRun.ExitCode -ne 0) { throw 'Quiet speed trial failed; inspect stderr log.' }
