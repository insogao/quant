$ErrorActionPreference='Stop'
$taskRoot='D:\quant\research_reframe\l4\engineering_v2'
$taskPython='D:\quant\.venv\Scripts\python.exe'
Set-Location -LiteralPath 'D:\quant'
# Precision scan and inference finish before any other GPU workload starts.
while (-not (Test-Path -LiteralPath "$taskRoot\storage_gate.json")) {
    $taskPrecision=Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*engineering_v2.precision_gate*' }
    if (-not $taskPrecision) { throw 'Precision gate stopped before producing a decision; inspect logs.' }
    Start-Sleep -Seconds 10
}
$taskTests=Get-Content -LiteralPath "$taskRoot\results\S_equivalence_tests.txt" -Raw
if ($taskTests -notmatch '10 passed') { throw 'Shared daily equivalence gate missing.' }
# Native stderr may contain normal profiler warnings. Do not pipe it through
# PowerShell's ErrorAction=Stop; only the process exit code is authoritative.
$taskRun=Start-Process -FilePath $taskPython -ArgumentList '-X','utf8','-m','research_reframe.l4.engineering_v2.speed_trial' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput "$taskRoot\results\speed_S_r2.stdout.log" -RedirectStandardError "$taskRoot\results\speed_S_r2.stderr.log" -Wait -PassThru
if ($taskRun.ExitCode -ne 0) { throw 'S speed trial failed; inspect speed_S_r2.stderr.log.' }
