# Keep the PC awake (system only, display may sleep) for the ETF capture/backfill window.
# Uses SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); no power settings are changed.
# Exits (and thereby releases the request) at the earlier of:
#   - $Until (default: 06:30 tomorrow)
#   - the backfill runner logging a terminal line ([DONE] all / [HALT] / [ABORT] / [PAUSE] / gave up)
#     after this process started, with no backfill process still running
param(
    [datetime]$Until = ((Get-Date).Date.AddDays(1).AddHours(6).AddMinutes(30)),
    [string]$RunnerLog = 'D:\quant\qmt_data\daily_jobs_v41\etf_backfill_1m\backfill_runner.log',
    [string]$OwnLog = 'D:\quant\qmt_data\daily_jobs_v41\etf_backfill_1m\keep_awake.log'
)
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]2147483648   # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1
$start = Get-Date
"$(Get-Date -Format s) [START] keep-awake pid=$PID until=$($Until.ToString('s'))" | Out-File -Append -Encoding utf8 $OwnLog
try {
    while ((Get-Date) -lt $Until) {
        [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
        if (Test-Path -LiteralPath $RunnerLog) {
            $terminal = Get-Content -LiteralPath $RunnerLog -Encoding utf8 | Where-Object {
                # only the runner's own terminal lines; the watcher's "[WAIT] capture finished ... [DONE]" line must not match
                ($_ -match '\[DONE\] all ETF|\[(HALT|ABORT|PAUSE)\]|gave up') -and ($_ -notmatch '\[WAIT\] capture finished') } | Where-Object {
                $t = [datetime]::MinValue; $s = $_.TrimStart([char]0xFEFF)
                ($s.Length -ge 19) -and [datetime]::TryParse($s.Substring(0, 19), [ref]$t) -and ($t -gt $start) }
            $busy = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'qmt_etf_backfill_1m\.ps1' }
            if ($terminal -and -not $busy) {
                "$(Get-Date -Format s) [STOP] backfill runner finished: $(@($terminal)[-1])" | Out-File -Append -Encoding utf8 $OwnLog
                break
            }
        }
        Start-Sleep -Seconds 60
    }
} finally {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
    "$(Get-Date -Format s) [EXIT] keep-awake released" | Out-File -Append -Encoding utf8 $OwnLog
}
