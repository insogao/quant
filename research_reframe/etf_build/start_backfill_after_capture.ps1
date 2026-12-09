# Waits (polling every 5 min, max 12 h) until today's 15:35 capture has logged [DONE]/[ABORT]/[PAUSE],
# then runs the guarded ETF 1m backfill once. Never starts QMT/bridges; the backfill script re-checks all guards.
param([string]$CaptureLog = 'D:\quant\qmt\adapter_v41\daily_capture_v41.log')
$tag = '[' + (Get-Date -Format 'yyyyMMdd') + ']'
$log = 'D:\quant\qmt_data\daily_jobs_v41\etf_backfill_1m\backfill_runner.log'
$deadline = (Get-Date).AddHours(12)
"$(Get-Date -Format s) [WAIT] waiting for capture $tag to finish" | Out-File -Append -Encoding utf8 $log
while ((Get-Date) -lt $deadline) {
    $hit = @(Get-Content -LiteralPath $CaptureLog -Encoding utf8 | Where-Object { $_.Contains($tag) -and ($_ -match '\[(DONE|ABORT|PAUSE)\]') })
    if ($hit.Count -gt 0) {
        "$(Get-Date -Format s) [WAIT] capture finished: $($hit[-1])" | Out-File -Append -Encoding utf8 $log
        Start-Sleep -Seconds 120
        & powershell -NoProfile -ExecutionPolicy Bypass -File 'D:\quant\research_reframe\etf_build\qmt_etf_backfill_1m.ps1'
        exit $LASTEXITCODE
    }
    Start-Sleep -Seconds 300
}
"$(Get-Date -Format s) [WAIT] gave up: capture $tag did not finish within 12 h; backfill NOT started" | Out-File -Append -Encoding utf8 $log
exit 2
