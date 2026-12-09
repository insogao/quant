# One-off resumable ETF 1m backfill through the EXISTING QMT v4.1 bridge (market data only).
#
# Layout: one collector plan per calendar-month chunk (<= 31 calendar days = bridge MAX_RANGE_DAYS):
#   D:\quant\qmt_data\daily_jobs_v41\etf_backfill_1m\<YYYYMM>\{dates.json,plan.json,...,done.json}
# Each chunk is run ONCE with `collector.py backfill-missing` (download + readback). A chunk is
# marked done when the collector reports status=completed; remaining empty_cache cells are left as
# they are (no blind retries). Re-running the script resumes at the first chunk without done.json.
#
# Guards (exit before touching the bridge when violated; re-checked between chunks):
#   - never on a weekday from 08:00 until today's 15:35 capture has logged [DONE]/[ABORT]/[PAUSE]
#   - never while a daily_capture_v41.ps1 process is running
#   - no new chunk is started after 06:30 (a chunk takes ~30 min)
#   - bridge probe must pass (this script never starts QMT or a bridge)
#   - halts on halted_unknown_download: the same job is then reconciled (never resubmitted) on rerun
# Dates 2025-12-08 .. 2026-12-04. Collector routing: < 20261001 -> D:\quant\qmt_data\raw\parquet
#   (test period); >= 20261001 -> holdout sealed parquet + SHA-256 ledger.

param(
    [string]$Root = 'D:\quant\qmt_data\daily_jobs_v41\etf_backfill_1m',
    [string]$Universe = 'D:\quant\qmt_data\backfill_20261201\universe_etf.json',
    [string]$CaptureLog = 'D:\quant\qmt\adapter_v41\daily_capture_v41.log'
)
$ErrorActionPreference = 'Stop'
$Adapter = 'D:\quant\qmt\adapter_v41'
$Log = Join-Path $Root 'backfill_runner.log'
function Write-Log([string]$m) { "$(Get-Date -Format s) $m" | Out-File -Append -Encoding utf8 $Log; Write-Output $m }

function Test-Window {
    $now = Get-Date
    if ($now.Hour -ge 6 -and $now.Hour -lt 8 -and ($now.Hour -gt 6 -or $now.Minute -ge 30)) { return 'morning_stop' }
    $running = Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'daily_capture_v41\.ps1' }
    if ($running) { return 'capture_running' }
    $isWeekday = $now.DayOfWeek -ne 'Saturday' -and $now.DayOfWeek -ne 'Sunday'
    if ($isWeekday -and $now.Hour -ge 8) {
        $tag = '[' + $now.ToString('yyyyMMdd') + ']'
        $hit = @()
        if (Test-Path -LiteralPath $CaptureLog) {
            $hit = @(Get-Content -LiteralPath $CaptureLog -Encoding utf8 | Where-Object { $_.Contains($tag) -and ($_ -match '\[(DONE|ABORT|PAUSE)\]') })
        }
        if ($hit.Count -eq 0) { return 'before_todays_capture_finished' }
    }
    return 'ok'
}

$w = Test-Window
if ($w -ne 'ok') { Write-Log "[SKIP] window: $w"; exit 3 }
& py -3.11 (Join-Path $Adapter 'client.py') probe --job "etfbf_probe_$(Get-Date -Format yyyyMMddHHmm)" --timeout 12 --output (Join-Path $Root 'probe_last.json')
if ($LASTEXITCODE -ne 0) { Write-Log '[ABORT] bridge probe failed; not starting anything.'; exit 1 }

$chunks = Get-ChildItem -LiteralPath $Root -Directory | Sort-Object Name
foreach ($c in $chunks) {
    $dir = $c.FullName
    if (Test-Path -LiteralPath (Join-Path $dir 'done.json')) { continue }
    $w = Test-Window
    if ($w -ne 'ok') { Write-Log "[PAUSE] before chunk $($c.Name): window $w (re-run to resume)"; exit 0 }
    if (-not (Test-Path -LiteralPath (Join-Path $dir 'plan.json'))) {
        & py -3.11 (Join-Path $Adapter 'collector.py') plan --output-dir $dir --universe-file $Universe --dates-file (Join-Path $dir 'dates.json') --periods '1m' --shard-size 25
        if ($LASTEXITCODE -ne 0) { Write-Log "[ABORT] plan failed for $($c.Name)"; exit 1 }
    }
    Write-Log "[START] chunk $($c.Name)"
    $out = & py -3.11 (Join-Path $Adapter 'collector.py') backfill-missing --output-dir $dir --batch-size 50
    $code = $LASTEXITCODE
    $txt = ($out | Out-String).Trim()
    Write-Log ("[RESULT] chunk $($c.Name) exit=$code " + $txt.Substring(0, [Math]::Min(600, $txt.Length)))
    if ($code -ne 0) { Write-Log "[ABORT] backfill-missing exit $code"; exit 1 }
    if ($txt -match 'halted_unknown_download') { Write-Log '[HALT] download state unknown; NOT resending. Re-run later reconciles the same job.'; exit 4 }
    if ($txt -match '"status":\s*"(completed|nothing_missing)"') {
        $txt | Set-Content -LiteralPath (Join-Path $dir 'done.json') -Encoding utf8
    } else {
        Write-Log "[ABORT] unexpected result for $($c.Name)"; exit 1
    }
}
Write-Log '[DONE] all ETF 1m backfill chunks processed.'
exit 0
