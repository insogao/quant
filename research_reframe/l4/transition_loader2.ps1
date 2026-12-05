$ErrorActionPreference='Stop'
$root='D:\quant\research_reframe\l4'
$last=Join-Path $root 'runs\grid_E\pre_25_F2\pre_25_F2_F2_last.pt'
$workerId=279728
$stamp=(Get-Item -LiteralPath $last).LastWriteTimeUtc.Ticks
while ((Get-Item -LiteralPath $last).LastWriteTimeUtc.Ticks -le $stamp) {
    if (-not (Get-Process -Id $workerId -ErrorAction SilentlyContinue)) {
        'Old worker ended naturally; no transition needed.' | Set-Content (Join-Path $root 'loader_transition2.txt')
        exit
    }
    Start-Sleep -Seconds 5
}
$worker=Get-CimInstance Win32_Process -Filter "ProcessId=$workerId"
if (-not $worker -or $worker.CommandLine -notmatch 'research_reframe.l4.grid_E' -or $worker.CommandLine -notmatch 'pre_25_F2') { exit }
$receipt=[PSCustomObject]@{checkpoint=$last;sha256=(Get-FileHash -LiteralPath $last -Algorithm SHA256).Hash;timestamp=(Get-Date -Format o);policy='resume at first atomic last checkpoint; discard only uncommitted computation'}
$receipt | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $root 'loader_transition2_receipt.json')
foreach ($ownedId in @(225216,278684,279728,99944)) {
    $owned=Get-CimInstance Win32_Process -Filter "ProcessId=$ownedId"
    if ($owned -and $owned.CommandLine -match 'research_reframe.l4.grid_E') { Stop-Process -Id $ownedId -ErrorAction SilentlyContinue }
}
$new=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X','utf8','-u','-m','research_reframe.l4.grid_E' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root 'grid_E.resume2.stdout.log') -RedirectStandardError (Join-Path $root 'grid_E.resume2.stderr.log') -PassThru
$new.Id | Set-Content (Join-Path $root 'grid_E.pid')
'Transitioned from committed checkpoint.' | Set-Content (Join-Path $root 'loader_transition2.txt')
