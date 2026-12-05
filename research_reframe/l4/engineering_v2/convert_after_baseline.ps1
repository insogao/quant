$ErrorActionPreference='Stop'
$root='D:\quant\research_reframe\l4\engineering_v2'
while (Get-Process -Id 289300 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 5 }
$done=Get-ChildItem -LiteralPath (Join-Path $root 'results\before') -Filter result.json -Recurse
if ($done.Count -ne 18) { throw 'Baseline incomplete; conversion not started' }
$p=Start-Process -FilePath 'D:\quant\.venv\Scripts\python.exe' -ArgumentList '-X','utf8','-u','-m','research_reframe.l4.engineering_v2.convert' -WorkingDirectory 'D:\quant' -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root 'convert.stdout.log') -RedirectStandardError (Join-Path $root 'convert.stderr.log') -PassThru
$p.Id | Set-Content (Join-Path $root 'convert.pid')
