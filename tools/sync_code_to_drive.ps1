# Mirror code/docs (no data) from D:\quant to Google Drive "My Drive" every run. Incremental (robocopy).
$dst = 'G:\我的云端硬盘\quant_l4\code'
if (-not (Test-Path 'G:\我的云端硬盘')) { exit 0 }   # Drive not mounted: skip silently
$log = 'D:\quant\tools\sync_code_to_drive.log'
$xd  = @('data','runs','__pycache__','.venv','results','baseline_source','snapcheck')
$inc = @('*.py','*.md','*.json','*.jsonl','*.txt','*.ipynb','*.ps1','*.sh','*.toml','*.ini','*.cfg','*.csv','*.html','*.svg','*.yaml','*.yml')
$common = @('/MIR','/R:1','/W:2','/MAX:52428800','/NP','/NDL','/NFL','/XD') + $xd
foreach ($d in @('research_reframe','cb_research','cb_intraday','tools')) {
  robocopy "D:\quant\$d" "$dst\$d" $inc @common | Out-File -Append -Encoding utf8 $log
}
robocopy 'D:\quant' $dst 'CB_RESEARCH_HANDOFF.md' 'EXPLORATION_LOG.md' 'RESEARCH_NOTES.md' 'RESEARCH_REFRAME.md' '数据说明.md' '【先看我】数据说明.txt' /R:1 /W:2 /NP /NDL /NFL | Out-File -Append -Encoding utf8 $log
robocopy 'D:\quant\quant_sync_20261130' "$dst\quant_sync_20261130" 'HANDOFF_20261130.md' /R:1 /W:2 /NP /NDL /NFL | Out-File -Append -Encoding utf8 $log
robocopy 'D:\quant\quant_sync_20261130\claude_memory' "$dst\quant_sync_20261130\claude_memory" /MIR /R:1 /W:2 /NP /NDL /NFL | Out-File -Append -Encoding utf8 $log
"$(Get-Date -Format s) sync done" | Out-File -Append -Encoding utf8 $log
exit 0
