<#
memsnap.ps1 - process memory snapshot + diff (Windows PowerShell 5.1)

  Take snapshot:   powershell -File memsnap.ps1 [-Label baseline]
  Diff vs base:    powershell -File memsnap.ps1 -Diff            (new snapshot vs baseline)
                   powershell -File memsnap.ps1 -Diff -Old a.json -New b.json

Snapshots go to D:\quant\tools\memsnap\snaps\<yyyyMMdd_HHmmss>_<label>.json
#>
param(
    [string]$Label = "snap",
    [switch]$Diff,
    [string]$Old = "",
    [string]$New = "",
    [int]$Top = 25
)

$ErrorActionPreference = "Stop"
$SnapDir = Join-Path $PSScriptRoot "snaps"
New-Item -ItemType Directory -Force $SnapDir | Out-Null
$GB = 1GB; $MB = 1MB

function New-Snapshot([string]$lbl) {
    $m  = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $os = Get-CimInstance Win32_OperatingSystem
    $cs = Get-CimInstance Win32_ComputerSystem
    $procs = Get-CimInstance Win32_Process | ForEach-Object {
        [pscustomobject]@{
            Name      = $_.Name
            Id        = [int]$_.ProcessId
            ParentId  = [int]$_.ParentProcessId
            WS_MB     = [math]::Round($_.WorkingSetSize / $MB, 1)
            Private_MB= [math]::Round(($_.PrivatePageCount) / $MB, 1)
            Handles   = [int]$_.HandleCount
            Threads   = [int]$_.ThreadCount
            Start     = if ($_.CreationDate) { $_.CreationDate.ToString("s") } else { "" }
            Cmd       = if ($_.CommandLine) { $_.CommandLine.Substring(0, [math]::Min(300, $_.CommandLine.Length)) } else { "" }
        }
    }
    $sys = [ordered]@{
        Time            = (Get-Date).ToString("s")
        Label           = $lbl
        BootTime        = $os.LastBootUpTime.ToString("s")
        Total_GB        = [math]::Round($cs.TotalPhysicalMemory / $GB, 2)
        Used_GB         = [math]::Round(($cs.TotalPhysicalMemory - $m.AvailableBytes) / $GB, 2)
        Available_GB    = [math]::Round($m.AvailableBytes / $GB, 2)
        Committed_GB    = [math]::Round($m.CommittedBytes / $GB, 2)
        CommitLimit_GB  = [math]::Round($m.CommitLimit / $GB, 2)
        PoolNonpaged_MB = [math]::Round($m.PoolNonpagedBytes / $MB, 0)
        PoolPaged_MB    = [math]::Round($m.PoolPagedBytes / $MB, 0)
        SysCache_MB     = [math]::Round($m.CacheBytes / $MB, 0)
        Modified_MB     = [math]::Round($m.ModifiedPageListBytes / $MB, 0)
        SumProcPrivate_GB = [math]::Round((($procs | Measure-Object Private_MB -Sum).Sum) / 1024, 2)
        SumProcWS_GB    = [math]::Round((($procs | Measure-Object WS_MB -Sum).Sum) / 1024, 2)
    }
    [pscustomobject]@{ System = $sys; Processes = @($procs) }
}

function Save-Snapshot($snap, [string]$lbl) {
    $f = Join-Path $SnapDir ("{0}_{1}.json" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $lbl)
    $snap | ConvertTo-Json -Depth 4 | Out-File -Encoding utf8 $f
    return $f
}

function Show-System($s, [string]$title) {
    "== $title  ($($s.Time), label=$($s.Label))"
    "   Used {0} / {1} GB | Avail {2} GB | Commit {3}/{4} GB | ProcPrivate sum {5} GB | ProcWS sum {6} GB" -f `
        $s.Used_GB, $s.Total_GB, $s.Available_GB, $s.Committed_GB, $s.CommitLimit_GB, $s.SumProcPrivate_GB, $s.SumProcWS_GB
    "   Kernel pool: nonpaged {0} MB, paged {1} MB | SysCache {2} MB | Modified {3} MB" -f `
        $s.PoolNonpaged_MB, $s.PoolPaged_MB, $s.SysCache_MB, $s.Modified_MB
}

if (-not $Diff) {
    $snap = New-Snapshot $Label
    $f = Save-Snapshot $snap $Label
    Show-System $snap.System "Snapshot saved -> $f"
    ""
    "Top $Top by private memory:"
    $snap.Processes | Group-Object Name | ForEach-Object {
        [pscustomobject]@{ Name=$_.Name; N=$_.Count
            Private_MB=[math]::Round(($_.Group | Measure-Object Private_MB -Sum).Sum,0)
            WS_MB=[math]::Round(($_.Group | Measure-Object WS_MB -Sum).Sum,0) }
    } | Sort-Object Private_MB -Descending | Select-Object -First $Top | Format-Table -AutoSize | Out-String -Width 200
    return
}

# ---------- diff ----------
if (-not $Old) {
    $b = Get-ChildItem $SnapDir -Filter "*_baseline.json" | Sort-Object Name | Select-Object -Last 1
    if (-not $b) { $b = Get-ChildItem $SnapDir -Filter "*.json" | Sort-Object Name | Select-Object -First 1 }
    if (-not $b) { throw "no baseline snapshot in $SnapDir" }
    $Old = $b.FullName
}
$A = Get-Content -Raw -Encoding utf8 $Old | ConvertFrom-Json
if ($New) { $B = Get-Content -Raw -Encoding utf8 $New | ConvertFrom-Json }
else { $B = New-Snapshot "now"; $nf = Save-Snapshot $B "now"; "(new snapshot saved -> $nf)" }

Show-System $A.System "OLD $Old"
Show-System $B.System "NEW"
$d = { param($k) [math]::Round($B.System.$k - $A.System.$k, 2) }
"   DELTA: Used {0:+0.00;-0.00} GB | Commit {1:+0.00;-0.00} GB | ProcPrivate {2:+0.00;-0.00} GB | NonpagedPool {3:+0;-0} MB | PagedPool {4:+0;-0} MB" -f `
    (& $d Used_GB), (& $d Committed_GB), (& $d SumProcPrivate_GB), (& $d PoolNonpaged_MB), (& $d PoolPaged_MB)
$unattributed = (& $d Used_GB) - (& $d SumProcWS_GB)
"   Used growth NOT explained by process working sets: {0:N2} GB  (large => driver/kernel/pool or file cache, not an app)" -f $unattributed
""

# by process name
$agg = @{}
foreach ($side in @(@{K="A";P=$A.Processes}, @{K="B";P=$B.Processes})) {
    foreach ($p in $side.P) {
        if (-not $agg.ContainsKey($p.Name)) { $agg[$p.Name] = @{AN=0;AP=0.0;BN=0;BP=0.0;AH=0;BH=0} }
        $r = $agg[$p.Name]
        $r["$($side.K)N"] += 1; $r["$($side.K)P"] += [double]$p.Private_MB; $r["$($side.K)H"] += [int]$p.Handles
    }
}
"Top $Top changes by process name (private MB):"
$agg.GetEnumerator() | ForEach-Object {
    $r = $_.Value
    [pscustomobject]@{ Name=$_.Key; N_old=$r.AN; N_new=$r.BN
        Old_MB=[math]::Round($r.AP,0); New_MB=[math]::Round($r.BP,0)
        Delta_MB=[math]::Round($r.BP-$r.AP,0); dHandles=$r.BH-$r.AH }
} | Sort-Object { [math]::Abs($_.Delta_MB) } -Descending | Select-Object -First $Top |
    Format-Table -AutoSize | Out-String -Width 200

# new processes (by PID+start time) using lots of memory
$oldKeys = @{}; foreach ($p in $A.Processes) { $oldKeys["$($p.Id)|$($p.Start)"] = $true }
"New processes since old snapshot (private >= 100 MB):"
$B.Processes | Where-Object { -not $oldKeys.ContainsKey("$($_.Id)|$($_.Start)") -and $_.Private_MB -ge 100 } |
    Sort-Object Private_MB -Descending | Select-Object -First $Top Name, Id, ParentId, Private_MB, Start, Cmd |
    Format-Table -AutoSize -Wrap | Out-String -Width 250
