# Zombie-process leak test. Spawns N short-lived processes and checks whether
# the kernel process-object count returns to baseline.
#   powershell -File zombie_test.ps1 [-N 100]
# Healthy: leaked ~ 0. Leaking (2026-12-09 finding): leaked ~ 2*N (cmd + conhost),
# with no user process holding the handles, i.e. a kernel driver keeps the references.
param([int]$N = 100)
$live0 = (Get-Process).Count
$a = (Get-Counter '\Objects\Processes').CounterSamples[0].CookedValue
1..$N | ForEach-Object {
    $p = Start-Process cmd -ArgumentList '/c exit' -WindowStyle Hidden -PassThru
    $p.WaitForExit(); $p.Dispose()
}
[GC]::Collect(); [GC]::WaitForPendingFinalizers(); Start-Sleep 5
$b = (Get-Counter '\Objects\Processes').CounterSamples[0].CookedValue
$live1 = (Get-Process).Count
$zombies = $b - $live1
"process objects: before=$a after=$b  | live processes=$live1 | zombies now ~ $zombies"
"leaked by this test ~ $([int](($b - $a) - ($live1 - $live0)))  (spawned $N cmd + $N conhost)"
