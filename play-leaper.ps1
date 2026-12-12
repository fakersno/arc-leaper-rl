param(
    [ValidateSet('viewer','evaluate')]
    [string]$Mode='viewer',
    [string]$Checkpoint='',
    [double]$MaxSeconds=0
)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/local-env.ps1"
if ($Mode -eq 'viewer' -and -not $Checkpoint) {
    & "$PSScriptRoot/play-leaper-terrain.ps1" -Terrain flat -MaxSeconds $MaxSeconds
    exit $LASTEXITCODE
}
$leaperArgs=@('run','--no-sync','python','play_leaper.py','--mode',$Mode)
if ($Checkpoint) { $leaperArgs+=@('--checkpoint',$Checkpoint) }
if ($MaxSeconds -gt 0) { $leaperArgs+=@('--max-seconds',"$MaxSeconds") }
& uv @leaperArgs
exit $LASTEXITCODE
