param(
    [ValidateSet('flat','ramps','stairs','cross_slope','rubble','blocks','ridges','pits','mixed')]
    [string]$Terrain='mixed',
    [int]$Seed=317,
    [double]$Difficulty=1.0,
    [double]$MaxSeconds=0
)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/local-env.ps1"
& uv run --no-sync python scripts/build_leaper_extreme.py --live-only --seed $Seed --difficulty $Difficulty
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$leaperTerrainArgs=@('run','--no-sync','python','play_leaper_live.py','--kind',$Terrain)
if ($MaxSeconds -gt 0) { $leaperTerrainArgs+=@('--seconds',"$MaxSeconds") }
& uv @leaperTerrainArgs
exit $LASTEXITCODE
