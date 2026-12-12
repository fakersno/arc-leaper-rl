param(
    [ValidateSet('viewer', 'evaluate')]
    [string]$Mode = 'viewer',
    [string]$Record = '',
    [switch]$ContinuousHandoff
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/local-env.ps1"
$skillArgs = @('run', '--no-sync', 'python', 'play_skills.py', '--mode', $Mode)
if (-not $ContinuousHandoff) {
    # Seats the avatar in each skill's reference start state. Without it the
    # continuous handoff still fails; see workspaces/humanoid-skills/*.json.
    $skillArgs += '--spawn'
}
if ($Record) {
    $skillArgs += @('--record', $Record)
}
& uv @skillArgs
exit $LASTEXITCODE
