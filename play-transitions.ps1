param(
    [ValidateSet('viewer', 'evaluate', 'demo')]
    [string]$Mode = 'viewer',
    [string]$OutputDirectory = 'workspaces/wasd-transitions/playback'
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/local-env.ps1"
$transitionCheckpoint = (Get-Content -LiteralPath "$PSScriptRoot/workspaces/wasd-transitions/checkpoint.txt" -Raw).Trim()
$transitionArgs = @('run', '--no-sync', 'python', 'play_wasd.py', '--mode', $Mode,
    '--checkpoint', $transitionCheckpoint, '--output-dir', $OutputDirectory)
if ($Mode -ne 'viewer') {
    $transitionArgs += @('--commands', 'workspaces/wasd-transitions/commands.json', '--diagnostics')
}
if ($Mode -eq 'demo') {
    $transitionArgs += @('--record', (Join-Path $OutputDirectory 'transitions-demo.mp4'))
}
& uv @transitionArgs
exit $LASTEXITCODE
