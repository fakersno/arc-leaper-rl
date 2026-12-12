param(
    [ValidateSet('viewer', 'evaluate', 'demo')]
    [string]$Mode = 'viewer',
    [string]$Checkpoint = '',
    [string]$OutputDirectory = 'workspaces/wasd-natural'
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/local-env.ps1"
$playArgs = @('run', '--no-sync', 'python', 'play_wasd.py', '--mode', $Mode)
$playArgs += @('--output-dir', $OutputDirectory)
if ($Checkpoint) { $playArgs += @('--checkpoint', $Checkpoint) }
if ($Mode -ne 'viewer') { $playArgs += '--diagnostics' }
if ($Mode -eq 'demo') { $playArgs += @('--record', (Join-Path $OutputDirectory 'natural-demo.mp4')) }
& uv @playArgs
exit $LASTEXITCODE
