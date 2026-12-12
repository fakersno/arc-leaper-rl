param(
    [ValidateSet('viewer', 'evaluate', 'video')]
    [string]$Mode = 'viewer'
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/local-env.ps1"
$checkpoint = 'logs/ppo/humanoid/imitation/walk_pd/2026-12-08_23-02-50_ppo_custom_walk_pd/checkpoints/best_agent.pt'
if (-not (Test-Path -LiteralPath $checkpoint)) { throw "Checkpoint missing: $checkpoint" }
$playArgs = @(
    'run', '--no-sync', 'play',
    "+play.checkpoint=$checkpoint",
    '+play.tracking.mode=reference',
    '+play.tracking.deterministic_reset=true',
    '+play.tracking.termination=inherit',
    '+play.output.emit_result_payload=true'
)
if ($Mode -eq 'viewer') {
    $playArgs += 'play.video.enabled=false'
} else {
    $playArgs += @('play.steps=450', 'play.time_limit_policy=respect', 'play.done_policy=stop')
    if ($Mode -eq 'video') {
        $playArgs += @(
            'play.video.enabled=true', 'play.video.length=450',
            '+play.video.render_backend=mujoco_gl',
            '+play.video.encoder_backend=imageio',
            '+play.output.directory=workspaces/local-walk',
            '+play.camera.views={resolution: [960,720], cameras: [{track_bodies: [pelvis], lookat_offset: [0,0,0.2], distance: 4.5, azimuth_deg: 135, elevation_deg: -15}]}'
        )
    } else {
        $playArgs += 'play.video.enabled=false'
    }
}
& uv @playArgs
exit $LASTEXITCODE
