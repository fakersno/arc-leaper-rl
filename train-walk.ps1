$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/local-env.ps1"
& uv run --no-sync train --config-name humanoid/imitation/walk_pd seed=42
exit $LASTEXITCODE
