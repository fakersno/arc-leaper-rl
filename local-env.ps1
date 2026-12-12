$leaperCacheRoot = if ($env:LOCALAPPDATA) {
    Join-Path $env:LOCALAPPDATA 'ARCLeaperRL/Cache'
} else {
    Join-Path $PSScriptRoot '.cache'
}
if (-not $env:UV_CACHE_DIR) {
    $env:UV_CACHE_DIR = Join-Path $leaperCacheRoot 'uv'
}
if (-not $env:TORCHINDUCTOR_CACHE_DIR) {
    $env:TORCHINDUCTOR_CACHE_DIR = Join-Path $leaperCacheRoot 'torchinductor'
}
if (-not $env:TRITON_CACHE_DIR) {
    $env:TRITON_CACHE_DIR = Join-Path $leaperCacheRoot 'triton'
}
$env:PYTHONUNBUFFERED = '1'
$env:HYDRA_FULL_ERROR = '1'
Set-Location $PSScriptRoot
