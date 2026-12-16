# Use the same pinned, hash-checked installer in source and binary packages.
$ErrorActionPreference = 'Stop'
& (Join-Path (Split-Path -Parent $PSScriptRoot) 'Setup-FFmpeg.cmd') --quiet
if ($LASTEXITCODE -ne 0) { throw "FFmpeg setup failed (exit $LASTEXITCODE)" }
