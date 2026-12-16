param([string]$ProjectPath)
$ErrorActionPreference='Stop'
$repositoryRoot=Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repositoryRoot
try {
    if ($ProjectPath) { cargo run --release -- $ProjectPath }
    else { cargo run --release }
    if ($LASTEXITCODE -ne 0) {throw "GyroReframe exited with code $LASTEXITCODE"}
} finally { Pop-Location }
