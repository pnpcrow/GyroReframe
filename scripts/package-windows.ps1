# Build a Windows x64 package from an explicit file list, never from a checkout archive.
param([string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$previousFlags = $env:CARGO_ENCODED_RUSTFLAGS
$previousTarget = $env:CARGO_TARGET_DIR
Push-Location -LiteralPath $root
try {
    if (-not [Environment]::Is64BitOperatingSystem -or $env:OS -ne 'Windows_NT') {
        throw 'Run this script in Windows x64.'
    }
    $line = Select-String -Path Cargo.toml -Pattern '^version = "([\d.]+)"$' | Select-Object -First 1
    $version = $line.Matches[0].Groups[1].Value
    $name = "GyroReframe-v$version-windows-x64"
    if (!$OutputDirectory) { $OutputDirectory = Join-Path $root "dist\$name" }
    $output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
    foreach ($dest in @($output, "$output.zip", "$output.zip.sha256")) {
        if (Test-Path -LiteralPath $dest) { throw "Choose a new package path. Already exists: $dest" }
    }

    $files = @(
        'README.md','LICENSE','Setup-FFmpeg.cmd','licenses/GyroView-MIT.txt',
        'docs/illustrations/workflow.svg','docs/illustrations/tracking.svg',
        'docs/development.md','docs/RELEASE-v0.1.0.md',
        'third_party/insta360-rs/LICENSE.md','third_party/insta360-rs/NOTICE.md',
        'third_party/insta360-rs/NOTICE.upstream.md','third_party/object-models/MODEL_SOURCES.json',
        'third_party/object-models/NOTICE.md','third_party/object-models/yolox/LICENSE',
        'third_party/object-models/youtureid/LICENSE','third_party/object-models/yolox/UPSTREAM-README.md',
        'third_party/object-models/youtureid/UPSTREAM-README.md'
    )
    $hashes = @{}
    foreach ($record in Get-Content -LiteralPath scripts/windows-runtime.sha256) {
        if ($record -cnotmatch '^([0-9a-f]{64})  (tools/tracking/onnxruntime[-a-z]*/[a-zA-Z0-9._/-]+)$' -or $record.Contains('..')) {
            throw 'Invalid runtime file list'
        }
        $hashes[$Matches[2]] = $Matches[1]
    }
    $models = Get-Content -Raw -LiteralPath third_party/object-models/MODEL_SOURCES.json | ConvertFrom-Json
    foreach ($model in $models.models) {
        if ($model.file_name -cnotmatch '^[a-z0-9_]+\.onnx$') { throw 'Invalid model file name' }
        $hashes["tools/tracking/models/$($model.file_name)"] = $model.sha256
    }
    foreach ($file in $hashes.Keys) {
        if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ine $hashes[$file]) {
            throw "Check file hash. Run scripts/setup-tracking-models.ps1 first. File: $file"
        }
    }
    foreach ($file in $files) {
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing file: $file" }
    }
    $env:CARGO_TARGET_DIR = Join-Path $root 'target\public'
    $env:CARGO_ENCODED_RUSTFLAGS = @(
        "--remap-path-prefix=$env:USERPROFILE=home",
        "--remap-path-prefix=$root=GyroReframe",
        '-C','link-arg=/PDBALTPATH:%_PDB%'
    ) -join [char]31
    cargo build --release --locked
    if ($LASTEXITCODE) { throw 'Release build failed' }
    $notices = 'test-output/release/RUST-NOTICES.txt'
    $knownDigest = '7efa5892350be99707a8d98c5baae2ea8eed1545949e18d4d407417e0f92b0af'
    $reuse = (Test-Path -LiteralPath $notices) -and
        (Get-FileHash -LiteralPath $notices -Algorithm SHA256).Hash -ieq $knownDigest -and
        (Select-String -Quiet -SimpleMatch -Path $notices -Pattern "Cargo.lock SHA256: $((Get-FileHash Cargo.lock).Hash)") -and
        (Select-String -Quiet -SimpleMatch -Path $notices -Pattern "Rust toolchain: $(rustc --version)")
    if (!$reuse) {
        python -X utf8 scripts/collect-notices.py --output $notices
        if ($LASTEXITCODE) { throw 'Notice collection failed' }
    }
    New-Item -ItemType Directory -Path $output | Out-Null
    foreach ($file in ($files + @($hashes.Keys))) {
        $dest = Join-Path $output $file
        New-Item -ItemType Directory -Path (Split-Path -Parent $dest) -Force | Out-Null
        Copy-Item -LiteralPath $file -Destination $dest
    }
    Copy-Item -LiteralPath $notices -Destination (Join-Path $output 'licenses')
    Copy-Item -LiteralPath (Join-Path $env:CARGO_TARGET_DIR 'release\gyro-reframe.exe') -Destination $output
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($output, "$output.zip", [System.IO.Compression.CompressionLevel]::Optimal, $true)
    $digest = (Get-FileHash -LiteralPath "$output.zip" -Algorithm SHA256).Hash.ToLowerInvariant()
    "$digest  $(Split-Path -Leaf $output).zip" | Set-Content -LiteralPath "$output.zip.sha256" -Encoding ascii
    Write-Output "$output.zip"
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $previousFlags
    $env:CARGO_TARGET_DIR = $previousTarget
    Pop-Location
}
