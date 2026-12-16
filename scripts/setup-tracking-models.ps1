param([string]$Destination = '', [ValidateSet('CPU','DirectML')][string]$Provider = 'DirectML')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Destination)) { $Destination = Join-Path $repositoryRoot 'tools\tracking' }
$trackingRoot = [IO.Path]::GetFullPath($Destination)
$modelRoot = Join-Path $trackingRoot 'models'
$runtimeRoot = Join-Path $trackingRoot 'onnxruntime'
New-Item -ItemType Directory -Force -Path $modelRoot,$runtimeRoot | Out-Null
$modelSha = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
$runtimeSha = '4fbfb85d0e9de9bb6fb8a9866a7cb477cbad404d889b236931bf3f5d547e5f48'
$modelUrl = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/object_detection_yolox/object_detection_yolox_2022nov.onnx'
$runtimeUrl = 'https://github.com/microsoft/onnxruntime/releases/download/v1.24.3/onnxruntime-win-x64-1.24.3.zip'
function Fetch-Verified([string]$Url,[string]$Path,[string]$Sha256) {
    if (Test-Path -LiteralPath $Path) {
        if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -ine $Sha256) { throw "Existing artifact has an unexpected digest: $Path" }
        return
    }
    $downloadPath = "$Path.$([Guid]::NewGuid().ToString('N')).download"
    try {
        Invoke-WebRequest -Uri $Url -OutFile $downloadPath
        if ((Get-FileHash -LiteralPath $downloadPath -Algorithm SHA256).Hash -ine $Sha256) { throw "Downloaded artifact digest mismatch: $Url" }
        Move-Item -LiteralPath $downloadPath -Destination $Path
    } finally {
        if (Test-Path -LiteralPath $downloadPath) { Remove-Item -LiteralPath $downloadPath }
    }
}
$reidSha = '0579683334d4b9440221606dcb461656dd0dc64143b18f48faedaced9b4f580d'
$reidUrl = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/person_reid_youtureid/person_reid_youtu_2021nov.onnx'
Fetch-Verified $reidUrl (Join-Path $modelRoot 'person_reid_youtu_2021nov.onnx') $reidSha
$modelPath = Join-Path $modelRoot 'object_detection_yolox_2022nov.onnx'
$archivePath = Join-Path $trackingRoot 'onnxruntime-win-x64-1.24.3.zip'
Fetch-Verified $modelUrl $modelPath $modelSha
Fetch-Verified $runtimeUrl $archivePath $runtimeSha
$stagingPath = Join-Path $trackingRoot ".extract-$([Guid]::NewGuid().ToString('N'))"
try {
    Expand-Archive -LiteralPath $archivePath -DestinationPath $stagingPath
    $distribution = Join-Path $stagingPath 'onnxruntime-win-x64-1.24.3'
    Get-ChildItem -LiteralPath (Join-Path $distribution 'lib') -Filter '*.dll' -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $runtimeRoot $_.Name) -Force
    }
    foreach ($name in @('LICENSE','ThirdPartyNotices.txt','Privacy.md','README.md')) {
        $sourcePath = Join-Path $distribution $name
        if (Test-Path -LiteralPath $sourcePath) { Copy-Item -LiteralPath $sourcePath -Destination (Join-Path $runtimeRoot $name) -Force }
    }
} finally {
    $resolvedStaging = [IO.Path]::GetFullPath($stagingPath)
    if (-not $resolvedStaging.StartsWith($trackingRoot + [IO.Path]::DirectorySeparatorChar,[StringComparison]::OrdinalIgnoreCase)) { throw 'Refusing extraction cleanup outside tracking tools directory' }
    if (Test-Path -LiteralPath $resolvedStaging) { Remove-Item -LiteralPath $resolvedStaging -Recurse }
}
function Fetch-Sha512([string]$Url,[string]$Path,[string]$Expected) {
    $workingPath=$Path
    if (-not (Test-Path -LiteralPath $Path)) { $workingPath="$Path.$([Guid]::NewGuid().ToString('N')).download" }
    try {
        if ($workingPath -ne $Path) { Invoke-WebRequest -Uri $Url -OutFile $workingPath }
        $hex=(Get-FileHash -LiteralPath $workingPath -Algorithm SHA512).Hash
        $bytes=New-Object byte[] ($hex.Length/2)
        for ($i=0;$i -lt $bytes.Length;$i++) { $bytes[$i]=[Convert]::ToByte($hex.Substring($i*2,2),16) }
        if ([Convert]::ToBase64String($bytes) -cne $Expected) { throw "NuGet package digest mismatch: $Path" }
        if ($workingPath -ne $Path) { Move-Item -LiteralPath $workingPath -Destination $Path }
    } finally {
        if (($workingPath -ne $Path) -and (Test-Path -LiteralPath $workingPath)) { Remove-Item -LiteralPath $workingPath }
    }
}
function Extract-Native([string]$Package,[string]$Output,[string]$LibraryPath,[string]$LibraryName) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive=[IO.Compression.ZipFile]::OpenRead($Package)
    try {
        $entry=$archive.GetEntry($LibraryPath)
        if ($null -eq $entry) { throw "Package native library missing: $LibraryPath" }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,(Join-Path $Output $LibraryName),$true)
        foreach ($entry in $archive.Entries) {
            if (($entry.FullName -notmatch '/') -and ($entry.Name -match '^(LICENSE|ThirdPartyNotices)' -or $entry.Name -match '\.nuspec$')) {
                $target=Join-Path $Output $entry.Name
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$target,$true)
            }
        }
    } finally { $archive.Dispose() }
}
if ($Provider -eq 'DirectML') {
    $dmlRoot=Join-Path $trackingRoot 'onnxruntime-dml'
    New-Item -ItemType Directory -Force -Path $dmlRoot | Out-Null
    $ortPackage=Join-Path $trackingRoot 'microsoft.ml.onnxruntime.directml.1.24.3.nupkg'
    $dmlPackage=Join-Path $trackingRoot 'microsoft.ai.directml.1.15.4.nupkg'
    Fetch-Sha512 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.3/microsoft.ml.onnxruntime.directml.1.24.3.nupkg' $ortPackage 'ZP5FxfTPNY8FYKNwhcvBKkmfUv4S5HrCU0Yt8XfgmdSnIpqA49ehc+9Ka9N2SGok3HS8KWbJrfJZE4YqBY10rg=='
    Fetch-Sha512 'https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg' $dmlPackage '/edn9WkEq8kP1T9l2HKckYq39uPF4ezdR5kI/AK0U1zysIYPerKsubcx1suAm3LD1dTQKFP7j16gIqR7xE7yhQ=='
    Extract-Native $ortPackage $dmlRoot 'runtimes/win-x64/native/onnxruntime.dll' 'onnxruntime.dll'
    Extract-Native $ortPackage $dmlRoot 'runtimes/win-x64/native/onnxruntime_providers_shared.dll' 'onnxruntime_providers_shared.dll'
    # Preserve both packages' separate license terms without name collisions.
    $dmlLicenseRoot=Join-Path $dmlRoot 'directml-notices'
    New-Item -ItemType Directory -Force -Path $dmlLicenseRoot | Out-Null
    Extract-Native $dmlPackage $dmlLicenseRoot 'bin/x64-win/DirectML.dll' 'DirectML.dll'
    Copy-Item -LiteralPath (Join-Path $dmlLicenseRoot 'DirectML.dll') -Destination (Join-Path $dmlRoot 'DirectML.dll') -Force
    Remove-Item -LiteralPath (Join-Path $dmlLicenseRoot 'DirectML.dll')
    $runtimeRoot=$dmlRoot
}
$licenseUrl = 'https://raw.githubusercontent.com/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/object_detection_yolox/LICENSE'
Invoke-WebRequest -Uri $licenseUrl -OutFile (Join-Path $modelRoot 'LICENSE-yolox.txt')
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/models/person_reid_youtureid/LICENSE' -OutFile (Join-Path $modelRoot 'LICENSE-youtureid.txt')
$runtimeEvidence=@{ provider=$Provider; version='1.24.3'; dll_sha256=(Get-FileHash -LiteralPath (Join-Path $runtimeRoot 'onnxruntime.dll') -Algorithm SHA256).Hash.ToLowerInvariant() }
if ($Provider -eq 'DirectML') {
    $runtimeEvidence.ort_package=@{url='https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.3/microsoft.ml.onnxruntime.directml.1.24.3.nupkg';sha512_base64='ZP5FxfTPNY8FYKNwhcvBKkmfUv4S5HrCU0Yt8XfgmdSnIpqA49ehc+9Ka9N2SGok3HS8KWbJrfJZE4YqBY10rg=='}
    $runtimeEvidence.directml_package=@{url='https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg';sha512_base64='/edn9WkEq8kP1T9l2HKckYq39uPF4ezdR5kI/AK0U1zysIYPerKsubcx1suAm3LD1dTQKFP7j16gIqR7xE7yhQ=='}
} else { $runtimeEvidence.url=$runtimeUrl; $runtimeEvidence.sha256=$runtimeSha }
@{
    model = @{ url=$modelUrl; sha256=$modelSha; format='RGB float0..255, NCHW 1x3x640x640, top-left aspect letterbox114; raw YOLOX strides8/16/32' }
    reid = @{ url=$reidUrl; sha256=$reidSha; format='RGB 128x256 /255 ImageNet mean/std NCHW; L2-normalized 768D output' }
    runtime = $runtimeEvidence
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $trackingRoot 'artifacts.json') -Encoding UTF8
Write-Output "Verified YOLOX-s/YouTuReID models and ONNX Runtime 1.24.3 $Provider installed in $trackingRoot"
Write-Output 'The app loads these local files on demand; it does not download models during playback.'
