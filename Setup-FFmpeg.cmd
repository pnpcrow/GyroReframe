@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem The standalone installer runs in the unpacked app folder, with no PATH or policy changes.
pushd "%~dp0" || exit /b 1
set "PATH=%SystemRoot%\System32;%SystemRoot%"
set "version=ffmpeg-9.0.2-essentials_build"
set "url=https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/%version%.zip"
set "zip=tools\ffmpeg\%version%.zip"
set "hash=60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba"
set "ffmpeg=3256173f3f8bffd7df12227c68adf68025edb1832273a9530688a7bb1ed8edec"
set "ffprobe=f0d36ecbbdd3bcfac3efa078c96c7271c2e68b3810595552ac3b7f17e9a65c52"
if not exist "tools\ffmpeg\" mkdir "tools\ffmpeg"
if not exist "tools\ffmpeg\" goto fail
if exist "tools\ffmpeg\bin\ffmpeg.exe" call :verify "tools\ffmpeg\bin\ffmpeg.exe" %ffmpeg% || goto fail
if exist "tools\ffmpeg\bin\ffprobe.exe" call :verify "tools\ffmpeg\bin\ffprobe.exe" %ffprobe% || goto fail
if exist "tools\ffmpeg\bin\ffmpeg.exe" if exist "tools\ffmpeg\bin\ffprobe.exe" goto success
if exist "%zip%" goto unpack
echo Downloading FFmpeg 9.0.2 for Windows x64 ^(115 MB^) from
echo %url%
"%SystemRoot%\System32\curl.exe" --proto "=https" --proto-redir "=https" --fail --location --retry 2 --remove-on-error --output "%zip%" "%url%" || goto fail
:unpack
call :verify "%zip%" %hash% || goto fail
"%SystemRoot%\System32\tar.exe" -xf "%zip%" -C "tools\ffmpeg" --strip-components 1 "%version%/bin/ffmpeg.exe" "%version%/bin/ffprobe.exe" "%version%/LICENSE" "%version%/README.txt" || goto fail
call :verify "tools\ffmpeg\bin\ffmpeg.exe" %ffmpeg% || goto fail
call :verify "tools\ffmpeg\bin\ffprobe.exe" %ffprobe% || goto fail
:success
echo Verified FFmpeg and FFprobe. You can now start gyro-reframe.exe.
popd
if /I not "%~1"=="--quiet" pause
exit /b 0

:verify
"%SystemRoot%\System32\certutil.exe" -hashfile "%~1" SHA256 | "%SystemRoot%\System32\findstr.exe" /I /L /X "%~2" >nul
if errorlevel 1 (
    echo Verification failed for "%~1". Check the file before retrying.
    exit /b 1
)
exit /b 0

:fail
echo Setup did not finish. See the manual FFmpeg instructions in README.md.
popd
if /I not "%~1"=="--quiet" pause
exit /b 1
