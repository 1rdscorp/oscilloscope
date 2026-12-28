# SPDX-License-Identifier: GPL-3.0-or-later
<#
.SYNOPSIS
  Builds the program folder, the installer and the portable ZIP on Windows.
.DESCRIPTION
  Needs 64-bit Python 3.13 on PATH and, for the installer, Inno Setup 6.  Output goes to dist\out.
  CI runs this same script.
.PARAMETER SkipDependencies
  Do not run pip; use the packages that are installed.  Not for a release: their versions are not checked.
#>
[CmdletBinding()]
param([switch]$SkipDependencies)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root

function Invoke-Checked([scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE) { throw "Failed with exit code ${LASTEXITCODE}: $Command" }
}

if (-not $SkipDependencies) {
    $python = python -c "import platform; print(platform.python_version(), platform.machine())"
    if ($python -notlike '3.13.* AMD64') { throw "This build needs 64-bit Python 3.13, but PATH has Python $python." }
    # Exactly the files that are listed there, checked by SHA-256. packaging\lock_requirements.py updates the list.
    Invoke-Checked { python -m pip install --require-hashes --only-binary=:all: -r packaging\requirements-windows.txt }
    Invoke-Checked { python -m pip install --no-index --no-deps --no-build-isolation . }
}

# Official libusb release, pinned by hash.
$libusbUrl = 'https://github.com/libusb/libusb/releases/download/v1.0.30/libusb-1.0.30.7z'
$libusbHash = '7FB1DFEC805B97983763D7D0AE244320DA12ADD1003D4249C96CC4D586398C79'
$libusbDir = Join-Path $root 'build\libusb'
$archive = Join-Path $libusbDir 'libusb.7z'
New-Item -ItemType Directory -Force $libusbDir | Out-Null
if (-not (Test-Path $archive)) { Invoke-WebRequest $libusbUrl -OutFile $archive -UseBasicParsing }
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne $libusbHash) {
    Remove-Item $archive
    throw 'The downloaded libusb archive does not have the expected SHA-256.'
}
$member = 'VS2022/MS64/dll/libusb-1.0.dll'
if (Get-Command 7z -ErrorAction SilentlyContinue) {
    Invoke-Checked { 7z e -y "-o$libusbDir" $archive $member | Out-Null }
}
else {
    Invoke-Checked { tar -xf $archive -C $libusbDir --strip-components 3 $member }
}

Invoke-Checked { python packaging\windows\make_version_info.py build\version_info.txt }
Invoke-Checked { python -m PyInstaller --noconfirm --clean packaging\scopestudio.spec }

$app = Join-Path $root 'dist\ScopeStudio6022'
Copy-Item packaging\windows\driver (Join-Path $app 'driver') -Recurse -Force
Copy-Item docs (Join-Path $app 'docs') -Recurse -Force -Exclude '*.py', '__pycache__'
Invoke-Checked { python docs\make_html.py --output (Join-Path $app 'docs') }
Copy-Item LICENSE, README.md, THIRD-PARTY.md $app

$version = & "$app\ScopeStudio6022-cli.exe" --version
if ($LASTEXITCODE -or $version -notmatch '(\d+\.\d+\.\d+)') { throw "The program does not start: $version" }
$version = $Matches[1]

$out = Join-Path $root 'dist\out'
New-Item -ItemType Directory -Force $out | Out-Null
$iscc = (Get-Command iscc -ErrorAction SilentlyContinue).Source
if (-not $iscc) { $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
if (Test-Path $iscc) {
    Invoke-Checked { & $iscc /Qp "/DAppVersion=$version" "/O$out" packaging\windows\installer.iss }
}
else { Write-Warning 'Inno Setup 6 not found: no installer was built. Get it from https://jrsoftware.org/isdl.php' }

$zip = Join-Path $out "ScopeStudio6022-$version-portable.zip"
if (Test-Path $zip) { Remove-Item $zip }
New-Item -ItemType File -Force (Join-Path $app 'portable.flag') | Out-Null
if (Get-Command 7z -ErrorAction SilentlyContinue) { Invoke-Checked { 7z a -tzip -mx9 $zip $app | Out-Null } }
else { Compress-Archive $app $zip }
Remove-Item (Join-Path $app 'portable.flag')

Get-ChildItem $out | ForEach-Object { '{0}  {1}' -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name }
