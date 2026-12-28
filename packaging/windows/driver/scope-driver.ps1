# SPDX-License-Identifier: GPL-3.0-or-later
<#
.SYNOPSIS
  Binds Windows' own WinUSB driver to Hantek 6022 oscilloscopes, or removes it again.

.DESCRIPTION
  Windows accepts a driver package only if its catalog is signed by a trusted publisher. This script does
  what Zadig does, with nothing but tools that ship with Windows: it creates a code-signing certificate on
  this computer, trusts it, signs the package, destroys the private key so that nothing else can ever be
  signed with it, and adds the package with pnputil. "Uninstall" removes the package and the certificate.

  -Action Install    needs elevation
  -Action Uninstall  needs elevation
  -Action Status     prints JSON

  The log is driver-setup.log beside this script. If that cannot be written, for example on a write-protected
  portable stick, it is %windir%\Logs\ScopeStudio6022-driver-setup.log. That file exists only if the last run
  needed it.

  Exit codes: 0 ok, 3010 ok but restart needed, 2 not elevated, 3 32-bit host,
              4 Windows refused the package signature, 1 any other failure

  Windows PowerShell 5.1, 64-bit. Keep this file ASCII: 5.1 reads files without BOM as ANSI.
#>
[CmdletBinding()]
param(
    [ValidateSet('Install', 'Uninstall', 'Status')][string]$Action = 'Status',
    [string]$InfPath = '',
    [string]$LogPath = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Only modules that belong to Windows: this runs elevated, and the inherited path may name folders the user can
# write to, or those of PowerShell 7, whose modules leave Windows PowerShell without its Cert: drive.
$env:PSModulePath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\Modules"
Import-Module Microsoft.PowerShell.Security, Microsoft.PowerShell.Utility, Microsoft.PowerShell.Management

# Windows PowerShell 5.1 does not know $PSScriptRoot in the default values of parameters.
if (-not $InfPath) { $InfPath = Join-Path $PSScriptRoot 'scopestudio6022.inf' }
# Next to this script, i.e. below Program Files, where only administrators can write.
if (-not $LogPath) { $LogPath = Join-Path $PSScriptRoot 'driver-setup.log' }

$InfName   = 'scopestudio6022.inf'
$CatName   = 'scopestudio6022.cat'
$Marker    = '{6B7C2E6A-6022-4F0E-9C5B-5C0D6E9A6022}'                       # the interface GUID in the INF identifies our package
$Subject   = 'CN=Scope Studio 6022 WinUSB driver (self-signed on this PC only)'
$StateKey  = 'HKLM:\SOFTWARE\ScopeStudio6022\Driver'
$DevicePat = '^USB\\VID_04B[45]&PID_(6022|602A|2020)\\'
$PnpUtil   = Join-Path $env:SystemRoot 'System32\pnputil.exe'
# Only administrators can write there too. Everybody can read it.
$SpareLog  = Join-Path $env:SystemRoot 'Logs\ScopeStudio6022-driver-setup.log'

# Never throws: the work and the cleaning up after an error must not depend on the log.
function Log([string]$m) {
    if ($Action -eq 'Status') { return }
    $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $m
    try { Write-Host $line } catch { }
    try { Add-Content -LiteralPath $script:LogPath -Value $line -Encoding UTF8 -ErrorAction Stop }
    catch {
        if ($script:LogPath -eq $SpareLog) { return }
        $lines = "The log continues here, because $($script:LogPath) cannot be written: $($_.Exception.Message)", $line
        $script:LogPath = $SpareLog
        try { Add-Content -LiteralPath $SpareLog -Value $lines -Encoding UTF8 -ErrorAction Stop } catch { }
    }
}

function Invoke-PnpUtil([string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'            # 5.1 turns native stderr into a terminating error under Stop
    Log ('> pnputil ' + ($Arguments -join ' '))
    $out = & $PnpUtil @Arguments
    $code = $LASTEXITCODE
    foreach ($l in $out) { if ("$l".Trim()) { Log "    $l" } }
    Log "    exit code $code"
    return $code
}

# Published copies in %windir%\INF. Content match, because pnputil's text output is localised.
function Get-OurPackages {
    @(Get-ChildItem -Path (Join-Path $env:SystemRoot 'INF\oem*.inf') -ErrorAction SilentlyContinue |
        Where-Object { Select-String -LiteralPath $_.FullName -Pattern $Marker -SimpleMatch -Quiet } |
        ForEach-Object { $_.Name })
}

function Get-ForeignPackages {
    @(Get-ChildItem -Path (Join-Path $env:SystemRoot 'INF\oem*.inf') -ErrorAction SilentlyContinue |
        Where-Object {
            (Select-String -LiteralPath $_.FullName -Pattern 'VID_04B[45]&PID_(6022|602A|2020)' -Quiet) -and
            -not (Select-String -LiteralPath $_.FullName -Pattern $Marker -SimpleMatch -Quiet)
        } | ForEach-Object { $_.Name })
}

function Get-Scopes {
    @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
        Where-Object { $_.InstanceId -match $DevicePat } | ForEach-Object {
            $id = $_.InstanceId
            $p = @{}
            foreach ($k in 'DEVPKEY_Device_Service', 'DEVPKEY_Device_DriverInfPath', 'DEVPKEY_Device_ProblemCode') {
                $p[$k] = (Get-PnpDeviceProperty -InstanceId $id -KeyName $k -ErrorAction SilentlyContinue).Data
            }
            [pscustomobject]@{
                InstanceId = $id
                HardwareId = ($id -split '\\')[0..1] -join '\'
                Name       = $_.FriendlyName
                Service    = $p['DEVPKEY_Device_Service']
                Inf        = $p['DEVPKEY_Device_DriverInfPath']
                Problem    = $p['DEVPKEY_Device_ProblemCode']
                Ready      = ($p['DEVPKEY_Device_Service'] -eq 'WinUSB')     # -eq is case-insensitive
            }
        })
}

function Open-Store([string]$Name) {
    $s = New-Object System.Security.Cryptography.X509Certificates.X509Store($Name, 'LocalMachine')
    $s.Open('ReadWrite')
    return $s
}

function Remove-OurCertificates([string]$Keep = '', [string]$Only = '') {
    foreach ($name in 'Root', 'TrustedPublisher', 'CA') {
        $s = Open-Store $name
        try {
            foreach ($c in @($s.Certificates | Where-Object {
                        $_.Subject -eq $Subject -and $_.Thumbprint -ne $Keep -and (-not $Only -or $_.Thumbprint -eq $Only) })) {
                Log "removing certificate $($c.Thumbprint) from LocalMachine\$name"
                $s.Remove($c)
            }
        } finally { $s.Close() }
    }
    # A private key can only be left here if a previous run was killed half way.
    Get-ChildItem Cert:\LocalMachine\My | Where-Object { $_.Subject -eq $Subject } |
        ForEach-Object { Remove-Item -LiteralPath $_.PSPath -DeleteKey -Force }
}

function New-Stage {
    $d = Join-Path $env:SystemRoot ('Temp\scopestudio6022-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $d | Out-Null
    & (Join-Path $env:SystemRoot 'System32\icacls.exe') $d /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' '*S-1-5-18:(OI)(CI)F' /q | Out-Null
    return $d
}

function Invoke-ForceBind([string]$HardwareId, [string]$Inf) {
    if (-not ('ScopeStudio.NewDev' -as [type])) {
        Add-Type -Namespace ScopeStudio -Name NewDev -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("newdev.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true, EntryPoint = "UpdateDriverForPlugAndPlayDevicesW")]
[return: System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)]
public static extern bool UpdateDriver(System.IntPtr hwnd, string hardwareId, string fullInfPath, uint flags,
    [System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)] out bool reboot);
'@
    }
    $reboot = $false
    $ok = [ScopeStudio.NewDev]::UpdateDriver([IntPtr]::Zero, $HardwareId, $Inf, 1, [ref]$reboot)   # 1 = INSTALLFLAG_FORCE
    $err = [System.Runtime.InteropServices.Marshal]::GetLastWin32Error()
    Log ('force-bind {0}: ok={1} error=0x{2:X8} reboot={3}' -f $HardwareId, $ok, $err, $reboot)
    return $reboot
}

function Install-Driver {
    $oldPackages = Get-OurPackages
    $foreign = Get-ForeignPackages
    if ($foreign) { Log "other driver packages for this scope (left installed): $($foreign -join ', ')" }
    $reboot = $false
    $added = $false
    $thumb = ''
    $stage = New-Stage
    try {
        # Unique, current DriverVer: with equal rank Windows prefers the newest date, and a unique INF
        # keeps every (INF, catalog, certificate) triple separate in the driver store.
        $now = [DateTime]::UtcNow
        $inv = [Globalization.CultureInfo]::InvariantCulture
        $ver = '{0},1.0.{1}.{2}' -f $now.ToString('MM\/dd\/yyyy', $inv), ($now - [DateTime]'2026-01-01').Days, [int][math]::Floor($now.TimeOfDay.TotalSeconds / 2)
        $text = [IO.File]::ReadAllText($InfPath) -replace '(?m)^DriverVer\s*=[^\r\n]*', "DriverVer   = $ver"
        $inf = Join-Path $stage $InfName
        $cat = Join-Path $stage $CatName
        [IO.File]::WriteAllText($inf, $text, [Text.Encoding]::ASCII)

        $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $Subject -CertStoreLocation Cert:\LocalMachine\My `
            -KeyExportPolicy NonExportable -KeyAlgorithm RSA -KeyLength 3072 -HashAlgorithm SHA256 `
            -NotAfter (Get-Date).AddYears(15)
        $thumb = $cert.Thumbprint
        try {
            $public = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2(, $cert.Export('Cert'))
            foreach ($name in 'Root', 'TrustedPublisher') {
                $s = Open-Store $name
                try { $s.Add($public) } finally { $s.Close() }
            }
            New-FileCatalog -Path $inf -CatalogFilePath $cat -CatalogVersion 2.0 | Out-Null
            $sig = Set-AuthenticodeSignature -FilePath $cat -Certificate $cert -HashAlgorithm SHA256
            Log "certificate $thumb, catalog signature: $($sig.Status) $($sig.StatusMessage)"
        } finally {
            Remove-Item -LiteralPath "Cert:\LocalMachine\My\$thumb" -DeleteKey -Force     # nothing else can ever be signed with it
        }

        $code = Invoke-PnpUtil @('/add-driver', $inf, '/install')
        if ($code -notin 0, 259, 3010, 1641) {
            Log 'Windows refused the package. See %windir%\INF\setupapi.dev.log'
            Remove-OurCertificates -Only $thumb          # a previously installed package keeps its own certificate
            return 4
        }
        $added = $true
        if ($code -in 3010, 1641) { $reboot = $true }

        $new = @(Get-OurPackages | Where-Object { $_ -notin $oldPackages })
        Log "published as: $($new -join ', ')"
        foreach ($hw in @(Get-Scopes | Where-Object { -not $_.Ready } | ForEach-Object { $_.HardwareId } | Select-Object -Unique)) {
            try { if (Invoke-ForceBind $hw $inf) { $reboot = $true } }
            catch { Log "force-bind $hw failed: $($_.Exception.Message)" }   # e.g. Add-Type under Constrained Language Mode
        }
        if ($new) {                                # only drop the previous package once the new one is in
            foreach ($p in $oldPackages) { Invoke-PnpUtil @('/delete-driver', $p, '/uninstall') | Out-Null }
            Remove-OurCertificates -Keep $thumb
        }
        Invoke-PnpUtil @('/scan-devices') | Out-Null   # 2004+; harmless failure on 1809-1909
        if (-not (Test-Path $StateKey)) { New-Item -Path $StateKey -Force | Out-Null }
        Set-ItemProperty $StateKey Package ($new -join ',')
        Set-ItemProperty $StateKey Certificate $thumb
        foreach ($d in Get-Scopes) { Log "now: $($d.InstanceId) service=$($d.Service) inf=$($d.Inf)" }
        if ($reboot) { return 3010 }
        return 0
    } catch {
        if ($thumb -and -not $added) { Remove-OurCertificates -Only $thumb }
        throw
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Uninstall-Driver {
    $reboot = $false
    foreach ($p in Get-OurPackages) {
        $code = Invoke-PnpUtil @('/delete-driver', $p, '/uninstall')
        if ($code -eq 3010) { $reboot = $true }
        elseif ($code -ne 0) { Invoke-PnpUtil @('/delete-driver', $p, '/force') | Out-Null }
    }
    Remove-OurCertificates
    Remove-Item -Path $StateKey -Recurse -Force -ErrorAction SilentlyContinue
    Invoke-PnpUtil @('/scan-devices') | Out-Null
    if (Get-OurPackages) { return 1 }
    if ($reboot) { return 3010 }
    return 0
}

if ($Action -eq 'Status') {
    $arch = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment').PROCESSOR_ARCHITECTURE
    [pscustomobject]@{
        NativeArchitecture = $arch
        OurPackages        = @(Get-OurPackages)
        OtherPackages      = @(Get-ForeignPackages)
        Devices            = @(Get-Scopes)
    } | ConvertTo-Json -Depth 4
    exit 0
}
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { exit 2 }
if ([Environment]::Is64BitOperatingSystem -and -not [Environment]::Is64BitProcess) { exit 3 }
# The installer and any number of running programs can ask for this at the same time.
$turn = New-Object System.Threading.Mutex($false, 'Global\ScopeStudio6022-driver')
try { [void]$turn.WaitOne(120000) } catch [System.Threading.AbandonedMutexException] { }
try {
    Remove-Item -LiteralPath $SpareLog -Force -ErrorAction SilentlyContinue
    Log "$Action on $([Environment]::OSVersion.VersionString)"
    $rc = if ($Action -eq 'Install') { Install-Driver } else { Uninstall-Driver }
    $rc = @($rc)[-1]
    Log "result $rc"
    exit $rc
} catch {
    Log "ERROR: $($_.Exception.Message) at $($_.InvocationInfo.PositionMessage)"
    exit 1
}
