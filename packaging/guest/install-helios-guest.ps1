#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Unattended Windows 10/11 guest installer for the Helios Vulkan 1.3 ICD,
  Microsoft WHQL-signed virtio-win ivshmem/viosock transport drivers,
  helios-ctl per-app binder/launcher, and DXVK / VKD3D-Proton / Mesa Zink layers.

.DESCRIPTION
  Deploys Helios cleanly under C:\Program Files\Infinibay\Helios without ever
  modifying C:\Windows\System32 (preserving DWM, Explorer, and Secure Boot).
#>
[CmdletBinding()]
param(
    [string]$InstallDir = "C:\Program Files\Infinibay\Helios",
    [string]$SourceDir = "",
    [string]$VirtioIsoDrive = "",
    [ValidateSet("auto", "shm", "vsock", "tcp")]
    [string]$Transport = "auto",
    [ValidateSet("hybrid", "direct", "readback", "tcp")]
    [string]$PresentMode = "hybrid",
    [string]$Vkd3dFeatureLevel = "",
    [string]$Vkd3dDebug = "none",
    [string]$DxvkLogLevel = "none",
    [string[]]$BindDir = @(),
    [string[]]$UmdAllowList = @(),
    [string]$CertThumbprint = "",
    [switch]$WddmMode,
    [switch]$SkipBindSteam,
    [switch]$UseRedHatIvshmem,
    [switch]$UseRedHatViogpu,
    [switch]$KeepDxvkConf,
    [switch]$SkipDrivers,
    [switch]$Uninstall
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($SourceDir)) {
    $SourceDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
}

$Reg64 = "HKLM:\SOFTWARE\Khronos\Vulkan\Drivers"
$Reg32 = "HKLM:\SOFTWARE\WOW6432Node\Khronos\Vulkan\Drivers"
$EnvRegKey = "HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment"
$IcdJson64 = Join-Path $InstallDir "bin\helios_vk_icd.json"
$IcdJson32 = Join-Path $InstallDir "bin\helios_vk_icd_x86.json"
$ShellKey = "Registry::HKEY_CLASSES_ROOT\exefile\shell\RunWithHeliosGPU"
$BinDir = Join-Path $InstallDir "bin"

function Update-MachinePath {
    param(
        [string]$Entry,
        [switch]$Remove
    )
    $current = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($current)) {
        $parts = @($current.Split(';') | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    }
    $normEntry = $Entry.TrimEnd('\')
    $filtered = @($parts | Where-Object { $_.TrimEnd('\') -ine $normEntry })
    if (-not $Remove) {
        $filtered += $normEntry
    }
    $newPath = ($filtered -join ';')
    if ($newPath -ne $current) {
        [Environment]::SetEnvironmentVariable("Path", $newPath, "Machine")
    }
}

function Remove-MachineEnvVar {
    param([string]$Name)
    [Environment]::SetEnvironmentVariable($Name, $null, "Machine")
    if (Test-Path $EnvRegKey) {
        Remove-ItemProperty -Path $EnvRegKey -Name $Name -ErrorAction SilentlyContinue
    }
}

function Find-VirtioDriverInf {
    param(
        [string]$DriverName,
        [string]$InfLeaf
    )
    # 1. Bundled driver inside $SourceDir\drivers\<DriverName>\<InfLeaf>
    $bundled = Join-Path $SourceDir "drivers\$DriverName\$InfLeaf"
    if (Test-Path $bundled) {
        return $bundled
    }

    # 2. Explicit -VirtioIsoDrive or auto-discovered virtio-win ISO drive (D..Z)
    $drives = @()
    if (-not [string]::IsNullOrWhiteSpace($VirtioIsoDrive)) {
        $d = $VirtioIsoDrive.TrimEnd('\', ':')
        $drives = @("${d}:")
    } else {
        foreach ($letter in @('D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z')) {
            if (Test-Path "${letter}:\") {
                $drives += "${letter}:"
            }
        }
    }

    foreach ($drvRoot in $drives) {
        foreach ($osSub in @("w11\amd64", "w10\amd64")) {
            $cand = Join-Path $drvRoot "$DriverName\$osSub\$InfLeaf"
            if (Test-Path $cand) {
                return $cand
            }
        }
    }
    return $null
}

function Remove-Helios {
    Write-Host "[helios] Uninstalling Helios Windows guest components..."
    $ctlBin = Join-Path $BinDir "helios-ctl.exe"
    if (Test-Path $ctlBin) {
        try {
            & $ctlBin unbind --all | Out-Host
        } catch {
            Write-Warning "[helios] helios-ctl unbind --all returned an error: $($_.Exception.Message)"
        }
    }
    if (Test-Path $Reg64) {
        Remove-ItemProperty -Path $Reg64 -Name $IcdJson64 -ErrorAction SilentlyContinue
    }
    if (Test-Path $Reg32) {
        Remove-ItemProperty -Path $Reg32 -Name $IcdJson32 -ErrorAction SilentlyContinue
    }
    if (Test-Path $ShellKey) {
        Remove-Item -Path $ShellKey -Recurse -Force -ErrorAction SilentlyContinue
    }
    foreach ($var in @("HELIOS_TRANSPORT", "HELIOS_PRESENT_MODE", "DXVK_CONFIG_FILE", "DXVK_LOG_LEVEL", "DXVK_STATE_CACHE_PATH", "VKD3D_FEATURE_LEVEL", "VKD3D_DEBUG", "VKD3D_SHADER_CACHE_PATH")) {
        Remove-MachineEnvVar -Name $var
    }
    Update-MachinePath -Entry $BinDir -Remove
    if (Get-Service -Name "HeliosGuestAgent" -ErrorAction SilentlyContinue) {
        Stop-Service -Name "HeliosGuestAgent" -Force -ErrorAction SilentlyContinue
        & sc.exe delete HeliosGuestAgent | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "[helios] sc.exe delete HeliosGuestAgent exited with code $LASTEXITCODE"
        }
    }
    # Clean up WDDM 2.x UmdAllowList registry key & staged helios_kmd.inf OEM driver store entry if present
    $wddmRegPath = "HKLM:\SOFTWARE\Infinibay\Helios"
    if (Test-Path $wddmRegPath) {
        Remove-ItemProperty -Path $wddmRegPath -Name "UmdAllowList" -ErrorAction SilentlyContinue
    }
    try {
        $pnpOut = (& pnputil.exe /enum-drivers 2>$null | Out-String)
        $blocks = $pnpOut -split "(?:\r?\n){2,}"
        foreach ($blk in $blocks) {
            if ($blk -imatch 'helios_kmd\.inf' -and $blk -match '(?i)(oem\d+\.inf)') {
                $oemInf = $Matches[1]
                Write-Host "[helios] Removing WDDM driver store package $oemInf (helios_kmd.inf)..."
                & pnputil.exe /delete-driver $oemInf /uninstall /force | Out-Host
            }
        }
    } catch {
        Write-Warning "[helios] Could not enumerate/remove helios_kmd.inf from driver store: $($_.Exception.Message)"
    }
    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    Write-Host "[helios] Uninstall complete."
}

if ($Uninstall) {
    Remove-Helios
    exit 0
}

Write-Host "[helios] Installing Helios guest stack into $InstallDir ..."
$Dirs = @(
    "bin",
    "cuda\x64", "cuda\x32",
    "dxvk\x64", "dxvk\x32",
    "vkd3d\x64", "vkd3d\x32",
    "zink\x64", "zink\x32",
    "drivers\helios_kmd", "drivers\helios_shm", "drivers\helios_vga", "drivers\ivshmem", "drivers\viogpudo", "drivers\viosock"
)
foreach ($sub in $Dirs) {
    New-Item -Path (Join-Path $InstallDir $sub) -ItemType Directory -Force | Out-Null
}

$script:HeliosRebootRequiredForTestSigning = $false

function Test-WindowsLiveTestSigningEnabled {
    try {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class HeliosCodeIntegrity {
    [StructLayout(LayoutKind.Sequential)]
    public struct SYSTEM_CODEINTEGRITY_INFORMATION {
        public uint Length;
        public uint CodeIntegrityOptions;
    }
    [DllImport("ntdll.dll")]
    public static extern int NtQuerySystemInformation(
        int SystemInformationClass,
        ref SYSTEM_CODEINTEGRITY_INFORMATION SystemInformation,
        int SystemInformationLength,
        out int ReturnLength);
}
"@ -ErrorAction SilentlyContinue
        $info = New-Object HeliosCodeIntegrity+SYSTEM_CODEINTEGRITY_INFORMATION
        $info.Length = 8
        $info.CodeIntegrityOptions = 0
        $retLen = 0
        # SystemCodeIntegrityInformation = 103; CODEINTEGRITY_OPTION_TESTSIGN = 0x02
        $status = [HeliosCodeIntegrity]::NtQuerySystemInformation(103, [ref]$info, 8, [ref]$retLen)
        return ($status -eq 0 -and (($info.CodeIntegrityOptions -band 0x02) -ne 0))
    } catch {
        return $false
    }
}

function Test-WindowsBcdTestSigningEnabled {
    try {
        $bcdOut = (& bcdedit.exe /enum "{current}" 2>$null | Out-String)
        # Match localized bcdedit boolean strings (EN Yes, ES Sí/Si, FR Oui, DE Ja, PT Sim, IT Sì, PL Tak, CS Ano, TR Evet, RU Да, etc.)
        return ($bcdOut -match "(?mi)^\s*testsigning\s+(Yes|S[ií]|Oui|Ja|Sim|S[iì]|Tak|Ano|Evet|Да|是|はい|예|1|True)\b")
    } catch {
        return $false
    }
}

function Test-WindowsSecureBootEnabled {
    try {
        return [bool](Confirm-SecureBootUEFI -ErrorAction Stop)
    } catch {
        # Legacy BIOS or unsupported firmware -> Secure Boot is not enabled.
        return $false
    }
}

function Test-WindowsTestSigningEnabled {
    return ((Test-WindowsLiveTestSigningEnabled) -or (Test-WindowsBcdTestSigningEnabled))
}

function Invoke-HeliosForceBindPci {
    param(
        [string]$HardwareId,
        [string]$InfPath,
        [string]$Label
    )
    try {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class HeliosDriverBind {
    [DllImport("newdev.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool UpdateDriverForPlugAndPlayDevicesW(
        IntPtr hwndParent,
        string hardwareId,
        string fullInfPath,
        uint installFlags,
        out bool rebootRequired);
}
"@ -ErrorAction SilentlyContinue
        $reboot = $false
        # INSTALLFLAG_FORCE = 0x1
        $ok = [HeliosDriverBind]::UpdateDriverForPlugAndPlayDevicesW([IntPtr]::Zero, $HardwareId, $InfPath, 1, [ref]$reboot)
        if ($ok) {
            Write-Host "[helios] Bound $Label to $HardwareId (rebootRequired=$reboot)"
            return $true
        } else {
            $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
            Write-Warning "[helios] UpdateDriverForPlugAndPlayDevicesW for $Label ($HardwareId) returned error $err"
            return $false
        }
    } catch {
        Write-Warning "[helios] $Label force-bind helper failed: $($_.Exception.Message)"
        return $false
    }
}

function Add-HeliosCertToMachineStores {
    param([System.Security.Cryptography.X509Certificates.X509Certificate2]$Cert)
    if (-not $Cert) { return }
    # Import public certificate only so private keys remain exclusively in LocalMachine\My.
    $pubCert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2(,$Cert.RawData)
    foreach ($storeName in @("TrustedPublisher", "Root")) {
        $store = New-Object System.Security.Cryptography.X509Certificates.X509Store($storeName, "LocalMachine")
        try {
            $store.Open("ReadWrite")
            $store.Add($pubCert)
        } finally {
            $store.Close()
        }
    }
}

function Clear-HeliosReadOnlyAttributes {
    param([string]$TargetPath)
    if (-not (Test-Path $TargetPath)) { return }
    Get-ChildItem -Path $TargetPath -File -Recurse -Force -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.IsReadOnly) {
            $_.IsReadOnly = $false
        }
    }
}

function Ensure-HeliosDriverTestSignedCatalog {
    param(
        [string]$DriverName,
        [string]$DriverDir,
        [string]$InfPath,
        [string]$SysPath,
        [string]$CatPath
    )
    if (-not (Test-Path $InfPath) -or -not (Test-Path $SysPath)) {
        Write-Warning "[helios] Missing ${DriverName}.inf or ${DriverName}.sys in $DriverDir; cannot generate catalog."
        return $false
    }
    try {
        $subject = "CN=Infinibay Helios Test Driver"
        $cert = Get-ChildItem -Path "Cert:\LocalMachine\My" -ErrorAction SilentlyContinue |
            Where-Object {
                $_.Subject -eq $subject -and
                $_.HasPrivateKey -and
                $_.NotAfter -gt (Get-Date).AddDays(7)
            } |
            Sort-Object NotAfter -Descending |
            Select-Object -First 1

        if (-not $cert) {
            Write-Host "[helios] Creating local test-signing certificate ($subject)..."
            $cert = New-SelfSignedCertificate `
                -Type CodeSigningCert `
                -Subject $subject `
                -CertStoreLocation "Cert:\LocalMachine\My" `
                -KeyAlgorithm RSA `
                -KeyLength 2048 `
                -HashAlgorithm SHA256 `
                -NotAfter (Get-Date).AddYears(5)
        }

        Add-HeliosCertToMachineStores -Cert $cert

        # 1. Sign <DriverName>.sys BEFORE hashing it into the catalog so catalog hashes match.
        Clear-HeliosReadOnlyAttributes -TargetPath $DriverDir
        $sysSig = Set-AuthenticodeSignature -FilePath $SysPath -Certificate $cert -HashAlgorithm SHA256
        if ($sysSig.Status -ne "Valid") {
            Write-Warning "[helios] Signing ${DriverName}.sys returned status $($sysSig.Status): $($sysSig.StatusMessage)"
            return $false
        }

        # 2. Generate <DriverName>.cat from a clean staging folder containing ONLY the INF + SYS
        #    so no extraneous files (old .cat, .cer, README) pollute the catalog hash table.
        $catStage = Join-Path ([System.IO.Path]::GetTempPath()) ("helios-cat-" + [Guid]::NewGuid().ToString("N"))
        New-Item -Path $catStage -ItemType Directory -Force | Out-Null
        try {
            Copy-Item -Path $InfPath -Destination (Join-Path $catStage "${DriverName}.inf") -Force
            Copy-Item -Path $SysPath -Destination (Join-Path $catStage "${DriverName}.sys") -Force
            if (Test-Path $CatPath) {
                Remove-Item -Path $CatPath -Force -ErrorAction SilentlyContinue
            }
            New-FileCatalog -Path $catStage -CatalogFilePath $CatPath -CatalogVersion 2.0 | Out-Null
        } finally {
            Remove-Item -Path $catStage -Recurse -Force -ErrorAction SilentlyContinue
        }

        # 3. Sign the generated catalog with the same trusted test certificate.
        $catSig = Set-AuthenticodeSignature -FilePath $CatPath -Certificate $cert -HashAlgorithm SHA256
        if ($catSig.Status -ne "Valid") {
            Write-Warning "[helios] Signing ${DriverName}.cat returned status $($catSig.Status): $($catSig.StatusMessage)"
            return $false
        }

        Write-Host "[helios] Generated and test-signed ${DriverName}.sys + ${DriverName}.cat (thumbprint $($cert.Thumbprint))"
        return $true
    } catch {
        Write-Warning "[helios] Failed to generate/sign ${DriverName}.cat: $($_.Exception.Message)"
        return $false
    }
}

function Install-HeliosCustomKernelDriver {
    param(
        [string]$DriverName,
        [string]$HardwareId,
        [string]$Description,
        [string]$FallbackDescription
    )
    $srcInf = Join-Path $SourceDir "drivers\$DriverName\${DriverName}.inf"
    if (-not (Test-Path $srcInf)) {
        return $false
    }

    $srcDirDrv = Split-Path $srcInf -Parent
    $dstDir = Join-Path $InstallDir "drivers\$DriverName"
    Clear-HeliosReadOnlyAttributes -TargetPath $dstDir
    Copy-Item -Path (Join-Path $srcDirDrv "*") -Destination $dstDir -Recurse -Force
    Clear-HeliosReadOnlyAttributes -TargetPath $dstDir
    $dstInf = Join-Path $dstDir "${DriverName}.inf"
    $dstSys = Join-Path $dstDir "${DriverName}.sys"
    $dstCat = Join-Path $dstDir "${DriverName}.cat"

    # Import pre-signed test/publisher certificate into Root & TrustedPublisher if present
    $sigFile = if (Test-Path $dstCat) { $dstCat } elseif (Test-Path $dstSys) { $dstSys } else { $null }
    $isTrustedSig = $false
    if ($sigFile) {
        try {
            $sig = Get-AuthenticodeSignature -FilePath $sigFile -ErrorAction SilentlyContinue
            if ($sig -and $sig.SignerCertificate) {
                Add-HeliosCertToMachineStores -Cert $sig.SignerCertificate
                $sigAfter = Get-AuthenticodeSignature -FilePath $sigFile -ErrorAction SilentlyContinue
                if ($sigAfter -and $sigAfter.Status -eq "Valid" -and (Test-Path $dstCat)) {
                    $catSigAfter = Get-AuthenticodeSignature -FilePath $dstCat -ErrorAction SilentlyContinue
                    if ($catSigAfter -and $catSigAfter.Status -eq "Valid") {
                        $isTrustedSig = $true
                    }
                }
            }
        } catch {
            Write-Warning "[helios] Could not import ${DriverName} cert: $($_.Exception.Message)"
        }
    }

    $liveTestSign = Test-WindowsLiveTestSigningEnabled
    $bcdTestSign = Test-WindowsBcdTestSigningEnabled
    $secureBootOn = Test-WindowsSecureBootEnabled
    if (-not $isTrustedSig -and -not $liveTestSign -and -not $bcdTestSign -and -not $secureBootOn) {
        Write-Host "[helios] Secure Boot is OFF; enabling Windows test-signing in BCD for ${DriverName}.sys..."
        & bcdedit.exe /set "{current}" testsigning on | Out-Host
        if ($LASTEXITCODE -eq 0) {
            $bcdTestSign = $true
            $script:HeliosRebootRequiredForTestSigning = $true
        } else {
            Write-Warning "[helios] bcdedit /set {current} testsigning on exited with code $LASTEXITCODE"
        }
    }

    $testSignOn = ($liveTestSign -or $bcdTestSign)
    # INF declares CatalogFile = <DriverName>.cat; pnputil fails with 0xE000022F if the catalog is
    # missing or unsigned. When testsigning is enabled and no valid signed catalog was bundled,
    # generate and test-sign <DriverName>.sys + <DriverName>.cat via built-in PowerShell cmdlets.
    $driverPackageReady = $isTrustedSig
    if (-not $driverPackageReady -and $testSignOn) {
        $driverPackageReady = Ensure-HeliosDriverTestSignedCatalog `
            -DriverName $DriverName -DriverDir $dstDir -InfPath $dstInf -SysPath $dstSys -CatPath $dstCat
    }

    if ($driverPackageReady) {
        Write-Host "[helios] Installing custom ${Description}: ${DriverName}.sys ($dstInf)"
        & pnputil.exe /add-driver $dstInf /install | Out-Host
        if ($LASTEXITCODE -eq 0 -or $LASTEXITCODE -eq 259 -or $LASTEXITCODE -eq 3010) {
            $bound = Invoke-HeliosForceBindPci -HardwareId $HardwareId -InfPath $dstInf -Label "${DriverName}.sys"
            if (-not $isTrustedSig -and -not $liveTestSign) {
                $script:HeliosRebootRequiredForTestSigning = $true
                Write-Warning "[helios] ${DriverName}.sys is staged and test-signing is enabled in BCD, but the running kernel has not yet booted with test-signing. Reboot Windows once to activate ${DriverName}.sys."
                return $true
            }
            return $bound
        } else {
            Write-Warning "[helios] pnputil returned exit code $LASTEXITCODE for ${DriverName}.inf; will fall back to $FallbackDescription"
            return $false
        }
    } else {
        Write-Warning "[helios] ${DriverName}.sys requires either WHQL attestation signing or Windows test-signing enabled ('bcdedit /set testsigning on' with Secure Boot OFF). Falling back to $FallbackDescription."
        return $false
    }
}

function Test-HeliosWddmPciPresent {
    try {
        $devs = @(Get-CimInstance -ClassName Win32_PnPEntity -ErrorAction SilentlyContinue | Where-Object {
            $_.PNPDeviceID -match 'VEN_4859&DEV_0201'
        })
        return ($devs.Count -gt 0)
    } catch {
        return $false
    }
}

function Get-HeliosSigningCertificate {
    param([string]$Thumbprint)
    if (-not [string]::IsNullOrWhiteSpace($Thumbprint)) {
        $normThumb = ($Thumbprint -replace '[^0-9A-Fa-f]', '').ToUpperInvariant()
        $cert = Get-ChildItem -Path "Cert:\LocalMachine\My" -ErrorAction SilentlyContinue |
            Where-Object { $_.Thumbprint -ieq $normThumb -and $_.HasPrivateKey } |
            Select-Object -First 1
        if (-not $cert) {
            throw "[helios] Requested signing certificate thumbprint $normThumb not found in Cert:\LocalMachine\My"
        }
        return $cert
    }
    $subject = "CN=Infinibay Helios Test Driver"
    $cert = Get-ChildItem -Path "Cert:\LocalMachine\My" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Subject -eq $subject -and
            $_.HasPrivateKey -and
            $_.NotAfter -gt (Get-Date).AddDays(7)
        } |
        Sort-Object NotAfter -Descending |
        Select-Object -First 1
    if (-not $cert) {
        Write-Host "[helios] Creating local test-signing certificate ($subject)..."
        $cert = New-SelfSignedCertificate `
            -Type CodeSigningCert `
            -Subject $subject `
            -CertStoreLocation "Cert:\LocalMachine\My" `
            -KeyAlgorithm RSA `
            -KeyLength 2048 `
            -HashAlgorithm SHA256 `
            -NotAfter (Get-Date).AddYears(5)
    }
    return $cert
}

function Ensure-HeliosWddmSignedPackage {
    param(
        [string]$DriverDir,
        [string]$InfPath,
        [string]$SysPath,
        [string]$CatPath
    )
    if (-not (Test-Path $InfPath) -or -not (Test-Path $SysPath)) {
        Write-Warning "[helios] Missing helios_kmd.inf or helios_kmd.sys in $DriverDir; cannot sign WDDM package."
        return $false
    }
    try {
        $cert = Get-HeliosSigningCertificate -Thumbprint $CertThumbprint
        Add-HeliosCertToMachineStores -Cert $cert

        # 1. Authenticode-sign helios_kmd.sys AND ALL 6 UMD DLLs BEFORE catalog generation (mandatory for DWM/Chromium CIG!)
        Clear-HeliosReadOnlyAttributes -TargetPath $DriverDir
        $umdDlls = @(
            "helios_umd11.dll", "helios_umd11_32.dll",
            "helios_ogl.dll", "helios_ogl_32.dll",
            "helios_umd12.dll", "helios_umd12_32.dll"
        )
        $filesToHash = @($InfPath, $SysPath)
        $sysSig = Set-AuthenticodeSignature -FilePath $SysPath -Certificate $cert -HashAlgorithm SHA256
        if ($sysSig.Status -ne "Valid") {
            Write-Warning "[helios] Signing helios_kmd.sys failed: $($sysSig.Status) ($($sysSig.StatusMessage))"
            return $false
        }
        $signedUmds = 0
        foreach ($dllName in $umdDlls) {
            $dllPath = Join-Path $DriverDir $dllName
            if (Test-Path $dllPath) {
                $dllSig = Set-AuthenticodeSignature -FilePath $dllPath -Certificate $cert -HashAlgorithm SHA256
                if ($dllSig.Status -ne "Valid") {
                    Write-Warning "[helios] Signing $dllName failed: $($dllSig.Status) ($($dllSig.StatusMessage))"
                    return $false
                }
                $filesToHash += $dllPath
                $signedUmds++
            }
        }

        # 2. Generate helios_kmd.cat from clean staging directory containing ONLY INF + SYS + signed UMD DLLs
        $catStage = Join-Path ([System.IO.Path]::GetTempPath()) ("helios-wddm-cat-" + [Guid]::NewGuid().ToString("N"))
        New-Item -Path $catStage -ItemType Directory -Force | Out-Null
        try {
            foreach ($f in $filesToHash) {
                Copy-Item -Path $f -Destination (Join-Path $catStage (Split-Path $f -Leaf)) -Force
            }
            if (Test-Path $CatPath) { Remove-Item -Path $CatPath -Force -ErrorAction SilentlyContinue }
            New-FileCatalog -Path $catStage -CatalogFilePath $CatPath -CatalogVersion 2.0 | Out-Null
        } finally {
            Remove-Item -Path $catStage -Recurse -Force -ErrorAction SilentlyContinue
        }

        # 3. Sign helios_kmd.cat with the same SHA-256 certificate
        $catSig = Set-AuthenticodeSignature -FilePath $CatPath -Certificate $cert -HashAlgorithm SHA256
        if ($catSig.Status -ne "Valid") {
            Write-Warning "[helios] Signing helios_kmd.cat failed: $($catSig.Status) ($($catSig.StatusMessage))"
            return $false
        }

        Write-Host "[helios] Signed WDDM 2.x package: helios_kmd.sys + $signedUmds UMD DLL(s) + helios_kmd.cat (thumbprint $($cert.Thumbprint))"
        return $true
    } catch {
        Write-Warning "[helios] Failed to sign WDDM 2.x driver package: $($_.Exception.Message)"
        return $false
    }
}

function Install-HeliosWddmDriver {
    $srcInf = Join-Path $SourceDir "drivers\helios_kmd\helios_kmd.inf"
    if (-not (Test-Path $srcInf)) {
        Write-Warning "[helios] WDDM 2.x driver package not found at $srcInf"
        return $false
    }
    $srcDirDrv = Split-Path $srcInf -Parent
    $dstDir = Join-Path $InstallDir "drivers\helios_kmd"
    Clear-HeliosReadOnlyAttributes -TargetPath $dstDir
    Copy-Item -Path (Join-Path $srcDirDrv "*") -Destination $dstDir -Recurse -Force
    Clear-HeliosReadOnlyAttributes -TargetPath $dstDir
    $dstInf = Join-Path $dstDir "helios_kmd.inf"
    $dstSys = Join-Path $dstDir "helios_kmd.sys"
    $dstCat = Join-Path $dstDir "helios_kmd.cat"

    # Configure optional M3->M4 UmdAllowList registry gate (or clear stale key when empty)
    $wddmRegPath = "HKLM:\SOFTWARE\Infinibay\Helios"
    if ($UmdAllowList.Count -gt 0) {
        New-Item -Path $wddmRegPath -Force | Out-Null
        New-ItemProperty -Path $wddmRegPath -Name "UmdAllowList" -Value $UmdAllowList -PropertyType MultiString -Force | Out-Null
        Write-Host "[helios] Configured WDDM UmdAllowList: $($UmdAllowList -join ', ')"
    } elseif (Test-Path $wddmRegPath) {
        Remove-ItemProperty -Path $wddmRegPath -Name "UmdAllowList" -ErrorAction SilentlyContinue
    }

    $liveTestSign = Test-WindowsLiveTestSigningEnabled
    $bcdTestSign = Test-WindowsBcdTestSigningEnabled
    $secureBootOn = Test-WindowsSecureBootEnabled
    if ([string]::IsNullOrWhiteSpace($CertThumbprint) -and -not $liveTestSign -and -not $bcdTestSign -and -not $secureBootOn) {
        Write-Host "[helios] Secure Boot is OFF; enabling Windows test-signing in BCD for helios_kmd.sys..."
        & bcdedit.exe /set "{current}" testsigning on | Out-Host
        if ($LASTEXITCODE -eq 0) {
            $bcdTestSign = $true
            $script:HeliosRebootRequiredForTestSigning = $true
        }
    }

    $pkgReady = Ensure-HeliosWddmSignedPackage -DriverDir $dstDir -InfPath $dstInf -SysPath $dstSys -CatPath $dstCat
    if (-not $pkgReady) { return $false }

    # Remove any prior helios_kmd.inf entry in DriverStore before adding the newly signed package
    # so upgrades with identical INF DriverVer replace the staged binary cleanly instead of no-oping.
    try {
        $pnpList = (& pnputil.exe /enum-drivers 2>$null | Out-String)
        foreach ($block in ($pnpList -split "(\r?\n){2,}")) {
            if ($block -match "helios_kmd\.inf" -and $block -match "(oem\d+\.inf)") {
                $oldOem = $Matches[1]
                Write-Host "[helios] Replacing prior DriverStore package $oldOem (helios_kmd.inf)..."
                & pnputil.exe /delete-driver $oldOem /uninstall | Out-Host
            }
        }
    } catch { }

    Write-Host "[helios] Installing unified WDDM 2.x KMD + UMDs: helios_kmd.inf ($dstInf)"
    & pnputil.exe /add-driver $dstInf /install | Out-Host
    if ($LASTEXITCODE -eq 0 -or $LASTEXITCODE -eq 259 -or $LASTEXITCODE -eq 3010) {
        $bound = Invoke-HeliosForceBindPci -HardwareId "PCI\VEN_4859&DEV_0201" -InfPath $dstInf -Label "helios_kmd.sys"
        if ([string]::IsNullOrWhiteSpace($CertThumbprint) -and -not $liveTestSign) {
            $script:HeliosRebootRequiredForTestSigning = $true
            Write-Warning "[helios] helios_kmd.sys is staged and test-signing is enabled in BCD. Reboot Windows once to activate WDDM 2.x KMD."
            return $true
        }
        return $bound
    }
    Write-Warning "[helios] pnputil returned exit code $LASTEXITCODE for helios_kmd.inf"
    return $false
}

# 1. Install SHM, Display, & Vsock kernel drivers:
#    - Unified WDDM 2.x mode (PCI\VEN_4859&DEV_0201 auto-detected or -WddmMode): install helios_kmd.inf
#      with SHA-256 Authenticode-signed helios_kmd.sys + all 6 UMD DLLs + helios_kmd.cat + viosock.
#    - Legacy mode (PCI\VEN_1AF4&DEV_1050 + 1AF4:1110): prefer Infinibay's custom helios_shm.sys +
#      helios_vga.sys with automatic fallback to WHQL-signed Red Hat ivshmem.sys / viogpudo.sys.
$UseUnifiedWddm = $WddmMode -or (Test-HeliosWddmPciPresent)
if (-not $SkipDrivers) {
    $VirtioDrivers = @(@{ Name = "viosock"; Inf = "viosock.inf"; HwId = "" })
    if ($UseUnifiedWddm) {
        Write-Host "[helios] Detected unified WDDM 2.x GPU mode (PCI\VEN_4859&DEV_0201)."
        $HeliosKmdBound = Install-HeliosWddmDriver
        if (-not $HeliosKmdBound) {
            Write-Warning "[helios] Unified WDDM 2.x helios_kmd.sys installation did not bind immediately; check install log and testsigning state."
        }
    } else {
        $HeliosShmBound = $false
        if (-not $UseRedHatIvshmem) {
            $HeliosShmBound = Install-HeliosCustomKernelDriver `
                -DriverName "helios_shm" `
                -HardwareId "PCI\VEN_1AF4&DEV_1110" `
                -Description "Write-Back multi-process SHM driver" `
                -FallbackDescription "WHQL-signed Red Hat ivshmem.sys"
        }

        $HeliosVgaBound = $false
        if (-not $UseRedHatViogpu) {
            $HeliosVgaBound = Install-HeliosCustomKernelDriver `
                -DriverName "helios_vga" `
                -HardwareId "PCI\VEN_1AF4&DEV_1050" `
                -Description "60 Hz WDDM 1.2 Virtual Display driver" `
                -FallbackDescription "WHQL-signed Red Hat viogpudo.sys"
        }

        if (-not $HeliosShmBound) {
            $VirtioDrivers = @(@{ Name = "ivshmem"; Inf = "ivshmem.inf"; HwId = "PCI\VEN_1AF4&DEV_1110" }) + $VirtioDrivers
        }
        if (-not $HeliosVgaBound) {
            $VirtioDrivers = @(@{ Name = "viogpudo"; Inf = "viogpudo.inf"; HwId = "PCI\VEN_1AF4&DEV_1050" }) + $VirtioDrivers
        }
    }

    foreach ($spec in $VirtioDrivers) {
        $drvName = $spec.Name
        $infLeaf = $spec.Inf
        $hwId = $spec.HwId
        $srcInf = Find-VirtioDriverInf -DriverName $drvName -InfLeaf $infLeaf
        if ($srcInf) {
            $srcDirDrv = Split-Path $srcInf -Parent
            $dstDir = Join-Path $InstallDir "drivers\$drvName"
            $items = @(Get-ChildItem -Path $srcDirDrv -Force -ErrorAction SilentlyContinue)
            if ($items.Count -gt 0) {
                Copy-Item -Path (Join-Path $srcDirDrv "*") -Destination $dstDir -Recurse -Force
            }
            Write-Host "[helios] Installing WHQL-signed driver: $drvName ($srcInf)"
            $dstInf = Join-Path $dstDir $infLeaf
            $dstCat = [System.IO.Path]::ChangeExtension($dstInf, ".cat")
            if (Test-Path $dstCat) {
                try {
                    $sig = Get-AuthenticodeSignature -FilePath $dstCat -ErrorAction SilentlyContinue
                    if ($sig -and $sig.SignerCertificate) {
                        $store = New-Object System.Security.Cryptography.X509Certificates.X509Store("TrustedPublisher", "LocalMachine")
                        $store.Open("ReadWrite")
                        $store.Add($sig.SignerCertificate)
                        $store.Close()
                    }
                } catch {
                    Write-Warning "[helios] Could not import catalog publisher cert for ${drvName}: $($_.Exception.Message)"
                }
            }
            & pnputil.exe /add-driver $dstInf /install | Out-Host
            if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 259 -and $LASTEXITCODE -ne 3010) {
                Write-Warning "[helios] pnputil returned exit code $LASTEXITCODE for $drvName"
            }
            if (-not [string]::IsNullOrWhiteSpace($hwId)) {
                [void](Invoke-HeliosForceBindPci -HardwareId $hwId -InfPath $dstInf -Label "${drvName}.sys")
            }
        } else {
            Write-Warning "[helios] Optional driver not found in bundle or virtio-win ISO: $drvName\$infLeaf (ensure virtio-win drivers installed)"
        }
    }
}

# 2. Deploy Vulkan ICD DLLs (x64 + optional x86 WOW64) & manifests
$Dll64Src = Join-Path $SourceDir "helios_vk_icd.dll"
if (-not (Test-Path $Dll64Src)) {
    $Dll64Src = Join-Path $SourceDir "bin\helios_vk_icd.dll"
}
if (Test-Path $Dll64Src) {
    Copy-Item -Path $Dll64Src -Destination (Join-Path $BinDir "helios_vk_icd.dll") -Force
    $Manifest64 = @{
        file_format_version = "1.0.1"
        ICD = @{
            library_path = ".\helios_vk_icd.dll"
            api_version = "1.3.296"
            is_portability_driver = $false
        }
    } | ConvertTo-Json -Depth 3
    Set-Content -Path $IcdJson64 -Value $Manifest64 -Encoding Ascii

    New-Item -Path $Reg64 -Force | Out-Null
    New-ItemProperty -Path $Reg64 -Name $IcdJson64 -Value 0 -PropertyType DWord -Force | Out-Null
} else {
    Write-Warning "[helios] helios_vk_icd.dll not found under $SourceDir; skipping 64-bit Vulkan ICD registration."
}

# Deploy optional Helios CUDA Driver API shim (x64 + optional x86 WOW64, NEVER touch System32!)
$CudaDll64Src = Join-Path $SourceDir "helios_cuda_icd.dll"
if (-not (Test-Path $CudaDll64Src)) {
    $CudaDll64Src = Join-Path $SourceDir "bin\helios_cuda_icd.dll"
}
if (Test-Path $CudaDll64Src) {
    Copy-Item -Path $CudaDll64Src -Destination (Join-Path $BinDir "helios_cuda_icd.dll") -Force
    Copy-Item -Path $CudaDll64Src -Destination (Join-Path $InstallDir "cuda\x64\nvcuda.dll") -Force
}

$CudaDll32Src = Join-Path $SourceDir "helios_cuda_icd_x86.dll"
if (-not (Test-Path $CudaDll32Src)) {
    $CudaDll32Src = Join-Path $SourceDir "bin\helios_cuda_icd_x86.dll"
}
if (Test-Path $CudaDll32Src) {
    Copy-Item -Path $CudaDll32Src -Destination (Join-Path $BinDir "helios_cuda_icd_x86.dll") -Force
    Copy-Item -Path $CudaDll32Src -Destination (Join-Path $InstallDir "cuda\x32\nvcuda.dll") -Force
}

$Dll32Src = Join-Path $SourceDir "helios_vk_icd_x86.dll"
if (-not (Test-Path $Dll32Src)) {
    $Dll32Src = Join-Path $SourceDir "bin\helios_vk_icd_x86.dll"
}
if (Test-Path $Dll32Src) {
    Copy-Item -Path $Dll32Src -Destination (Join-Path $BinDir "helios_vk_icd_x86.dll") -Force
    $Manifest32 = @{
        file_format_version = "1.0.1"
        ICD = @{
            library_path = ".\helios_vk_icd_x86.dll"
            api_version = "1.3.296"
            is_portability_driver = $false
        }
    } | ConvertTo-Json -Depth 3
    Set-Content -Path $IcdJson32 -Value $Manifest32 -Encoding Ascii
    New-Item -Path $Reg32 -Force | Out-Null
    New-ItemProperty -Path $Reg32 -Name $IcdJson32 -Value 0 -PropertyType DWord -Force | Out-Null
}

# 3. Copy optional helper binaries & DXVK / VKD3D-Proton / Zink bundles (NEVER touch System32!)
foreach ($layer in @("dxvk", "vkd3d", "zink")) {
    $srcLayer = Join-Path $SourceDir $layer
    if (Test-Path $srcLayer) {
        $items = @(Get-ChildItem -Path $srcLayer -Force -ErrorAction SilentlyContinue)
        if ($items.Count -gt 0) {
            Copy-Item -Path (Join-Path $srcLayer "*") -Destination (Join-Path $InstallDir $layer) -Recurse -Force
        }
    }
}

$BenchBin = Join-Path $SourceDir "bin\helios-bench.exe"
if (-not (Test-Path $BenchBin)) {
    $BenchBin = Join-Path $SourceDir "helios-bench.exe"
}
if (Test-Path $BenchBin) {
    Copy-Item -Path $BenchBin -Destination (Join-Path $BinDir "helios-bench.exe") -Force
}

$DxvkConfPath = Join-Path $InstallDir "dxvk\dxvk.conf"
if (-not ($KeepDxvkConf -and (Test-Path $DxvkConfPath))) {
@"
# Tuned Helios defaults for DXVK (D3D8/9/10/11 + shared DXGI for VKD3D-Proton)
# Multi-vendor neutral: disables DXVK's Wine NVIDIA->AMD vendor spoofing so the
# real host GPU vendor/device reported by helios_vk_icd.dll is preserved.
dxgi.hideNvidiaGpu = False
dxgi.maxFrameLatency = 2
dxgi.enableDummyCompositionSwapchain = True
dxvk.enableGraphicsPipelineLibrary = Auto
dxvk.stateCache = True
dxvk.numCompilerThreads = 0
d3d9.deferSurfaceCreation = True

# Keep Chromium/CEF launcher UIs responsive without flooding host GPU/AF_VSOCK readback
[3DMark.exe]
dxgi.maxFrameRate = 60
"@ | Set-Content -Path $DxvkConfPath -Encoding Ascii
}

# 4. Install Vulkan Runtime if bundled and 64-bit or 32-bit WOW64 vulkan-1.dll is absent
$VulkanRt = Join-Path $SourceDir "VulkanRT-Installer.exe"
$HasVulkan64 = Test-Path "$env:SystemRoot\System32\vulkan-1.dll"
$HasVulkan32 = Test-Path "$env:SystemRoot\SysWOW64\vulkan-1.dll"
if ((-not $HasVulkan64 -or -not $HasVulkan32) -and (Test-Path $VulkanRt)) {
    Write-Host "[helios] Installing bundled Khronos Vulkan Runtime silently..."
    Start-Process -FilePath $VulkanRt -ArgumentList "/S" -Wait
}

# 5. Machine-wide environment variables & shared shader cache
# NOTE: Never set global VK_ICD_FILENAMES / VK_DRIVER_FILES on Windows (breaks 32-bit WOW64).
# Dual Khronos Registry keys above handle both x64 and x86 Vulkan loader discovery cleanly.
$ProgramDataBase = if (-not [string]::IsNullOrWhiteSpace($env:ProgramData)) { $env:ProgramData } else { "C:\ProgramData" }
$Vkd3dCacheDir = Join-Path $ProgramDataBase "Infinibay\Helios\vkd3d-cache"
$DxvkCacheDir = Join-Path $ProgramDataBase "Infinibay\Helios\dxvk-cache"
foreach ($cacheDir in @($Vkd3dCacheDir, $DxvkCacheDir)) {
    New-Item -Path $cacheDir -ItemType Directory -Force | Out-Null
    # Grant BUILTIN\Users (*S-1-5-32-545) and Authenticated Users (*S-1-5-11) Modify access using
    # locale-independent SIDs so non-English Windows (e.g. Spanish "Usuarios") works identically.
    & icacls.exe $cacheDir /grant "*S-1-5-32-545:(OI)(CI)M" "*S-1-5-11:(OI)(CI)M" /Q | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "[helios] icacls returned exit code $LASTEXITCODE for $cacheDir"
    }
}

[Environment]::SetEnvironmentVariable("HELIOS_TRANSPORT", $Transport, "Machine")
[Environment]::SetEnvironmentVariable("HELIOS_PRESENT_MODE", $PresentMode, "Machine")
[Environment]::SetEnvironmentVariable("DXVK_CONFIG_FILE", $DxvkConfPath, "Machine")
[Environment]::SetEnvironmentVariable("DXVK_LOG_LEVEL", $DxvkLogLevel, "Machine")
[Environment]::SetEnvironmentVariable("DXVK_STATE_CACHE_PATH", $DxvkCacheDir, "Machine")
[Environment]::SetEnvironmentVariable("VKD3D_DEBUG", $Vkd3dDebug, "Machine")
[Environment]::SetEnvironmentVariable("VKD3D_SHADER_CACHE_PATH", $Vkd3dCacheDir, "Machine")

# Do NOT artificially cap VKD3D_FEATURE_LEVEL at 12_1 unless explicitly requested;
# leaving it unset lets vkd3d-proton auto-negotiate up to DirectX 12 Ultimate (12_2).
if (-not [string]::IsNullOrWhiteSpace($Vkd3dFeatureLevel)) {
    [Environment]::SetEnvironmentVariable("VKD3D_FEATURE_LEVEL", $Vkd3dFeatureLevel, "Machine")
} else {
    Remove-MachineEnvVar -Name "VKD3D_FEATURE_LEVEL"
}

Update-MachinePath -Entry $BinDir

# 6. Install helios-ctl.exe (per-app DXVK/VKD3D/Zink binder & launcher) BEFORE starting
#    HeliosGuestAgent so the background Steam library auto-bind watcher finds it immediately.
$CtlBin = Join-Path $SourceDir "bin\helios-ctl.exe"
if (-not (Test-Path $CtlBin)) {
    $CtlBin = Join-Path $SourceDir "helios-ctl.exe"
}
$CtlDst = Join-Path $BinDir "helios-ctl.exe"
if (Test-Path $CtlBin) {
    Copy-Item -Path $CtlBin -Destination $CtlDst -Force
    New-Item -Path "$ShellKey\command" -Force | Out-Null
    Set-ItemProperty -Path $ShellKey -Name "(Default)" -Value "Run with Helios GPU"
    Set-ItemProperty -Path "$ShellKey\command" -Name "(Default)" -Value "`"$CtlDst`" launch `"%1`""
} else {
    $LauncherBin = Join-Path $SourceDir "bin\helios-launch.exe"
    if (Test-Path $LauncherBin) {
        $LauncherDst = Join-Path $BinDir "helios-launch.exe"
        Copy-Item -Path $LauncherBin -Destination $LauncherDst -Force
        New-Item -Path "$ShellKey\command" -Force | Out-Null
        Set-ItemProperty -Path $ShellKey -Name "(Default)" -Value "Run with Helios GPU"
        Set-ItemProperty -Path "$ShellKey\command" -Name "(Default)" -Value "`"$LauncherDst`" `"%1`""
    }
}

# 7. Register HeliosGuestAgent service (SHM lease broker + Steam auto-bind watcher)
$AgentBin = Join-Path $SourceDir "bin\helios-guest-agent.exe"
if (-not (Test-Path $AgentBin)) {
    $AgentBin = Join-Path $SourceDir "helios-guest-agent.exe"
}
if (Test-Path $AgentBin) {
    $AgentDst = Join-Path $BinDir "helios-guest-agent.exe"
    $svc = Get-Service -Name "HeliosGuestAgent" -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -ne "Stopped") {
        Stop-Service -Name "HeliosGuestAgent" -Force -ErrorAction SilentlyContinue
        try {
            $svc.WaitForStatus("Stopped", [TimeSpan]::FromSeconds(10))
        } catch {
            Write-Warning "[helios] HeliosGuestAgent did not stop within 10s; forcing process exit..."
        }
    }
    Get-Process -Name "helios-guest-agent" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
    Copy-Item -Path $AgentBin -Destination $AgentDst -Force
    if (-not $svc) {
        & sc.exe create HeliosGuestAgent binPath= "`"$AgentDst`"" start= auto | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "[helios] sc.exe create HeliosGuestAgent failed with exit code $LASTEXITCODE"
        }
        & sc.exe failure HeliosGuestAgent reset= 60 actions= restart/2000/restart/2000/restart/5000 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "[helios] sc.exe failure config exited with code $LASTEXITCODE"
        }
    }
    try {
        Start-Service -Name "HeliosGuestAgent" -ErrorAction Stop
    } catch {
        Write-Warning "[helios] Failed to start HeliosGuestAgent service: $($_.Exception.Message)"
    }
}

# 8. Refresh existing bindings, auto-bind Steam libraries (default ON), and bind requested -BindDir trees
if (Test-Path $CtlDst) {
    & $CtlDst --helios-dir $InstallDir rebind | Out-Host
    if (-not $SkipBindSteam) {
        & $CtlDst --helios-dir $InstallDir bind-steam --only-new | Out-Host
    }
    $FmsiDir = "C:\Program Files (x86)\Futuremark\SystemInfo"
    if (Test-Path $FmsiDir) {
        & $CtlDst --helios-dir $InstallDir bind $FmsiDir --only-new | Out-Host
    }
    foreach ($dir in $BindDir) {
        if (-not [string]::IsNullOrWhiteSpace($dir) -and (Test-Path $dir)) {
            Write-Host "[helios] Binding application directory: $dir"
            & $CtlDst --helios-dir $InstallDir bind $dir --recursive | Out-Host
        } elseif (-not [string]::IsNullOrWhiteSpace($dir)) {
            Write-Warning "[helios] -BindDir target not found: $dir"
        }
    }
}

Write-Host "[helios] Windows guest installation complete."
Write-Host "  64-bit ICD manifest : $IcdJson64"
Write-Host "  DXVK config         : $DxvkConfPath (DXVK_LOG_LEVEL=$DxvkLogLevel)"
Write-Host "  VKD3D shader cache  : $Vkd3dCacheDir (VKD3D_DEBUG=$Vkd3dDebug)"
Write-Host "  VKD3D feature level : $(if ([string]::IsNullOrWhiteSpace($Vkd3dFeatureLevel)) { 'auto (up to 12_2)' } else { $Vkd3dFeatureLevel })"
Write-Host "  Transport / Present : $Transport / $PresentMode"
if ($script:HeliosRebootRequiredForTestSigning) {
    Write-Warning "[helios] REBOOT REQUIRED: Windows test-signing was enabled in BCD; reboot once so helios_shm.sys starts."
}
