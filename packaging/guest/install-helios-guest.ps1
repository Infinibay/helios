#Requires -RunAsAdministrator
<#
.SYNOPSIS
  Unattended Windows 10/11 guest installer for the Helios Vulkan 1.3 ICD,
  Microsoft WHQL-signed virtio-win ivshmem/viosock transport drivers,
  and DXVK / VKD3D-Proton / Mesa Zink translation layers.

.DESCRIPTION
  Deploys Helios cleanly under C:\Program Files\Infinibay\Helios without ever
  modifying C:\Windows\System32 (preserving DWM, Explorer, and Secure Boot).
#>
[CmdletBinding()]
param(
    [string]$InstallDir = "C:\Program Files\Infinibay\Helios",
    [string]$SourceDir = "",
    [ValidateSet("auto", "shm", "vsock", "tcp")]
    [string]$Transport = "auto",
    [ValidateSet("hybrid", "direct", "readback", "tcp")]
    [string]$PresentMode = "hybrid",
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
$IcdJson64 = Join-Path $InstallDir "bin\helios_vk_icd.json"
$IcdJson32 = Join-Path $InstallDir "bin\helios_vk_icd_x86.json"
$ShellKey = "Registry::HKEY_CLASSES_ROOT\exefile\shell\RunWithHeliosGPU"

function Remove-Helios {
    Write-Host "[helios] Uninstalling Helios Windows guest components..."
    if (Test-Path $Reg64) {
        Remove-ItemProperty -Path $Reg64 -Name $IcdJson64 -ErrorAction SilentlyContinue
    }
    if (Test-Path $Reg32) {
        Remove-ItemProperty -Path $Reg32 -Name $IcdJson32 -ErrorAction SilentlyContinue
    }
    if (Test-Path $ShellKey) {
        Remove-Item -Path $ShellKey -Recurse -Force -ErrorAction SilentlyContinue
    }
    foreach ($var in @("HELIOS_TRANSPORT", "HELIOS_PRESENT_MODE", "DXVK_CONFIG_FILE", "VKD3D_FEATURE_LEVEL")) {
        [Environment]::SetEnvironmentVariable($var, $null, "Machine")
    }
    if (Get-Service -Name "HeliosGuestAgent" -ErrorAction SilentlyContinue) {
        Stop-Service -Name "HeliosGuestAgent" -Force -ErrorAction SilentlyContinue
        & sc.exe delete HeliosGuestAgent | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "[helios] sc.exe delete HeliosGuestAgent exited with code $LASTEXITCODE"
        }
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
    "drivers\ivshmem", "drivers\viosock"
)
foreach ($sub in $Dirs) {
    New-Item -Path (Join-Path $InstallDir $sub) -ItemType Directory -Force | Out-Null
}

# 1. Install WHQL-signed virtio-win ivshmem.sys & viosock.sys (works with Secure Boot ON)
if (-not $SkipDrivers) {
    foreach ($drv in @("ivshmem\ivshmem.inf", "viosock\viosock.inf")) {
        $srcInf = Join-Path $SourceDir "drivers\$drv"
        if (Test-Path $srcInf) {
            $srcDirDrv = Split-Path $srcInf -Parent
            $dstDir = Split-Path (Join-Path $InstallDir "drivers\$drv") -Parent
            $items = @(Get-ChildItem -Path $srcDirDrv -Force -ErrorAction SilentlyContinue)
            if ($items.Count -gt 0) {
                Copy-Item -Path (Join-Path $srcDirDrv "*") -Destination $dstDir -Recurse -Force
            }
            Write-Host "[helios] Installing WHQL-signed driver: $drv"
            $dstInf = Join-Path $dstDir (Split-Path $srcInf -Leaf)
            # Trust Authenticode catalog publisher cert in LocalMachine\TrustedPublisher for unattended install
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
                    Write-Warning "[helios] Could not import catalog publisher cert for ${drv}: $($_.Exception.Message)"
                }
            }
            & pnputil.exe /add-driver $dstInf /install | Out-Host
            # pnputil returns 0 (success), 259 (no matching device yet), or 3010 (reboot required)
            if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 259 -and $LASTEXITCODE -ne 3010) {
                Write-Warning "[helios] pnputil returned exit code $LASTEXITCODE for $drv"
            }
            # Windows binds QEMU ivshmem (PCI\VEN_1AF4&DEV_1110) to the inbox dummy "PCI standard RAM controller",
            # so pnputil /install alone will not replace it; force-bind via UpdateDriverForPlugAndPlayDevicesW.
            if ($drv -like "ivshmem\*") {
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
                    $ok = [HeliosDriverBind]::UpdateDriverForPlugAndPlayDevicesW([IntPtr]::Zero, "PCI\VEN_1AF4&DEV_1110", $dstInf, 1, [ref]$reboot)
                    if ($ok) {
                        Write-Host "[helios] Bound ivshmem.sys to PCI\VEN_1AF4&DEV_1110 (rebootRequired=$reboot)"
                    } else {
                        $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
                        Write-Warning "[helios] UpdateDriverForPlugAndPlayDevicesW for ivshmem returned error $err"
                    }
                } catch {
                    Write-Warning "[helios] ivshmem force-bind helper failed: $($_.Exception.Message)"
                }
            }
        } else {
            Write-Warning "[helios] Optional driver not found in bundle: $srcInf (ensure virtio-win ivshmem/viosock installed)"
        }
    }
}

# 2. Deploy Vulkan ICD DLLs (x64 + optional x86 WOW64) & manifests
$Dll64Src = Join-Path $SourceDir "helios_vk_icd.dll"
if (-not (Test-Path $Dll64Src)) {
    $Dll64Src = Join-Path $SourceDir "bin\helios_vk_icd.dll"
}
if (Test-Path $Dll64Src) {
    Copy-Item -Path $Dll64Src -Destination (Join-Path $InstallDir "bin\helios_vk_icd.dll") -Force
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
    Copy-Item -Path $CudaDll64Src -Destination (Join-Path $InstallDir "bin\helios_cuda_icd.dll") -Force
    Copy-Item -Path $CudaDll64Src -Destination (Join-Path $InstallDir "cuda\x64\nvcuda.dll") -Force
}

$CudaDll32Src = Join-Path $SourceDir "helios_cuda_icd_x86.dll"
if (-not (Test-Path $CudaDll32Src)) {
    $CudaDll32Src = Join-Path $SourceDir "bin\helios_cuda_icd_x86.dll"
}
if (Test-Path $CudaDll32Src) {
    Copy-Item -Path $CudaDll32Src -Destination (Join-Path $InstallDir "bin\helios_cuda_icd_x86.dll") -Force
    Copy-Item -Path $CudaDll32Src -Destination (Join-Path $InstallDir "cuda\x32\nvcuda.dll") -Force
}

$Dll32Src = Join-Path $SourceDir "helios_vk_icd_x86.dll"
if (-not (Test-Path $Dll32Src)) {
    $Dll32Src = Join-Path $SourceDir "bin\helios_vk_icd_x86.dll"
}
if (Test-Path $Dll32Src) {
    Copy-Item -Path $Dll32Src -Destination (Join-Path $InstallDir "bin\helios_vk_icd_x86.dll") -Force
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
if (Test-Path $BenchBin) {
    Copy-Item -Path $BenchBin -Destination (Join-Path $InstallDir "bin\helios-bench.exe") -Force
}

$DxvkConfPath = Join-Path $InstallDir "dxvk\dxvk.conf"
if (-not (Test-Path $DxvkConfPath)) {
@"
# Tuned Helios defaults for DXVK (D3D8/9/10/11 -> Vulkan 1.3)
dxgi.maxFrameLatency = 2
dxgi.enableDummyCompositionSwapchain = True
dxvk.enableGraphicsPipelineLibrary = False
dxvk.numCompilerThreads = 0
d3d9.deferSurfaceCreation = True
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

# 5. Machine-wide environment variables
[Environment]::SetEnvironmentVariable("HELIOS_TRANSPORT", $Transport, "Machine")
[Environment]::SetEnvironmentVariable("HELIOS_PRESENT_MODE", $PresentMode, "Machine")
[Environment]::SetEnvironmentVariable("DXVK_CONFIG_FILE", $DxvkConfPath, "Machine")
[Environment]::SetEnvironmentVariable("VKD3D_FEATURE_LEVEL", "12_1", "Machine")

# 6. Register HeliosGuestAgent service and Explorer context menu if binaries are present
$AgentBin = Join-Path $SourceDir "bin\helios-guest-agent.exe"
if (Test-Path $AgentBin) {
    $AgentDst = Join-Path $InstallDir "bin\helios-guest-agent.exe"
    Copy-Item -Path $AgentBin -Destination $AgentDst -Force
    if (-not (Get-Service -Name "HeliosGuestAgent" -ErrorAction SilentlyContinue)) {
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

$LauncherBin = Join-Path $SourceDir "bin\helios-launch.exe"
if (Test-Path $LauncherBin) {
    $LauncherDst = Join-Path $InstallDir "bin\helios-launch.exe"
    Copy-Item -Path $LauncherBin -Destination $LauncherDst -Force
    New-Item -Path "$ShellKey\command" -Force | Out-Null
    Set-ItemProperty -Path $ShellKey -Name "(Default)" -Value "Run with Helios GPU"
    Set-ItemProperty -Path "$ShellKey\command" -Name "(Default)" -Value "`"$LauncherDst`" `"%1`""
}

Write-Host "[helios] Windows guest installation complete."
Write-Host "  64-bit ICD manifest : $IcdJson64"
Write-Host "  DXVK config         : $DxvkConfPath"
Write-Host "  Transport / Present : $Transport / $PresentMode"
