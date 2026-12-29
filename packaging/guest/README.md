# Helios Guest Packaging (Linux & Windows)

Unattended guest installers, Khronos Vulkan ICD manifests, and Windows bundle tooling for **Helios** (`libhelios_vk_icd.so` / `helios_vk_icd.dll`).

## Files

- `helios_icd.json` — Linux Khronos Vulkan 1.3 ICD manifest (`x86_64`).
- `helios_icd_windows.json` / `helios_icd_windows_x86.json` — Windows Khronos Vulkan 1.3 ICD manifests (`x64` and WOW64 `x86`).
- `install-helios-guest.sh` — Unattended Linux installer (supports `DESTDIR`, `--uninstall`, non-root `ivshmem-plain` udev rule, and Mesa Zink OpenGL 4.6 environment).
- `install-helios-guest.ps1` — Unattended Windows 10/11 PowerShell installer (WHQL-signed `virtio-win` `ivshmem.sys`/`viosock.sys` via `pnputil`, x64 + WOW64 registry registration, `helios-ctl.exe` per-app binder/launcher, and DXVK/VKD3D-Proton/Zink layout without modifying `System32`).
- `build-linux-bundle.sh` — Builds and stages the Demantoid-first Linux guest bundle (`helios-guest-agent`, `helios-ctl` via `dm build --verified -O3`, `libhelios_vk_icd.so`, optional `libhelios_cuda_icd.so`, `install-helios-guest.sh`, `helios_icd.json`, `helios-shm-kmod/`).
- `build-windows-bundle.sh` — Cross-compiles and stages the Windows guest bundle (`helios_vk_icd*.dll`, `helios-guest-agent.exe`, `helios-ctl.exe`, scripts, manifests, and optional DXVK/VKD3D/Zink/VulkanRT runtimes).

## Linux Quick Start

```bash
# Build Demantoid-first Linux guest bundle (helios-guest-agent, helios-ctl, libhelios_vk_icd.so)
./packaging/guest/build-linux-bundle.sh --out /tmp/helios-linux-bundle --with-cuda

# Live install (adds non-root ivshmem udev rule + Mesa Zink OpenGL 4.6 env)
sudo /tmp/helios-linux-bundle/install-helios-guest.sh --user "$USER"

# Staged packaging / smoke test (no root required)
DESTDIR=/tmp/helios-stage /tmp/helios-linux-bundle/install-helios-guest.sh --no-deps

# Uninstall
sudo ./packaging/guest/install-helios-guest.sh --uninstall
```

### Linux Verification
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/helios_icd.x86_64.json vulkaninfo --summary
glxinfo -B | grep -i zink
```

## Windows 10/11 Quick Start (Secure Boot ON)

Build the Windows guest bundle from Linux:

```bash
./helios/packaging/guest/build-windows-bundle.sh \
  --out /tmp/helios-win-bundle \
  --runtimes-dir /path/to/dxvk-vkd3d-runtimes \
  --zip /tmp/helios-win-bundle.zip
```

Inside the Windows 10/11 VM, extract the bundle (or stage `bin\helios_vk_icd.dll`, `bin\helios_vk_icd_x86.dll`, `bin\helios-guest-agent.exe`, `bin\helios-ctl.exe`, `dxvk\`, `vkd3d\`, `zink\`) and run from an elevated PowerShell prompt (or `Autounattend.xml` `FirstLogonCommands`):

```powershell
powershell -ExecutionPolicy Bypass -File .\install-helios-guest.ps1 -VirtioIsoDrive D:
```

### Binding DirectX / OpenGL Apps (`helios-ctl.exe`)

> **Note:** `install-helios-guest.ps1` never replaces `C:\Windows\System32\d3d11.dll`, `d3d12.dll`, or `dxgi.dll`. Windows DWM stays on the stock display adapter while DirectX 9–12 and OpenGL 4.6 applications accelerate cleanly via manifest-tracked NTFS hardlinks (`helios-ctl.exe`) or `--use-angle=vulkan` for Chromium/Electron/Edge.

```powershell
# Auto-discover ALL Steam libraries (Registry + libraryfolders.vdf) and bind every DirectX/Vulkan game
# (also runs automatically during install-helios-guest.ps1 and via HeliosGuestAgent background watcher!)
helios-ctl bind-steam
helios-ctl bind-steam --dry-run

# Recursively bind a specific multi-executable suite (e.g. 3DMark or a custom app directory):
# Automatically inspects PE headers (x64 vs x32), skips non-graphics helpers (e.g. jre\bin\javaw.exe)
# and D3D12\ Agility SDK folders, omits d3d9.dll on CEF/WPF UIs by default, and backs up any
# pre-existing non-Helios DLLs to *.helios-bak.
helios-ctl bind "C:\Program Files (x86)\Steam\steamapps\common\3DMark" --recursive

# Optional: bind Futuremark SystemInfo (32-bit) so 3DMark's SystemInfo GPU card reports Helios
helios-ctl bind "C:\Program Files (x86)\Futuremark\SystemInfo"

# Check installed runtimes and binding health
helios-ctl status

# Refresh all bound apps after upgrading DXVK / VKD3D-Proton
helios-ctl rebind

# Cleanly remove Helios DLLs and restore any .helios-bak backups
helios-ctl unbind "C:\Program Files (x86)\Steam\steamapps\common\3DMark"
```

### Windows SHM Lease Overflow Policy (`HeliosGuestAgent`)

Red Hat's WHQL-signed `ivshmem.sys` allows only one active BAR2 mapping guest-wide. To prevent lightweight launcher UIs, Chromium/CEF helpers, and hardware probes (e.g. `3DMark.exe`, `DXR_info.exe`, `adapter_info.exe`, `steamwebhelper.exe`, `msedgewebview2.exe`) from holding the sole `COHERENT_SHM` lease while a 3D game/benchmark launches, `HeliosGuestAgent` routes those executables cleanly to `AF_VSOCK` while granting foreground 3D workloads exclusive `ivshmem` BAR2 SHM.

You can customize the overflow list live (no service restart needed) by creating `C:\ProgramData\Infinibay\Helios\shm-broker-overflow.txt` (one lowercase `.exe` name per line, `#` comments, `-name.exe` to allow a default-overflow app to claim SHM, or `!clear-defaults` to replace defaults) or by setting `HELIOS_BROKER_OVERFLOW_PROCS` (comma/semicolon-separated).

## Runtime Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HELIOS_SHM_PATH` | `/dev/helios-shm0` (Linux) / `ivshmem` BAR2 (Windows) | Override path to Helios shared memory file/device |
| `HELIOS_TRANSPORT` | `auto` | `auto` (`shm -> vsock -> tcp`), `shm`, `vsock`, or `tcp` |
| `HELIOS_VSOCK` | `2:9455` | Host CID:port for `AF_VSOCK` fallback (`HELIOS_VSOCK_PORT=9455`) |
| `HELIOS_ADDR` | `127.0.0.1:9456` | Host TCP fallback address |
| `HELIOS_PRESENT_MODE` | `hybrid` | `hybrid`, `direct`, `readback`, or `tcp` |
| `HELIOS_MAX_FRAMES_IN_FLIGHT` | `2` | Frame pacing queue cap (`1..=3`) |
| `DXVK_STATE_CACHE_PATH` | `C:\ProgramData\Infinibay\Helios\dxvk-cache` (Windows) | Writable shared DXVK pipeline state cache directory |
| `VKD3D_SHADER_CACHE_PATH` | `C:\ProgramData\Infinibay\Helios\vkd3d-cache` (Windows) | Writable shared shader cache directory for VKD3D-Proton |
| `VKD3D_DEBUG` | `none` (Windows) | Suppresses stderr info spam so child GPU probes never block 4 KiB pipes |
| `DXVK_LOG_LEVEL` | `none` (Windows) | Suppresses DXVK console/file log noise unless explicitly enabled |
| `VKD3D_FEATURE_LEVEL` | *(unset = auto up to `12_2`)* | Optional override for VKD3D-Proton reported D3D12 Feature Level |
| `HELIOS_AUTO_BIND_STEAM` | `true` (Windows `HeliosGuestAgent`) | Set `0`/`false` to disable automatic background Steam library binding |
