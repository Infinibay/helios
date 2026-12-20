# Helios Guest Packaging (Linux & Windows)

Unattended guest installers and Khronos Vulkan ICD manifests for **Helios** (`libhelios_vk_icd.so` / `helios_vk_icd.dll`).

## Files

- `helios_icd.json` — Linux Khronos Vulkan 1.3 ICD manifest (`x86_64`).
- `helios_icd_windows.json` — Windows Khronos Vulkan 1.3 ICD manifest (`x64`).
- `install-helios-guest.sh` — Unattended Linux installer (supports `DESTDIR`, `--uninstall`, non-root `ivshmem-plain` udev rule, and Mesa Zink OpenGL 4.6 environment).
- `install-helios-guest.ps1` — Unattended Windows 10/11 PowerShell installer (WHQL-signed `virtio-win` `ivshmem.sys`/`viosock.sys` via `pnputil`, x64 + WOW64 registry registration, DXVK/VKD3D-Proton/Zink layout without modifying `System32`).

## Linux Quick Start

```bash
# Build release ICD on Linux
cargo build --release -p helios-vk-icd

# Live install (adds non-root ivshmem udev rule + Mesa Zink OpenGL 4.6 env)
sudo ./packaging/guest/install-helios-guest.sh \
  --lib ./target/release/libhelios_vk_icd.so \
  --user "$USER"

# Staged packaging / smoke test (no root required)
DESTDIR=/tmp/helios-stage ./packaging/guest/install-helios-guest.sh \
  --lib ./target/release/libhelios_vk_icd.so --no-deps

# Uninstall
sudo ./packaging/guest/install-helios-guest.sh --uninstall
```

### Linux Verification
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/helios_icd.x86_64.json vulkaninfo --summary
glxinfo -B | grep -i zink
```

## Windows 10/11 Quick Start (Secure Boot ON)

Place `helios_vk_icd.dll` (and optional `helios_vk_icd_x86.dll`), `drivers\ivshmem\*`, `drivers\viosock\*` (from Microsoft WHQL-signed `virtio-win.iso`), and `dxvk\`, `vkd3d\`, `zink\` into the installer directory, then run from an elevated PowerShell prompt (or `Autounattend.xml` `FirstLogonCommands`):

```powershell
powershell -ExecutionPolicy Bypass -File .\install-helios-guest.ps1
```

> **Note:** `install-helios-guest.ps1` never replaces `C:\Windows\System32\d3d11.dll` or `dxgi.dll`. Windows DWM stays on the stock display adapter while DirectX 9–12 and OpenGL 4.6 applications accelerate cleanly via per-app DLL binding (`helios-launch.exe`) or `--use-angle=vulkan` for Chromium/Electron/Edge.

## Runtime Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HELIOS_SHM_PATH` | `/dev/helios-shm0` (Linux) / `ivshmem` BAR2 (Windows) | Override path to Helios shared memory file/device |
| `HELIOS_TRANSPORT` | `auto` | `auto` (`shm -> vsock -> tcp`), `shm`, `vsock`, or `tcp` |
| `HELIOS_VSOCK` | `2:9455` | Host CID:port for `AF_VSOCK` fallback (`HELIOS_VSOCK_PORT=9455`) |
| `HELIOS_ADDR` | `127.0.0.1:9456` | Host TCP fallback address |
| `HELIOS_PRESENT_MODE` | `hybrid` | `hybrid`, `direct`, `readback`, or `tcp` |
| `HELIOS_MAX_FRAMES_IN_FLIGHT` | `2` | Frame pacing queue cap (`1..=3`) |
