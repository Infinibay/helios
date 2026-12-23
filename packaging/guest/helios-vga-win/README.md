# `helios_vga.sys` — Infinibay Helios Windows x64 WDDM 1.2 Display-Only Driver

Clean, from-scratch WDDM 1.2 Kernel-Mode Display-Only Driver (KMDOD) for QEMU `virtio-vga` / `virtio-gpu-pci` (`PCI\VEN_1AF4&DEV_1050`).

## Why `helios_vga.sys`?

Red Hat's `viogpudo.sys` hardcodes `D3DKMDT_FREQUENCY_NOTSPECIFIED` (`0xFFFFFFFE / 0xFFFFFFFE`) in `D3DKMDT_VIDEO_SIGNAL_INFO`, causing Windows `QueryDisplayConfig` / `Win32_VideoController` to report `1 Hz` and locking Unity 2022/6 games (such as *7 Days to Die*) to **1.000 FPS**.

`helios_vga.sys` replaces `viogpudo.sys` cleanly:
- Populates real, mathematically consistent **60 Hz (or EDID DTD)** `D3DKMDT_VIDEO_SIGNAL_INFO` (`VSyncFreq = 60000/1000`, valid `HSyncFreq`, `PixelRate`, `ActiveSize`, `TotalSize`, `PROGRESSIVE`) on every display mode.
- Queries QEMU's real EDID via `VIRTIO_GPU_CMD_GET_EDID` and exposes it to Windows Monitor Manager via `DxgkDdiQueryDeviceDescriptor`.
- Implements VirtIO 1.0 Modern PCI + VirtIO-GPU 2D dirty-rect presentation (`TRANSFER_TO_HOST_2D` + `RESOURCE_FLUSH`), keeping 100% compatibility with QEMU `virtio-vga` and `infinigpu-host` `dbus_bridge` desktop/UAC/boot capture.
- Links strictly against `ntoskrnl.exe` and `HAL.dll` (zero WDK or third-party runtime dependencies) and cross-compiles cleanly on Linux with `x86_64-w64-mingw32-gcc`.

## Building on Linux

```bash
./helios/packaging/guest/helios-vga-win/build.sh --out /tmp/helios-vga-out
```

Automatically invoked by `helios/packaging/guest/build-windows-bundle.sh` and installed (with automatic `New-FileCatalog` + SHA256 test-signing when `testsigning` is enabled, or `-UseRedHatViogpu` fallback) by `install-helios-guest.ps1`.
