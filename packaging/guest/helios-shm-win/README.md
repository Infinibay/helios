# `helios_shm.sys` — Infinibay Helios Windows x64 Write-Back SHM Driver

Custom, from-scratch Windows x64 WDM PCI kernel driver for QEMU `ivshmem-plain` (`PCI\VEN_1AF4&DEV_1110`), replacing Red Hat's `virtio-win` `ivshmem.sys`.

## Why We Built Our Own Driver

Red Hat's `ivshmem.sys` has two structural limitations on Windows guests:
1. **Uncacheable BAR2 (`MmNonCached` / UC)**: `ivshmem.sys` maps BAR2 with `MmMapIoSpaceEx(..., PAGE_READWRITE | PAGE_NOCACHE)`, capping guest reads at ~230 MB/s (~36 ms per 1080p frame!).
2. **Single-Process Exclusive Mapping**: `ivshmem.sys` rejects concurrent `IOCTL_IVSHMEM_REQUEST_MMAP` across processes (`STATUS_DEVICE_ALREADY_ATTACHED`), forcing secondary apps onto `AF_VSOCK`.

`helios_shm.sys` solves both cleanly:
- Maps BAR2 with **`MmCached` (Write-Back)** via `MmMapIoSpaceEx(..., PAGE_READWRITE)` (safe and hardware cache-coherent with KVM `ivshmem-plain` host RAM EPT) -> **~15–25 GB/s** RAM bandwidth (optional registry `CacheMode = 2` for `MmWriteCombined`).
- Tracks an independent per-`FILE_OBJECT` MDL + user-mode mapping (`FsContext`, `MdlMappingNoExecute`, `Exclusive = FALSE`) -> **unlimited concurrent 64-bit guest processes** sharing `COHERENT_SHM` via `HeliosGuestAgent`, with crash-safe `IRP_MJ_CLEANUP` unmapping even on `TerminateProcess`.

## IOCTL ABI (`helios_shm.h`)

- Device symlink: `\\.\HeliosShm` (`\Device\HeliosShm` / `\DosDevices\HeliosShm`)
- PnP interface GUID: `{7E1105A0-4B1C-4D2E-9F8A-1C2D3E4F5A6B}`
- `IOCTL_HELIOS_SHM_GET_INFO` (`0x80002000`): returns 24-byte `HELIOS_SHM_INFO { magic = 0x53484C48 ("HLHS"), version = 1, cache_mode, reserved, bar2_size }`
- `IOCTL_HELIOS_SHM_MAP` (`0x80002004`): maps BAR2 into caller process, returns 24-byte `HELIOS_SHM_MAP_RESP { ptr, size, cache_mode, reserved }`
- `IOCTL_HELIOS_SHM_UNMAP` (`0x80002008`): unmaps caller handle's view (idempotent with `IRP_MJ_CLEANUP`)

## Cross-Building on Linux

```bash
./helios/packaging/guest/helios-shm-win/build.sh --out /tmp/helios-shm-win
```

Produces `helios_shm.sys` (PE32+ Native subsystem, valid `DriverEntry`, patched PE CheckSum, imports strictly from `ntoskrnl.exe`) and `helios_shm.inf`.

## Signing & Installation Notes (Windows 10/11)

- **Development / Test VMs**: Enable test-signing (`bcdedit /set testsigning on` with Secure Boot off), sign `helios_shm.sys` + generated `helios_shm.cat` with a self-signed Authenticode cert imported into `LocalMachine\Root` and `LocalMachine\TrustedPublisher`, then install via `install-helios-guest.ps1`.
- **Production / Secure Boot ON**: Sign the `.sys` / `.cat` package via Microsoft Partner Center Attestation Signing (EV Code Signing cert). Until signed for Secure Boot, `install-helios-guest.ps1` detects Secure Boot / disabled test-signing and falls back cleanly to WHQL-signed Red Hat `ivshmem.sys` (or force via `-UseRedHatIvshmem`) with a clear diagnostic warning.
