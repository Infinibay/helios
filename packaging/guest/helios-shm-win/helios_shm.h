/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_shm.h — Shared kernel/user ABI for Infinibay Helios Windows x64 SHM driver (helios_shm.sys).
 *
 * Replaces Red Hat virtio-win ivshmem.sys (which maps BAR2 as uncacheable MmNonCached
 * ~230 MB/s and enforces a single-process exclusive mmap) with a clean, from-scratch WDM
 * driver providing Write-Back (MmCached, ~15–25 GB/s on KVM ivshmem-plain) BAR2 mapping
 * and unlimited concurrent multi-process mappings with crash-safe IRP_MJ_CLEANUP teardown.
 */

#ifndef HELIOS_SHM_WIN_H
#define HELIOS_SHM_WIN_H

#ifdef _KERNEL_MODE
#include <wdm.h>
#else
#include <stdint.h>
typedef uint32_t UINT32;
typedef uint64_t UINT64;
#endif

/* Symbolic link path opened by userspace: \\.\HeliosShm */
#define HELIOS_SHM_NT_DEVICE_NAME   L"\\Device\\HeliosShm"
#define HELIOS_SHM_DOS_DEVICE_NAME  L"\\DosDevices\\HeliosShm"
#define HELIOS_SHM_USER_PATH        L"\\\\.\\HeliosShm"

/* PnP Device Interface GUID: {7E1105A0-4B1C-4D2E-9F8A-1C2D3E4F5A6B} */
#define HELIOS_SHM_INTERFACE_GUID_INIT \
    { 0x7E1105A0UL, 0x4B1CU, 0x4D2EU, { 0x9FU, 0x8AU, 0x1CU, 0x2DU, 0x3EU, 0x4FU, 0x5AU, 0x6BU } }

/* Custom device type and buffered IOCTL codes (matched byte-for-byte with helios-shm Rust crate) */
#define FILE_DEVICE_HELIOS_SHM      0x8000UL

#ifndef CTL_CODE
#define CTL_CODE(DeviceType, Function, Method, Access) \
    (((DeviceType) << 16) | ((Access) << 14) | ((Function) << 2) | (Method))
#endif
#ifndef METHOD_BUFFERED
#define METHOD_BUFFERED             0UL
#endif
#ifndef FILE_ANY_ACCESS
#define FILE_ANY_ACCESS             0UL
#endif

/* 0x80002000: Query BAR2 metadata (returns 24-byte HELIOS_SHM_INFO) */
#define IOCTL_HELIOS_SHM_GET_INFO   CTL_CODE(FILE_DEVICE_HELIOS_SHM, 0x800UL, METHOD_BUFFERED, FILE_ANY_ACCESS)
/* 0x80002004: Map BAR2 into calling process user space (returns 24-byte HELIOS_SHM_MAP_RESP) */
#define IOCTL_HELIOS_SHM_MAP        CTL_CODE(FILE_DEVICE_HELIOS_SHM, 0x801UL, METHOD_BUFFERED, FILE_ANY_ACCESS)
/* 0x80002008: Unmap calling handle's user-space BAR2 mapping (idempotent with IRP_MJ_CLEANUP) */
#define IOCTL_HELIOS_SHM_UNMAP      CTL_CODE(FILE_DEVICE_HELIOS_SHM, 0x802UL, METHOD_BUFFERED, FILE_ANY_ACCESS)

#define HELIOS_SHM_ABI_MAGIC        0x53484C48UL /* "HLHS" little-endian */
#define HELIOS_SHM_ABI_VERSION      1UL

#define HELIOS_SHM_CACHE_WB         1UL /* MmCached (Write-Back, default on KVM ivshmem-plain) */
#define HELIOS_SHM_CACHE_WC         2UL /* MmWriteCombined (optional registry override) */

/* Returned by IOCTL_HELIOS_SHM_GET_INFO (exact 24 bytes, zero implicit padding) */
typedef struct _HELIOS_SHM_INFO {
    UINT32 magic;
    UINT32 version;
    UINT32 cache_mode;
    UINT32 reserved;
    UINT64 bar2_size;
} HELIOS_SHM_INFO;

/* Returned by IOCTL_HELIOS_SHM_MAP (exact 24 bytes, zero implicit padding) */
typedef struct _HELIOS_SHM_MAP_RESP {
    UINT64 ptr;
    UINT64 size;
    UINT32 cache_mode;
    UINT32 reserved;
} HELIOS_SHM_MAP_RESP;

typedef char helios_shm_info_size_check[(sizeof(HELIOS_SHM_INFO) == 24) ? 1 : -1];
typedef char helios_shm_map_resp_size_check[(sizeof(HELIOS_SHM_MAP_RESP) == 24) ? 1 : -1];

#endif /* HELIOS_SHM_WIN_H */
