/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * virtio_gpu.h — VirtIO-GPU 2D command protocol, framebuffer management, and EDID parser
 * for Infinibay Helios Windows x64 display driver (helios_vga.sys).
 */

#ifndef HELIOS_VIRTIO_GPU_H
#define HELIOS_VIRTIO_GPU_H

#include "virtio_pci.h"

/* VirtIO-GPU 2D command types (VirtIO 1.2 §5.7.6) */
#define VIRTIO_GPU_CMD_GET_DISPLAY_INFO        0x0100U
#define VIRTIO_GPU_CMD_RESOURCE_CREATE_2D      0x0101U
#define VIRTIO_GPU_CMD_RESOURCE_UNREF          0x0102U
#define VIRTIO_GPU_CMD_SET_SCANOUT             0x0103U
#define VIRTIO_GPU_CMD_RESOURCE_FLUSH          0x0104U
#define VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D     0x0105U
#define VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING 0x0106U
#define VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING 0x0107U
#define VIRTIO_GPU_CMD_GET_EDID                0x010AU

/* Response codes */
#define VIRTIO_GPU_RESP_OK_NODATA              0x1100U
#define VIRTIO_GPU_RESP_OK_DISPLAY_INFO        0x1101U
#define VIRTIO_GPU_RESP_OK_EDID                0x1104U

/* Pixel formats */
#define VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM       1U
#define VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM       2U

#define VIRTIO_GPU_MAX_SCANOUTS                16U
#define HELIOS_EDID_MAX_BYTES                  1024U
#define HELIOS_MAX_DISPLAY_WIDTH               3840U
#define HELIOS_MAX_DISPLAY_HEIGHT              2160U

#pragma pack(push, 1)
typedef struct _VIRTIO_GPU_CTRL_HDR {
    UINT32 type;
    UINT32 flags;
    UINT64 fence_id;
    UINT32 ctx_id;
    UINT32 padding;
} VIRTIO_GPU_CTRL_HDR;

typedef struct _VIRTIO_GPU_RECT {
    UINT32 x;
    UINT32 y;
    UINT32 width;
    UINT32 height;
} VIRTIO_GPU_RECT;

typedef struct _VIRTIO_GPU_DISPLAY_ONE {
    VIRTIO_GPU_RECT r;
    UINT32          enabled;
    UINT32          flags;
} VIRTIO_GPU_DISPLAY_ONE;

typedef struct _VIRTIO_GPU_RESP_DISPLAY_INFO {
    VIRTIO_GPU_CTRL_HDR    hdr;
    VIRTIO_GPU_DISPLAY_ONE pmodes[VIRTIO_GPU_MAX_SCANOUTS];
} VIRTIO_GPU_RESP_DISPLAY_INFO;

typedef struct _VIRTIO_GPU_GET_EDID {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              scanout;
    UINT32              padding;
} VIRTIO_GPU_GET_EDID;

typedef struct _VIRTIO_GPU_RESP_EDID {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              size;
    UINT32              padding;
    UINT8               edid[HELIOS_EDID_MAX_BYTES];
} VIRTIO_GPU_RESP_EDID;

typedef struct _VIRTIO_GPU_RESOURCE_CREATE_2D {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              resource_id;
    UINT32              format;
    UINT32              width;
    UINT32              height;
} VIRTIO_GPU_RESOURCE_CREATE_2D;

typedef struct _VIRTIO_GPU_RESOURCE_UNREF {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              resource_id;
    UINT32              padding;
} VIRTIO_GPU_RESOURCE_UNREF;

typedef struct _VIRTIO_GPU_RESOURCE_ATTACH_BACKING {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              resource_id;
    UINT32              nr_entries;
} VIRTIO_GPU_RESOURCE_ATTACH_BACKING;

typedef struct _VIRTIO_GPU_MEM_ENTRY {
    UINT64 addr;
    UINT32 length;
    UINT32 padding;
} VIRTIO_GPU_MEM_ENTRY;

typedef struct _VIRTIO_GPU_RESOURCE_DETACH_BACKING {
    VIRTIO_GPU_CTRL_HDR hdr;
    UINT32              resource_id;
    UINT32              padding;
} VIRTIO_GPU_RESOURCE_DETACH_BACKING;

typedef struct _VIRTIO_GPU_SET_SCANOUT {
    VIRTIO_GPU_CTRL_HDR hdr;
    VIRTIO_GPU_RECT     r;
    UINT32              scanout_id;
    UINT32              resource_id;
} VIRTIO_GPU_SET_SCANOUT;

typedef struct _VIRTIO_GPU_TRANSFER_TO_HOST_2D {
    VIRTIO_GPU_CTRL_HDR hdr;
    VIRTIO_GPU_RECT     r;
    UINT64              offset;
    UINT32              resource_id;
    UINT32              padding;
} VIRTIO_GPU_TRANSFER_TO_HOST_2D;

typedef struct _VIRTIO_GPU_RESOURCE_FLUSH {
    VIRTIO_GPU_CTRL_HDR hdr;
    VIRTIO_GPU_RECT     r;
    UINT32              resource_id;
    UINT32              padding;
} VIRTIO_GPU_RESOURCE_FLUSH;
#pragma pack(pop)

_Static_assert(sizeof(VIRTIO_GPU_CTRL_HDR) == 24, "VIRTIO_GPU_CTRL_HDR must be 24 B");
_Static_assert(sizeof(VIRTIO_GPU_MEM_ENTRY) == 16, "VIRTIO_GPU_MEM_ENTRY must be 16 B");
_Static_assert(sizeof(VIRTIO_GPU_SET_SCANOUT) == 48, "VIRTIO_GPU_SET_SCANOUT must be 48 B");
_Static_assert(sizeof(VIRTIO_GPU_TRANSFER_TO_HOST_2D) == 56, "VIRTIO_GPU_TRANSFER_TO_HOST_2D must be 56 B");
_Static_assert(sizeof(VIRTIO_GPU_RESOURCE_FLUSH) == 48, "VIRTIO_GPU_RESOURCE_FLUSH must be 48 B");

typedef struct _HELIOS_EDID_TIMING {
    UINT32  width;
    UINT32  height;
    UINT32  h_total;
    UINT32  v_total;
    UINT32  refresh_hz;
    UINT64  pixel_clock_hz;
    BOOLEAN valid;
} HELIOS_EDID_TIMING;

typedef struct _VIRTIO_GPU_DEV {
    VIRTIO_PCI_DEV     pci;

    /* Pre-allocated 4 KiB DMA command & response bounce buffers (zero per-present allocs). */
    PVOID              cmd_va;
    PHYSICAL_ADDRESS   cmd_pa;
    PVOID              resp_va;
    PHYSICAL_ADDRESS   resp_pa;

    /* Active 2D scanout framebuffer (NonPagedPoolNx, B8G8R8X8 linear). */
    UINT8             *fb_va;
    SIZE_T             fb_bytes;
    UINT32             fb_width;
    UINT32             fb_height;
    UINT32             fb_stride;
    UINT32             active_resource_id;
    UINT32             next_resource_id;

    /* Host-reported display dimensions & EDID from QEMU virtio-vga. */
    UINT32             preferred_width;
    UINT32             preferred_height;
    UINT32             preferred_refresh_hz;
    UINT8              edid_data[HELIOS_EDID_MAX_BYTES];
    UINT32             edid_size;
    HELIOS_EDID_TIMING edid_timing;
} VIRTIO_GPU_DEV;

NTSTATUS VirtioGpuInit(
    VIRTIO_GPU_DEV *gpu,
    DXGKRNL_INTERFACE *dxgk,
    const CM_RESOURCE_LIST *translated_res
);

VOID VirtioGpuCleanup(VIRTIO_GPU_DEV *gpu);

NTSTATUS VirtioGpuRefreshDisplayInfo(VIRTIO_GPU_DEV *gpu);

NTSTATUS VirtioGpuSetFramebuffer(
    VIRTIO_GPU_DEV *gpu,
    UINT32 width,
    UINT32 height
);

NTSTATUS VirtioGpuDisableScanout(VIRTIO_GPU_DEV *gpu);

NTSTATUS VirtioGpuFlushRect(
    VIRTIO_GPU_DEV *gpu,
    UINT32 x,
    UINT32 y,
    UINT32 w,
    UINT32 h,
    BOOLEAN poll_only
);

#endif /* HELIOS_VIRTIO_GPU_H */
