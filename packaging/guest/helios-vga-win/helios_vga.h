/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_vga.h — Internal device state and VidPN callback prototypes for helios_vga.sys.
 */

#ifndef HELIOS_VGA_H
#define HELIOS_VGA_H

#include "virtio_gpu.h"

typedef struct _HELIOS_MODE_ENTRY {
    UINT32 width;
    UINT32 height;
} HELIOS_MODE_ENTRY;

typedef struct _HELIOS_VGA_DEVICE {
    PDEVICE_OBJECT           pdo;
    DXGKRNL_INTERFACE        dxgk;
    DXGK_DEVICE_INFO         dev_info;
    DXGK_DISPLAY_INFORMATION post_display_info;
    BOOLEAN                  has_post_info;
    BOOLEAN                  started;
    BOOLEAN                  source_visible;

    /* Synthetic 60 Hz KMDOD VSync timer/DPC (WDDM 1.2 VSync Control) */
    KTIMER                   vsync_timer;
    KDPC                     vsync_dpc;
    volatile LONG            vsync_enabled;
    BOOLEAN                  vsync_timer_inited;

    VIRTIO_GPU_DEV           gpu;
} HELIOS_VGA_DEVICE;

/* VidPN & Monitor Mode Negotiation DDIs (helios_vidpn.c) */
NTSTATUS APIENTRY HeliosDdiIsSupportedVidPn(
    PVOID MiniportDeviceContext,
    DXGKARG_ISSUPPORTEDVIDPN *pIsSupportedVidPn
);

NTSTATUS APIENTRY HeliosDdiRecommendFunctionalVidPn(
    PVOID MiniportDeviceContext,
    const DXGKARG_RECOMMENDFUNCTIONALVIDPN *pArg
);

NTSTATUS APIENTRY HeliosDdiEnumVidPnCofuncModality(
    PVOID MiniportDeviceContext,
    const DXGKARG_ENUMVIDPNCOFUNCMODALITY *pArg
);

NTSTATUS APIENTRY HeliosDdiSetVidPnSourceVisibility(
    PVOID MiniportDeviceContext,
    const DXGKARG_SETVIDPNSOURCEVISIBILITY *pArg
);

NTSTATUS APIENTRY HeliosDdiCommitVidPn(
    PVOID MiniportDeviceContext,
    const DXGKARG_COMMITVIDPN *pArg
);

NTSTATUS APIENTRY HeliosDdiUpdateActiveVidPnPresentPath(
    PVOID MiniportDeviceContext,
    const DXGKARG_UPDATEACTIVEVIDPNPRESENTPATH *pArg
);

NTSTATUS APIENTRY HeliosDdiRecommendMonitorModes(
    PVOID MiniportDeviceContext,
    const DXGKARG_RECOMMENDMONITORMODES *pArg
);

NTSTATUS APIENTRY HeliosDdiQueryVidPnHWCapability(
    PVOID MiniportDeviceContext,
    DXGKARG_QUERYVIDPNHWCAPABILITY *pArg
);

#endif /* HELIOS_VGA_H */
