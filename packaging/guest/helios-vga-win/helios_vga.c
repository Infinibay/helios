/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_vga.c — Infinibay Helios Windows x64 WDDM 1.2 Kernel-Mode Display-Only Driver (KMDOD)
 * for QEMU virtio-vga / virtio-gpu-pci (PCI\VEN_1AF4&DEV_1050).
 *
 * Key properties:
 * - Zero third-party / Red Hat viogpudo.sys dependencies; links strictly against ntoskrnl.exe + HAL.dll.
 * - Exposes QEMU's real EDID via DxgkDdiQueryDeviceDescriptor and presents dirty-rect updates via
 *   VirtIO-GPU 2D (TRANSFER_TO_HOST_2D + RESOURCE_FLUSH), 100% compatible with QEMU dbus_bridge.
 * - Pairs with helios_vidpn.c to publish real 60 Hz (or EDID DTD) D3DKMDT_VIDEO_SIGNAL_INFO
 *   timings OS-wide, eliminating Windows QueryDisplayConfig / Unity 1 Hz lockups.
 */

#include "helios_vga.h"

#define HELIOS_VGA_DEV_TAG 0x44564C48UL /* 'HLVD' */

/* ------------------------------------------------------------------------- */
/* Synthetic 60 Hz KMDOD VSync Control (WDDM 1.2)                            */
/* ------------------------------------------------------------------------- */

static BOOLEAN APIENTRY HeliosVsyncNotifyDirql(PVOID SynchronizeContext)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)SynchronizeContext;
    DXGKARGCB_NOTIFY_INTERRUPT_DATA notify;

    if (!dev || !dev->started || !dev->dxgk.DxgkCbNotifyInterrupt) {
        return FALSE;
    }

    RtlZeroMemory(&notify, sizeof(notify));
    notify.InterruptType = DXGK_INTERRUPT_DISPLAYONLY_VSYNC;
    notify.DisplayOnlyVsync.VidPnTargetId = 0;
    dev->dxgk.DxgkCbNotifyInterrupt(dev->dxgk.DeviceHandle, &notify);
    return TRUE;
}

static VOID NTAPI HeliosVsyncDpcRoutine(
    PKDPC Dpc,
    PVOID DeferredContext,
    PVOID SystemArgument1,
    PVOID SystemArgument2
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)DeferredContext;
    BOOLEAN notified = FALSE;
    NTSTATUS status;

    UNREFERENCED_PARAMETER(Dpc);
    UNREFERENCED_PARAMETER(SystemArgument1);
    UNREFERENCED_PARAMETER(SystemArgument2);

    if (!dev || !dev->started || InterlockedCompareExchange(&dev->vsync_enabled, 0, 0) == 0) {
        return;
    }
    if (!dev->dxgk.DxgkCbSynchronizeExecution || !dev->dxgk.DxgkCbNotifyDpc) {
        return;
    }

    status = dev->dxgk.DxgkCbSynchronizeExecution(
        dev->dxgk.DeviceHandle,
        HeliosVsyncNotifyDirql,
        dev,
        0,
        &notified
    );
    if (NT_SUCCESS(status) && notified) {
        dev->dxgk.DxgkCbNotifyDpc(dev->dxgk.DeviceHandle);
    }
}

static VOID StopVsyncTimer(HELIOS_VGA_DEVICE *dev)
{
    if (!dev) {
        return;
    }
    InterlockedExchange(&dev->vsync_enabled, 0);
    if (dev->vsync_timer_inited) {
        (VOID)KeCancelTimer(&dev->vsync_timer);
        if (KeGetCurrentIrql() == PASSIVE_LEVEL) {
            KeFlushQueuedDpcs();
        }
    }
}

static NTSTATUS APIENTRY HeliosDdiControlInterrupt(
    PVOID MiniportDeviceContext,
    DXGK_INTERRUPT_TYPE InterruptType,
    BOOLEAN EnableInterrupt
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;

    if (!dev || !dev->started) {
        return STATUS_INVALID_PARAMETER;
    }

    if (InterruptType != DXGK_INTERRUPT_DISPLAYONLY_VSYNC &&
        InterruptType != DXGK_INTERRUPT_CRTC_VSYNC) {
        return STATUS_NOT_SUPPORTED;
    }

    if (EnableInterrupt) {
        LARGE_INTEGER due;
        due.QuadPart = -166667LL; /* 16.667 ms (60 Hz) */
        InterlockedExchange(&dev->vsync_enabled, 1);
        (VOID)KeSetTimerEx(&dev->vsync_timer, due, 16, &dev->vsync_dpc);
    } else {
        InterlockedExchange(&dev->vsync_enabled, 0);
        (VOID)KeCancelTimer(&dev->vsync_timer);
    }

    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiGetScanLine(
    PVOID MiniportDeviceContext,
    DXGKARG_GETSCANLINE *pGetScanLine
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    UINT32 v_active;
    UINT32 v_total;
    ULONGLONG frame_pos;
    UINT32 line;

    if (!dev || !pGetScanLine || pGetScanLine->VidPnTargetId != 0) {
        return STATUS_INVALID_PARAMETER;
    }

    v_active = dev->gpu.fb_height >= 480U ? dev->gpu.fb_height
             : (dev->gpu.preferred_height >= 480U ? dev->gpu.preferred_height : 1080U);
    v_total  = v_active + 30U;

    /* Synthetic 60 Hz raster position (166,667 * 100 ns per frame) */
    frame_pos = KeQueryInterruptTime() % 166667ULL;
    line = (UINT32)((frame_pos * (ULONGLONG)v_total) / 166667ULL);
    if (line >= v_active) {
        pGetScanLine->InVerticalBlank = TRUE;
        pGetScanLine->ScanLine = 0;
    } else {
        pGetScanLine->InVerticalBlank = FALSE;
        pGetScanLine->ScanLine = line;
    }
    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* WDDM 1.2 Lifecycle & Hardware Callbacks                                   */
/* ------------------------------------------------------------------------- */

static NTSTATUS APIENTRY HeliosDdiAddDevice(
    PDEVICE_OBJECT PhysicalDeviceObject,
    PVOID *MiniportDeviceContext
)
{
    HELIOS_VGA_DEVICE *dev;

    if (!PhysicalDeviceObject || !MiniportDeviceContext) {
        return STATUS_INVALID_PARAMETER;
    }

    dev = (HELIOS_VGA_DEVICE *)ExAllocatePoolWithTag(
        NonPagedPoolNx, sizeof(HELIOS_VGA_DEVICE), HELIOS_VGA_DEV_TAG);
    if (!dev) {
        return STATUS_INSUFFICIENT_RESOURCES;
    }

    RtlZeroMemory(dev, sizeof(*dev));
    dev->pdo = PhysicalDeviceObject;
    dev->source_visible = TRUE;
    *MiniportDeviceContext = dev;
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiRemoveDevice(PVOID MiniportDeviceContext)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    if (dev) {
        StopVsyncTimer(dev);
        if (dev->started) {
            VirtioGpuCleanup(&dev->gpu);
            dev->started = FALSE;
        }
        ExFreePoolWithTag(dev, HELIOS_VGA_DEV_TAG);
    }
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiStartDevice(
    PVOID MiniportDeviceContext,
    PDXGK_START_INFO DxgkStartInfo,
    PDXGKRNL_INTERFACE DxgkInterface,
    PULONG NumberOfVideoPresentSources,
    PULONG NumberOfChildren
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    SIZE_T copy_sz;
    NTSTATUS status;

    UNREFERENCED_PARAMETER(DxgkStartInfo);

    if (!dev || !DxgkInterface || !NumberOfVideoPresentSources || !NumberOfChildren) {
        return STATUS_INVALID_PARAMETER;
    }

    RtlZeroMemory(&dev->dxgk, sizeof(dev->dxgk));
    copy_sz = DxgkInterface->Size < sizeof(dev->dxgk) ? DxgkInterface->Size : sizeof(dev->dxgk);
    RtlCopyMemory(&dev->dxgk, DxgkInterface, copy_sz);

    RtlZeroMemory(&dev->dev_info, sizeof(dev->dev_info));
    status = dev->dxgk.DxgkCbGetDeviceInformation(dev->dxgk.DeviceHandle, &dev->dev_info);
    if (!NT_SUCCESS(status)) {
        DbgPrint("helios_vga: DxgkCbGetDeviceInformation failed: 0x%08X\n", (unsigned)status);
        return status;
    }

    /* Acquire POST display ownership cleanly if firmware/BasicDisplay handed one off. */
    if (dev->dxgk.DxgkCbAcquirePostDisplayOwnership) {
        RtlZeroMemory(&dev->post_display_info, sizeof(dev->post_display_info));
        if (NT_SUCCESS(dev->dxgk.DxgkCbAcquirePostDisplayOwnership(
                dev->dxgk.DeviceHandle, &dev->post_display_info)) &&
            dev->post_display_info.Width > 0 && dev->post_display_info.Height > 0) {
            dev->has_post_info = TRUE;
        }
    }

    status = VirtioGpuInit(&dev->gpu, &dev->dxgk, dev->dev_info.TranslatedResourceList);
    if (!NT_SUCCESS(status)) {
        DbgPrint("helios_vga: VirtioGpuInit failed: 0x%08X\n", (unsigned)status);
        return status;
    }

    KeInitializeTimer(&dev->vsync_timer);
    KeInitializeDpc(&dev->vsync_dpc, HeliosVsyncDpcRoutine, dev);
    dev->vsync_enabled = 0;
    dev->vsync_timer_inited = TRUE;

    dev->started = TRUE;
    dev->source_visible = TRUE;
    *NumberOfVideoPresentSources = 1U;
    *NumberOfChildren            = 1U;

    DbgPrint("helios_vga: WDDM 1.2 KMDOD started (preferred=%ux%u@%uHz, edid=%uB)\n",
             (unsigned)dev->gpu.preferred_width,
             (unsigned)dev->gpu.preferred_height,
             (unsigned)dev->gpu.preferred_refresh_hz,
             (unsigned)dev->gpu.edid_size);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiStopDevice(PVOID MiniportDeviceContext)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    if (dev) {
        StopVsyncTimer(dev);
        if (dev->started) {
            VirtioGpuCleanup(&dev->gpu);
            dev->started = FALSE;
        }
    }
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiStopAndReleasePostDisplay(
    PVOID MiniportDeviceContext,
    D3DDDI_VIDEO_PRESENT_TARGET_ID TargetId,
    PDXGK_DISPLAY_INFORMATION DisplayInfo
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    UNREFERENCED_PARAMETER(TargetId);

    if (DisplayInfo) {
        if (dev && dev->has_post_info) {
            *DisplayInfo = dev->post_display_info;
            DisplayInfo->TargetId = 0;
        } else {
            RtlZeroMemory(DisplayInfo, sizeof(*DisplayInfo));
            DisplayInfo->TargetId = 0;
        }
    }

    return HeliosDdiStopDevice(MiniportDeviceContext);
}

static NTSTATUS APIENTRY HeliosDdiDispatchIoRequest(
    PVOID MiniportDeviceContext,
    ULONG VidPnSourceId,
    PVOID VideoRequestPacket
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(VidPnSourceId);
    UNREFERENCED_PARAMETER(VideoRequestPacket);
    return STATUS_NOT_SUPPORTED;
}

static BOOLEAN APIENTRY HeliosDdiInterruptRoutine(PVOID MiniportDeviceContext, ULONG MessageNumber)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    UNREFERENCED_PARAMETER(MessageNumber);

    if (!dev || !dev->started) {
        return FALSE;
    }
    return VirtioPciHandleIsr(&dev->gpu.pci);
}

static VOID APIENTRY HeliosDdiDpcRoutine(PVOID MiniportDeviceContext)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    if (dev && dev->started) {
        VirtioPciHandleDpc(&dev->gpu.pci);
    }
}

static NTSTATUS APIENTRY HeliosDdiQueryChildRelations(
    PVOID MiniportDeviceContext,
    PDXGK_CHILD_DESCRIPTOR ChildRelations,
    ULONG ChildRelationsSize
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);

    if (!ChildRelations || ChildRelationsSize < 2U * sizeof(DXGK_CHILD_DESCRIPTOR)) {
        return STATUS_BUFFER_TOO_SMALL;
    }

    RtlZeroMemory(ChildRelations, ChildRelationsSize);
    ChildRelations[0].ChildDeviceType = TypeVideoOutput;
    ChildRelations[0].ChildCapabilities.Type.VideoOutput.InterfaceTechnology = D3DKMDT_VOT_HD15;
    ChildRelations[0].ChildCapabilities.Type.VideoOutput.MonitorOrientationAwareness = D3DKMDT_MOA_NONE;
    ChildRelations[0].ChildCapabilities.Type.VideoOutput.SupportsSdtvModes = FALSE;
    ChildRelations[0].ChildCapabilities.HpdAwareness = HpdAwarenessAlwaysConnected;
    ChildRelations[0].AcpiUid  = 0;
    ChildRelations[0].ChildUid = 0;
    /* ChildRelations[1] remains zero-initialized as sentinel. */
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiQueryChildStatus(
    PVOID MiniportDeviceContext,
    PDXGK_CHILD_STATUS ChildStatus,
    BOOLEAN NonDestructiveOnly
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(NonDestructiveOnly);

    if (!ChildStatus || ChildStatus->ChildUid != 0) {
        return STATUS_INVALID_PARAMETER;
    }

    if (ChildStatus->Type == StatusConnection) {
        ChildStatus->HotPlug.Connected = TRUE;
        return STATUS_SUCCESS;
    }
    if (ChildStatus->Type == StatusRotation) {
        ChildStatus->Rotation.Angle = 0;
        return STATUS_SUCCESS;
    }
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY HeliosDdiQueryDeviceDescriptor(
    PVOID MiniportDeviceContext,
    ULONG ChildUid,
    PDXGK_DEVICE_DESCRIPTOR DeviceDescriptor
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    ULONG avail;
    ULONG to_copy;

    if (!dev || ChildUid != 0 || !DeviceDescriptor || !DeviceDescriptor->DescriptorBuffer) {
        return STATUS_INVALID_PARAMETER;
    }
    if (dev->gpu.edid_size == 0) {
        return STATUS_MONITOR_NO_DESCRIPTOR;
    }
    if (DeviceDescriptor->DescriptorOffset >= dev->gpu.edid_size) {
        return STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA;
    }

    avail = dev->gpu.edid_size - DeviceDescriptor->DescriptorOffset;
    to_copy = DeviceDescriptor->DescriptorLength < avail ? DeviceDescriptor->DescriptorLength : avail;
    RtlCopyMemory(
        DeviceDescriptor->DescriptorBuffer,
        dev->gpu.edid_data + DeviceDescriptor->DescriptorOffset,
        to_copy
    );
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiSetPowerState(
    PVOID MiniportDeviceContext,
    ULONG DeviceUid,
    DEVICE_POWER_STATE DevicePowerState,
    POWER_ACTION ActionType
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(DeviceUid);
    UNREFERENCED_PARAMETER(DevicePowerState);
    UNREFERENCED_PARAMETER(ActionType);
    return STATUS_SUCCESS;
}

static VOID APIENTRY HeliosDdiResetDevice(PVOID MiniportDeviceContext)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
}

static VOID APIENTRY HeliosDdiUnload(VOID)
{
    DbgPrint("helios_vga: unloaded\n");
}

static NTSTATUS APIENTRY HeliosDdiSetPointerPosition(
    PVOID MiniportDeviceContext,
    const VOID *pSetPointerPosition
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(pSetPointerPosition);
    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiSetPointerShape(
    PVOID MiniportDeviceContext,
    const VOID *pSetPointerShape
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(pSetPointerShape);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY HeliosDdiEscape(
    PVOID MiniportDeviceContext,
    const VOID *pEscape
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(pEscape);
    return STATUS_NOT_SUPPORTED;
}

static NTSTATUS APIENTRY HeliosDdiQueryAdapterInfo(
    PVOID MiniportDeviceContext,
    const DXGKARG_QUERYADAPTERINFO *pQueryAdapterInfo
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);

    if (!pQueryAdapterInfo) {
        return STATUS_INVALID_PARAMETER;
    }

    if (pQueryAdapterInfo->Type == DXGKQAITYPE_DRIVERCAPS) {
        DXGK_DRIVERCAPS caps;
        SIZE_T copy_sz;

        if (!pQueryAdapterInfo->pOutputData || pQueryAdapterInfo->OutputDataSize == 0) {
            return STATUS_BUFFER_TOO_SMALL;
        }
        RtlZeroMemory(&caps, sizeof(caps));
        caps.HighestAcceptableAddress.QuadPart = -1LL;
        caps.MaxPointerWidth       = 0U; /* Software cursor avoids guest/host desync */
        caps.MaxPointerHeight      = 0U;
        caps.PointerCaps.Value     = 0U;
        caps.WDDMVersion           = DXGKDDI_WDDMv1_2;
        caps.SupportNonVGA         = TRUE;
        caps.SupportSmoothRotation = FALSE;

        RtlZeroMemory(pQueryAdapterInfo->pOutputData, pQueryAdapterInfo->OutputDataSize);
        copy_sz = pQueryAdapterInfo->OutputDataSize < sizeof(caps)
            ? pQueryAdapterInfo->OutputDataSize
            : sizeof(caps);
        RtlCopyMemory(pQueryAdapterInfo->pOutputData, &caps, copy_sz);
        return STATUS_SUCCESS;
    }

    return STATUS_NOT_SUPPORTED;
}

/* ------------------------------------------------------------------------- */
/* PresentDisplayOnly & SystemDisplay (BSOD/Crash Screen)                    */
/* ------------------------------------------------------------------------- */

static VOID CopyRectToFb(
    VIRTIO_GPU_DEV *gpu,
    const UINT8 *src,
    LONG src_pitch,
    LONG x0,
    LONG y0,
    LONG x1,
    LONG y1
)
{
    LONG y;
    SIZE_T row_bytes;

    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (LONG)gpu->fb_width)  x1 = (LONG)gpu->fb_width;
    if (y1 > (LONG)gpu->fb_height) y1 = (LONG)gpu->fb_height;
    if (x0 >= x1 || y0 >= y1) {
        return;
    }

    row_bytes = (SIZE_T)(x1 - x0) * 4U;
    for (y = y0; y < y1; y++) {
        const UINT8 *src_row = src + (LONG_PTR)y * (LONG_PTR)src_pitch + (LONG_PTR)x0 * 4;
        UINT8 *dst_row = gpu->fb_va + (SIZE_T)y * (SIZE_T)gpu->fb_stride + (SIZE_T)x0 * 4U;
        RtlCopyMemory(dst_row, src_row, row_bytes);
    }
}

static VOID ApplyMoveRectInFb(VIRTIO_GPU_DEV *gpu, const D3DKMT_MOVE_RECT *mv)
{
    LONG dx = mv->DestRect.left;
    LONG dy = mv->DestRect.top;
    LONG w  = mv->DestRect.right - mv->DestRect.left;
    LONG h  = mv->DestRect.bottom - mv->DestRect.top;
    LONG sx = mv->SourcePoint.x;
    LONG sy = mv->SourcePoint.y;
    LONG row;

    if (w <= 0 || h <= 0) return;
    if (sx < 0 || sy < 0 || dx < 0 || dy < 0) return;
    if (sx + w > (LONG)gpu->fb_width || sy + h > (LONG)gpu->fb_height) return;
    if (dx + w > (LONG)gpu->fb_width || dy + h > (LONG)gpu->fb_height) return;

    if (dy <= sy) {
        for (row = 0; row < h; row++) {
            UINT8 *dst = gpu->fb_va + (SIZE_T)(dy + row) * gpu->fb_stride + (SIZE_T)dx * 4U;
            UINT8 *src = gpu->fb_va + (SIZE_T)(sy + row) * gpu->fb_stride + (SIZE_T)sx * 4U;
            RtlMoveMemory(dst, src, (SIZE_T)w * 4U);
        }
    } else {
        for (row = h - 1; row >= 0; row--) {
            UINT8 *dst = gpu->fb_va + (SIZE_T)(dy + row) * gpu->fb_stride + (SIZE_T)dx * 4U;
            UINT8 *src = gpu->fb_va + (SIZE_T)(sy + row) * gpu->fb_stride + (SIZE_T)sx * 4U;
            RtlMoveMemory(dst, src, (SIZE_T)w * 4U);
        }
    }
}

static NTSTATUS APIENTRY HeliosDdiPresentDisplayOnly(
    PVOID MiniportDeviceContext,
    const DXGKARG_PRESENT_DISPLAYONLY *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    VIRTIO_GPU_DEV *gpu;
    LONG bx0, by0, bx1, by1;
    ULONG i;

    if (!dev || !pArg) {
        return STATUS_INVALID_PARAMETER;
    }
    gpu = &dev->gpu;
    if (!dev->started || !gpu->fb_va || gpu->active_resource_id == 0 || !pArg->pSource) {
        return STATUS_SUCCESS;
    }
    if (pArg->BytesPerPixel != 4U || pArg->Pitch == 0) {
        return STATUS_NOT_SUPPORTED;
    }

    bx0 = (LONG)gpu->fb_width;
    by0 = (LONG)gpu->fb_height;
    bx1 = 0;
    by1 = 0;

    if (pArg->NumMoves > 0 && pArg->pMoves != NULL) {
        for (i = 0; i < pArg->NumMoves; i++) {
            const D3DKMT_MOVE_RECT *mv = &pArg->pMoves[i];
            ApplyMoveRectInFb(gpu, mv);
            if (mv->DestRect.left   < bx0) bx0 = mv->DestRect.left;
            if (mv->DestRect.top    < by0) by0 = mv->DestRect.top;
            if (mv->DestRect.right  > bx1) bx1 = mv->DestRect.right;
            if (mv->DestRect.bottom > by1) by1 = mv->DestRect.bottom;
        }
    }

    if (pArg->NumDirtyRects > 0 && pArg->pDirtyRect != NULL) {
        for (i = 0; i < pArg->NumDirtyRects; i++) {
            const HELIOS_RECT *rc = &pArg->pDirtyRect[i];
            CopyRectToFb(gpu, (const UINT8 *)pArg->pSource, pArg->Pitch,
                         rc->left, rc->top, rc->right, rc->bottom);
            if (rc->left   < bx0) bx0 = rc->left;
            if (rc->top    < by0) by0 = rc->top;
            if (rc->right  > bx1) bx1 = rc->right;
            if (rc->bottom > by1) by1 = rc->bottom;
        }
    } else if (pArg->NumMoves == 0) {
        CopyRectToFb(gpu, (const UINT8 *)pArg->pSource, pArg->Pitch,
                     0, 0, (LONG)gpu->fb_width, (LONG)gpu->fb_height);
        bx0 = 0;
        by0 = 0;
        bx1 = (LONG)gpu->fb_width;
        by1 = (LONG)gpu->fb_height;
    }

    if (bx0 < 0) bx0 = 0;
    if (by0 < 0) by0 = 0;
    if (bx1 > (LONG)gpu->fb_width)  bx1 = (LONG)gpu->fb_width;
    if (by1 > (LONG)gpu->fb_height) by1 = (LONG)gpu->fb_height;

    if (bx0 < bx1 && by0 < by1) {
        (VOID)VirtioGpuFlushRect(
            gpu,
            (UINT32)bx0,
            (UINT32)by0,
            (UINT32)(bx1 - bx0),
            (UINT32)(by1 - by0),
            FALSE
        );
    }

    return STATUS_SUCCESS;
}

static NTSTATUS APIENTRY HeliosDdiSystemDisplayEnable(
    PVOID MiniportDeviceContext,
    D3DDDI_VIDEO_PRESENT_TARGET_ID TargetId,
    PDXGKARG_SYSTEM_DISPLAY_ENABLE_FLAGS Flags,
    UINT *Width,
    UINT *Height,
    D3DDDIFORMAT *ColorFormat
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    UNREFERENCED_PARAMETER(TargetId);
    UNREFERENCED_PARAMETER(Flags);

    if (!dev || !dev->gpu.fb_va || dev->gpu.fb_width == 0 || dev->gpu.fb_height == 0) {
        return STATUS_UNSUCCESSFUL;
    }
    if (Width)       *Width       = dev->gpu.fb_width;
    if (Height)      *Height      = dev->gpu.fb_height;
    if (ColorFormat) *ColorFormat = D3DDDIFMT_A8R8G8B8;
    return STATUS_SUCCESS;
}

static VOID APIENTRY HeliosDdiSystemDisplayWrite(
    PVOID MiniportDeviceContext,
    PVOID Source,
    UINT SourceWidth,
    UINT SourceHeight,
    UINT SourceStride,
    UINT PositionX,
    UINT PositionY
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    VIRTIO_GPU_DEV *gpu;
    UINT y;

    if (!dev || !Source || !dev->gpu.fb_va || dev->gpu.active_resource_id == 0) {
        return;
    }
    gpu = &dev->gpu;
    if (PositionX >= gpu->fb_width || PositionY >= gpu->fb_height) {
        return;
    }
    if (PositionX + SourceWidth  > gpu->fb_width)  SourceWidth  = gpu->fb_width  - PositionX;
    if (PositionY + SourceHeight > gpu->fb_height) SourceHeight = gpu->fb_height - PositionY;

    for (y = 0; y < SourceHeight; y++) {
        const UINT8 *src_row = (const UINT8 *)Source + (SIZE_T)y * (SIZE_T)SourceStride;
        UINT8 *dst_row = gpu->fb_va + (SIZE_T)(PositionY + y) * gpu->fb_stride + (SIZE_T)PositionX * 4U;
        RtlCopyMemory(dst_row, src_row, (SIZE_T)SourceWidth * 4U);
    }

    (VOID)VirtioGpuFlushRect(gpu, PositionX, PositionY, SourceWidth, SourceHeight, TRUE);
}

/* ------------------------------------------------------------------------- */
/* DriverEntry                                                               */
/* ------------------------------------------------------------------------- */

DRIVER_INITIALIZE DriverEntry;

NTSTATUS NTAPI DriverEntry(PDRIVER_OBJECT DriverObject, PUNICODE_STRING RegistryPath)
{
    KMDDOD_INITIALIZATION_DATA init;

    RtlZeroMemory(&init, sizeof(init));
    init.Version = DXGKDDI_INTERFACE_VERSION_WIN8;

    init.DxgkDdiAddDevice                     = HeliosDdiAddDevice;
    init.DxgkDdiStartDevice                   = HeliosDdiStartDevice;
    init.DxgkDdiStopDevice                    = HeliosDdiStopDevice;
    init.DxgkDdiRemoveDevice                  = HeliosDdiRemoveDevice;
    init.DxgkDdiDispatchIoRequest             = HeliosDdiDispatchIoRequest;
    init.DxgkDdiInterruptRoutine              = HeliosDdiInterruptRoutine;
    init.DxgkDdiDpcRoutine                    = HeliosDdiDpcRoutine;
    init.DxgkDdiQueryChildRelations           = HeliosDdiQueryChildRelations;
    init.DxgkDdiQueryChildStatus              = HeliosDdiQueryChildStatus;
    init.DxgkDdiQueryDeviceDescriptor         = HeliosDdiQueryDeviceDescriptor;
    init.DxgkDdiSetPowerState                 = HeliosDdiSetPowerState;
    init.DxgkDdiResetDevice                   = HeliosDdiResetDevice;
    init.DxgkDdiUnload                        = HeliosDdiUnload;
    init.DxgkDdiQueryAdapterInfo              = HeliosDdiQueryAdapterInfo;
    init.DxgkDdiSetPointerPosition            = HeliosDdiSetPointerPosition;
    init.DxgkDdiSetPointerShape               = HeliosDdiSetPointerShape;
    init.DxgkDdiEscape                        = HeliosDdiEscape;
    init.DxgkDdiIsSupportedVidPn              = HeliosDdiIsSupportedVidPn;
    init.DxgkDdiRecommendFunctionalVidPn      = HeliosDdiRecommendFunctionalVidPn;
    init.DxgkDdiEnumVidPnCofuncModality       = HeliosDdiEnumVidPnCofuncModality;
    init.DxgkDdiSetVidPnSourceVisibility      = HeliosDdiSetVidPnSourceVisibility;
    init.DxgkDdiCommitVidPn                   = HeliosDdiCommitVidPn;
    init.DxgkDdiUpdateActiveVidPnPresentPath  = HeliosDdiUpdateActiveVidPnPresentPath;
    init.DxgkDdiRecommendMonitorModes         = HeliosDdiRecommendMonitorModes;
    init.DxgkDdiGetScanLine                   = HeliosDdiGetScanLine;
    init.DxgkDdiQueryVidPnHWCapability        = HeliosDdiQueryVidPnHWCapability;
    init.DxgkDdiPresentDisplayOnly            = HeliosDdiPresentDisplayOnly;
    init.DxgkDdiStopDeviceAndReleasePostDisplayOwnership = HeliosDdiStopAndReleasePostDisplay;
    init.DxgkDdiSystemDisplayEnable           = HeliosDdiSystemDisplayEnable;
    init.DxgkDdiSystemDisplayWrite            = HeliosDdiSystemDisplayWrite;
    init.DxgkDdiControlInterrupt              = HeliosDdiControlInterrupt;

    DbgPrint("helios_vga: DriverEntry registering WDDM 1.2 KMDOD (60Hz VirtIO-GPU)\n");
    return HeliosDxgkInitializeDisplayOnlyDriver(DriverObject, RegistryPath, &init);
}
