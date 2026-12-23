/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_vidpn.c — WDDM 1.2 VidPN & Monitor mode negotiation for helios_vga.sys.
 *
 * Populates real, mathematically consistent 60 Hz (or EDID DTD) D3DKMDT_VIDEO_SIGNAL_INFO
 * on every VidPN target mode and monitor source mode — NEVER D3DKMDT_FREQUENCY_NOTSPECIFIED.
 */

#include "helios_vga.h"

static const HELIOS_MODE_ENTRY g_StandardModes[] = {
    { 3840U, 2160U },
    { 2560U, 1440U },
    { 1920U, 1200U },
    { 1920U, 1080U },
    { 1680U, 1050U },
    { 1600U,  900U },
    { 1440U,  900U },
    { 1366U,  768U },
    { 1280U, 1024U },
    { 1280U,  800U },
    { 1280U,  720U },
    { 1024U,  768U },
    {  800U,  600U }
};

static VOID FillVideoSignalInfo(
    const HELIOS_VGA_DEVICE *dev,
    UINT32 width,
    UINT32 height,
    D3DKMDT_VIDEO_SIGNAL_INFO *sig
)
{
    UINT32 hz = 60U;
    UINT32 h_total;
    UINT32 v_total;
    UINT64 pclk_hz;

    UNREFERENCED_PARAMETER(dev);

    RtlZeroMemory(sig, sizeof(*sig));
    sig->VideoStandard = D3DKMDT_VSS_OTHER;
    sig->ActiveSize.cx = width;
    sig->ActiveSize.cy = height;

    /* Consistent exact 60 Hz (60000/1000) CVT-RB-like timing matching our 60 Hz VSync clock,
     * ensuring PixelRate == HTotal * VTotal * VSyncFreq and uniform 60 Hz across CCD/WMI/Unity. */
    h_total = width + 160U;
    v_total = height + 30U;
    pclk_hz = (UINT64)h_total * (UINT64)v_total * (UINT64)hz;

    sig->TotalSize.cx          = h_total;
    sig->TotalSize.cy          = v_total;
    sig->VSyncFreq.Numerator   = hz * 1000U;
    sig->VSyncFreq.Denominator = 1000U;
    sig->HSyncFreq.Numerator   = v_total * hz;
    sig->HSyncFreq.Denominator = 1U;
    sig->PixelRate             = (SIZE_T)pclk_hz;
    sig->ScanLineOrdering      = D3DDDI_VSSLO_PROGRESSIVE;
}

static UINT32 BuildModeList(const HELIOS_VGA_DEVICE *dev, HELIOS_MODE_ENTRY *out, UINT32 max_out)
{
    UINT32 count = 0;
    UINT32 i;

    if (count < max_out && dev->gpu.preferred_width >= 640U && dev->gpu.preferred_height >= 480U) {
        out[count].width  = dev->gpu.preferred_width;
        out[count].height = dev->gpu.preferred_height;
        count++;
    }

    for (i = 0; i < (UINT32)(sizeof(g_StandardModes) / sizeof(g_StandardModes[0])) && count < max_out; i++) {
        UINT32 j;
        BOOLEAN dup = FALSE;
        for (j = 0; j < count; j++) {
            if (out[j].width == g_StandardModes[i].width &&
                out[j].height == g_StandardModes[i].height) {
                dup = TRUE;
                break;
            }
        }
        if (!dup) {
            out[count++] = g_StandardModes[i];
        }
    }
    return count;
}

static NTSTATUS AddSourceMode(
    D3DKMDT_HVIDPNSOURCEMODESET hSet,
    const DXGK_VIDPNSOURCEMODESET_INTERFACE *pIf,
    UINT32 width,
    UINT32 height,
    D3DKMDT_VIDEO_PRESENT_SOURCE_MODE_ID *out_id
)
{
    D3DKMDT_VIDPN_SOURCE_MODE *mode = NULL;
    NTSTATUS st = pIf->pfnCreateNewModeInfo(hSet, &mode);
    if (!NT_SUCCESS(st) || !mode) {
        return NT_SUCCESS(st) ? STATUS_INSUFFICIENT_RESOURCES : st;
    }

    mode->Type = D3DKMDT_RMT_GRAPHICS;
    mode->Format.Graphics.PrimSurfSize.cx      = width;
    mode->Format.Graphics.PrimSurfSize.cy      = height;
    mode->Format.Graphics.VisibleRegionSize.cx = width;
    mode->Format.Graphics.VisibleRegionSize.cy = height;
    mode->Format.Graphics.Stride               = width * 4U;
    mode->Format.Graphics.PixelFormat          = D3DDDIFMT_A8R8G8B8;
    mode->Format.Graphics.ColorBasis           = D3DKMDT_CB_SRGB;
    mode->Format.Graphics.PixelValueAccessMode = D3DKMDT_PVAM_DIRECT;

    if (out_id) {
        *out_id = mode->Id;
    }

    st = pIf->pfnAddMode(hSet, mode);
    if (!NT_SUCCESS(st)) {
        (VOID)pIf->pfnReleaseModeInfo(hSet, mode);
    }
    return st;
}

static NTSTATUS AddTargetMode(
    const HELIOS_VGA_DEVICE *dev,
    D3DKMDT_HVIDPNTARGETMODESET hSet,
    const DXGK_VIDPNTARGETMODESET_INTERFACE *pIf,
    UINT32 width,
    UINT32 height,
    BOOLEAN preferred,
    D3DKMDT_VIDEO_PRESENT_TARGET_MODE_ID *out_id
)
{
    D3DKMDT_VIDPN_TARGET_MODE *mode = NULL;
    NTSTATUS st = pIf->pfnCreateNewModeInfo(hSet, &mode);
    if (!NT_SUCCESS(st) || !mode) {
        return NT_SUCCESS(st) ? STATUS_INSUFFICIENT_RESOURCES : st;
    }

    FillVideoSignalInfo(dev, width, height, &mode->VideoSignalInfo);
    mode->Preference = preferred ? D3DKMDT_MP_PREFERRED : D3DKMDT_MP_NOTPREFERRED;

    if (out_id) {
        *out_id = mode->Id;
    }

    st = pIf->pfnAddMode(hSet, mode);
    if (!NT_SUCCESS(st)) {
        (VOID)pIf->pfnReleaseModeInfo(hSet, mode);
    }
    return st;
}

NTSTATUS APIENTRY HeliosDdiIsSupportedVidPn(
    PVOID MiniportDeviceContext,
    DXGKARG_ISSUPPORTEDVIDPN *pIsSupportedVidPn
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    const DXGK_VIDPN_INTERFACE *vidpn_if = NULL;
    D3DKMDT_HVIDPNTOPOLOGY topo = NULL;
    const DXGK_VIDPNTOPOLOGY_INTERFACE *topo_if = NULL;
    const D3DKMDT_VIDPN_PRESENT_PATH *path = NULL;
    NTSTATUS st;

    if (!dev || !pIsSupportedVidPn) {
        return STATUS_INVALID_PARAMETER;
    }

    pIsSupportedVidPn->IsVidPnSupported = FALSE;
    if (!pIsSupportedVidPn->hDesiredVidPn) {
        pIsSupportedVidPn->IsVidPnSupported = TRUE;
        return STATUS_SUCCESS;
    }

    st = dev->dxgk.DxgkCbQueryVidPnInterface(
        pIsSupportedVidPn->hDesiredVidPn, DXGK_VIDPN_INTERFACE_VERSION_V1, &vidpn_if);
    if (!NT_SUCCESS(st)) {
        return st;
    }

    st = vidpn_if->pfnGetTopology(pIsSupportedVidPn->hDesiredVidPn, &topo, &topo_if);
    if (!NT_SUCCESS(st)) {
        return st;
    }

    st = topo_if->pfnAcquireFirstPathInfo(topo, &path);
    if (st == STATUS_GRAPHICS_DATASET_IS_EMPTY) {
        pIsSupportedVidPn->IsVidPnSupported = TRUE;
        return STATUS_SUCCESS;
    }
    if (!NT_SUCCESS(st)) {
        return st;
    }

    pIsSupportedVidPn->IsVidPnSupported = TRUE;
    while (path) {
        const D3DKMDT_VIDPN_PRESENT_PATH *next_path = NULL;
        if (path->VidPnSourceId != 0 || path->VidPnTargetId != 0) {
            pIsSupportedVidPn->IsVidPnSupported = FALSE;
        }
        st = topo_if->pfnAcquireNextPathInfo(topo, path, &next_path);
        (VOID)topo_if->pfnReleasePathInfo(topo, path);
        if (st == STATUS_GRAPHICS_NO_MORE_ELEMENTS_IN_DATASET) {
            break;
        }
        if (!NT_SUCCESS(st)) {
            return st;
        }
        path = next_path;
    }

    return STATUS_SUCCESS;
}

NTSTATUS APIENTRY HeliosDdiRecommendFunctionalVidPn(
    PVOID MiniportDeviceContext,
    const DXGKARG_RECOMMENDFUNCTIONALVIDPN *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    const DXGK_VIDPN_INTERFACE *vidpn_if = NULL;
    D3DKMDT_HVIDPNTOPOLOGY topo = NULL;
    const DXGK_VIDPNTOPOLOGY_INTERFACE *topo_if = NULL;
    D3DKMDT_VIDPN_PRESENT_PATH *path = NULL;
    D3DKMDT_HVIDPNSOURCEMODESET src_set = NULL;
    const DXGK_VIDPNSOURCEMODESET_INTERFACE *src_if = NULL;
    D3DKMDT_HVIDPNTARGETMODESET tgt_set = NULL;
    const DXGK_VIDPNTARGETMODESET_INTERFACE *tgt_if = NULL;
    D3DKMDT_VIDEO_PRESENT_SOURCE_MODE_ID src_id = 0;
    D3DKMDT_VIDEO_PRESENT_TARGET_MODE_ID tgt_id = 0;
    UINT32 w, h;
    NTSTATUS st;

    if (!dev || !pArg || !pArg->hRecommendedFunctionalVidPn) {
        return STATUS_INVALID_PARAMETER;
    }

    w = dev->gpu.preferred_width  >= 640U ? dev->gpu.preferred_width  : 1920U;
    h = dev->gpu.preferred_height >= 480U ? dev->gpu.preferred_height : 1080U;

    st = dev->dxgk.DxgkCbQueryVidPnInterface(
        pArg->hRecommendedFunctionalVidPn, DXGK_VIDPN_INTERFACE_VERSION_V1, &vidpn_if);
    if (!NT_SUCCESS(st)) return st;

    st = vidpn_if->pfnGetTopology(pArg->hRecommendedFunctionalVidPn, &topo, &topo_if);
    if (!NT_SUCCESS(st)) return st;

    /* Add Source 0 -> Target 0 path */
    st = topo_if->pfnCreateNewPathInfo(topo, &path);
    if (!NT_SUCCESS(st)) return st;

    path->VidPnSourceId = 0;
    path->VidPnTargetId = 0;
    path->ImportanceOrdinal = D3DKMDT_VPPI_PRIMARY;
    path->ContentTransformation.Scaling  = D3DKMDT_VPPS_IDENTITY;
    path->ContentTransformation.ScalingSupport.Identity = 1;
    path->ContentTransformation.Rotation = D3DKMDT_VPPR_IDENTITY;
    path->ContentTransformation.RotationSupport.Identity = 1;
    path->VisibleFromActiveTLOffset.cx = 0;
    path->VisibleFromActiveTLOffset.cy = 0;
    path->VisibleFromActiveBROffset.cx = 0;
    path->VisibleFromActiveBROffset.cy = 0;
    path->VidPnTargetColorBasis = D3DKMDT_CB_SRGB;
    path->VidPnTargetColorCoeffDynamicRanges.FirstChannel  = 8;
    path->VidPnTargetColorCoeffDynamicRanges.SecondChannel = 8;
    path->VidPnTargetColorCoeffDynamicRanges.ThirdChannel  = 8;
    path->VidPnTargetColorCoeffDynamicRanges.FourthChannel = 0;
    path->Content = D3DKMDT_VPPC_GRAPHICS;
    path->CopyProtection.CopyProtectionType = D3DKMDT_VPPMT_NOPROTECTION;
    path->CopyProtection.CopyProtectionSupport.NoProtection = 1;
    path->GammaRamp.Type = D3DDDI_GAMMARAMP_DEFAULT;

    st = topo_if->pfnAddPath(topo, path);
    if (!NT_SUCCESS(st)) {
        (VOID)topo_if->pfnReleasePathInfo(topo, path);
        return st;
    }

    /* Source mode set + pin */
    st = vidpn_if->pfnCreateNewSourceModeSet(
        pArg->hRecommendedFunctionalVidPn, 0, &src_set, &src_if);
    if (!NT_SUCCESS(st)) return st;

    st = AddSourceMode(src_set, src_if, w, h, &src_id);
    if (NT_SUCCESS(st)) {
        st = src_if->pfnPinMode(src_set, src_id);
    }
    if (NT_SUCCESS(st)) {
        st = vidpn_if->pfnAssignSourceModeSet(pArg->hRecommendedFunctionalVidPn, 0, src_set);
    } else {
        (VOID)vidpn_if->pfnReleaseSourceModeSet(pArg->hRecommendedFunctionalVidPn, src_set);
    }
    if (!NT_SUCCESS(st)) return st;

    /* Target mode set + pin (real 60 Hz signal info!) */
    st = vidpn_if->pfnCreateNewTargetModeSet(
        pArg->hRecommendedFunctionalVidPn, 0, &tgt_set, &tgt_if);
    if (!NT_SUCCESS(st)) return st;

    st = AddTargetMode(dev, tgt_set, tgt_if, w, h, TRUE, &tgt_id);
    if (NT_SUCCESS(st)) {
        st = tgt_if->pfnPinMode(tgt_set, tgt_id);
    }
    if (NT_SUCCESS(st)) {
        st = vidpn_if->pfnAssignTargetModeSet(pArg->hRecommendedFunctionalVidPn, 0, tgt_set);
    } else {
        (VOID)vidpn_if->pfnReleaseTargetModeSet(pArg->hRecommendedFunctionalVidPn, tgt_set);
    }
    return st;
}

static NTSTATUS PopulateSourceModeSet(
    const HELIOS_VGA_DEVICE *dev,
    const DXGK_VIDPN_INTERFACE *vidpn_if,
    D3DKMDT_HVIDPN hVidPn,
    D3DDDI_VIDEO_PRESENT_SOURCE_ID src_id,
    const D3DKMDT_VIDPN_TARGET_MODE *pinned_tgt
)
{
    D3DKMDT_HVIDPNSOURCEMODESET new_set = NULL;
    const DXGK_VIDPNSOURCEMODESET_INTERFACE *new_if = NULL;
    NTSTATUS st;

    st = vidpn_if->pfnCreateNewSourceModeSet(hVidPn, src_id, &new_set, &new_if);
    if (!NT_SUCCESS(st)) return st;

    if (pinned_tgt &&
        pinned_tgt->VideoSignalInfo.ActiveSize.cx >= 640U &&
        pinned_tgt->VideoSignalInfo.ActiveSize.cy >= 480U &&
        pinned_tgt->VideoSignalInfo.ActiveSize.cx <= HELIOS_MAX_DISPLAY_WIDTH &&
        pinned_tgt->VideoSignalInfo.ActiveSize.cy <= HELIOS_MAX_DISPLAY_HEIGHT) {
        st = AddSourceMode(
            new_set, new_if,
            pinned_tgt->VideoSignalInfo.ActiveSize.cx,
            pinned_tgt->VideoSignalInfo.ActiveSize.cy,
            NULL
        );
    } else {
        HELIOS_MODE_ENTRY modes[16];
        UINT32 count = BuildModeList(dev, modes, 16U);
        UINT32 i;
        st = STATUS_SUCCESS;
        for (i = 0; i < count; i++) {
            st = AddSourceMode(new_set, new_if, modes[i].width, modes[i].height, NULL);
            if (!NT_SUCCESS(st)) break;
        }
    }

    if (NT_SUCCESS(st)) {
        st = vidpn_if->pfnAssignSourceModeSet(hVidPn, src_id, new_set);
    } else {
        (VOID)vidpn_if->pfnReleaseSourceModeSet(hVidPn, new_set);
    }
    return st;
}

static NTSTATUS PopulateTargetModeSet(
    const HELIOS_VGA_DEVICE *dev,
    const DXGK_VIDPN_INTERFACE *vidpn_if,
    D3DKMDT_HVIDPN hVidPn,
    D3DDDI_VIDEO_PRESENT_TARGET_ID tgt_id,
    const D3DKMDT_VIDPN_SOURCE_MODE *pinned_src
)
{
    D3DKMDT_HVIDPNTARGETMODESET new_set = NULL;
    const DXGK_VIDPNTARGETMODESET_INTERFACE *new_if = NULL;
    NTSTATUS st;

    st = vidpn_if->pfnCreateNewTargetModeSet(hVidPn, tgt_id, &new_set, &new_if);
    if (!NT_SUCCESS(st)) return st;

    if (pinned_src && pinned_src->Type == D3DKMDT_RMT_GRAPHICS &&
        pinned_src->Format.Graphics.PrimSurfSize.cx >= 640U &&
        pinned_src->Format.Graphics.PrimSurfSize.cy >= 480U &&
        pinned_src->Format.Graphics.PrimSurfSize.cx <= HELIOS_MAX_DISPLAY_WIDTH &&
        pinned_src->Format.Graphics.PrimSurfSize.cy <= HELIOS_MAX_DISPLAY_HEIGHT) {
        st = AddTargetMode(
            dev, new_set, new_if,
            pinned_src->Format.Graphics.PrimSurfSize.cx,
            pinned_src->Format.Graphics.PrimSurfSize.cy,
            TRUE, NULL
        );
    } else {
        HELIOS_MODE_ENTRY modes[16];
        UINT32 count = BuildModeList(dev, modes, 16U);
        UINT32 i;
        st = STATUS_SUCCESS;
        for (i = 0; i < count; i++) {
            st = AddTargetMode(dev, new_set, new_if, modes[i].width, modes[i].height, i == 0, NULL);
            if (!NT_SUCCESS(st)) break;
        }
    }

    if (NT_SUCCESS(st)) {
        st = vidpn_if->pfnAssignTargetModeSet(hVidPn, tgt_id, new_set);
    } else {
        (VOID)vidpn_if->pfnReleaseTargetModeSet(hVidPn, new_set);
    }
    return st;
}

NTSTATUS APIENTRY HeliosDdiEnumVidPnCofuncModality(
    PVOID MiniportDeviceContext,
    const DXGKARG_ENUMVIDPNCOFUNCMODALITY *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    const DXGK_VIDPN_INTERFACE *vidpn_if = NULL;
    D3DKMDT_HVIDPNTOPOLOGY topo = NULL;
    const DXGK_VIDPNTOPOLOGY_INTERFACE *topo_if = NULL;
    const D3DKMDT_VIDPN_PRESENT_PATH *path = NULL;
    NTSTATUS st;

    if (!dev || !pArg || !pArg->hConstrainingVidPn) {
        return STATUS_INVALID_PARAMETER;
    }

    st = dev->dxgk.DxgkCbQueryVidPnInterface(
        pArg->hConstrainingVidPn, DXGK_VIDPN_INTERFACE_VERSION_V1, &vidpn_if);
    if (!NT_SUCCESS(st)) return st;

    st = vidpn_if->pfnGetTopology(pArg->hConstrainingVidPn, &topo, &topo_if);
    if (!NT_SUCCESS(st)) return st;

    st = topo_if->pfnAcquireFirstPathInfo(topo, &path);
    if (st == STATUS_GRAPHICS_DATASET_IS_EMPTY) {
        return STATUS_SUCCESS;
    }
    if (!NT_SUCCESS(st)) return st;

    while (path) {
        const D3DKMDT_VIDPN_PRESENT_PATH *next_path = NULL;
        D3DKMDT_HVIDPNSOURCEMODESET src_set = NULL;
        const DXGK_VIDPNSOURCEMODESET_INTERFACE *src_if = NULL;
        const D3DKMDT_VIDPN_SOURCE_MODE *pinned_src = NULL;
        D3DKMDT_HVIDPNTARGETMODESET tgt_set = NULL;
        const DXGK_VIDPNTARGETMODESET_INTERFACE *tgt_if = NULL;
        const D3DKMDT_VIDPN_TARGET_MODE *pinned_tgt = NULL;
        D3DDDI_VIDEO_PRESENT_SOURCE_ID sid = path->VidPnSourceId;
        D3DDDI_VIDEO_PRESENT_TARGET_ID tid = path->VidPnTargetId;
        BOOLEAN update_scaling;
        BOOLEAN update_rotation;

        /* Note: STATUS_GRAPHICS_MODE_NOT_PINNED (0x401E0307) has NT_SUCCESS==TRUE;
         * require exact STATUS_SUCCESS && non-NULL mode pointer. */
        if (NT_SUCCESS(vidpn_if->pfnAcquireSourceModeSet(pArg->hConstrainingVidPn, sid, &src_set, &src_if))) {
            if (src_if->pfnAcquirePinnedModeInfo(src_set, &pinned_src) != STATUS_SUCCESS) {
                pinned_src = NULL;
            }
        }
        if (NT_SUCCESS(vidpn_if->pfnAcquireTargetModeSet(pArg->hConstrainingVidPn, tid, &tgt_set, &tgt_if))) {
            if (tgt_if->pfnAcquirePinnedModeInfo(tgt_set, &pinned_tgt) != STATUS_SUCCESS) {
                pinned_tgt = NULL;
            }
        }

        if (!pinned_src &&
            !(pArg->EnumPivotType == D3DKMDT_EPT_VIDPNSOURCE && pArg->EnumPivot.VidPnSourceId == sid)) {
            if (src_set) {
                (VOID)vidpn_if->pfnReleaseSourceModeSet(pArg->hConstrainingVidPn, src_set);
                src_set = NULL;
            }
            st = PopulateSourceModeSet(dev, vidpn_if, pArg->hConstrainingVidPn, sid, pinned_tgt);
            if (!NT_SUCCESS(st)) {
                if (pinned_tgt && tgt_set) (VOID)tgt_if->pfnReleaseModeInfo(tgt_set, pinned_tgt);
                if (tgt_set) (VOID)vidpn_if->pfnReleaseTargetModeSet(pArg->hConstrainingVidPn, tgt_set);
                (VOID)topo_if->pfnReleasePathInfo(topo, path);
                return st;
            }
        }

        if (!pinned_tgt &&
            !(pArg->EnumPivotType == D3DKMDT_EPT_VIDPNTARGET && pArg->EnumPivot.VidPnTargetId == tid)) {
            if (tgt_set) {
                (VOID)vidpn_if->pfnReleaseTargetModeSet(pArg->hConstrainingVidPn, tgt_set);
                tgt_set = NULL;
            }
            st = PopulateTargetModeSet(dev, vidpn_if, pArg->hConstrainingVidPn, tid, pinned_src);
            if (!NT_SUCCESS(st)) {
                if (pinned_src && src_set) (VOID)src_if->pfnReleaseModeInfo(src_set, pinned_src);
                if (src_set) (VOID)vidpn_if->pfnReleaseSourceModeSet(pArg->hConstrainingVidPn, src_set);
                (VOID)topo_if->pfnReleasePathInfo(topo, path);
                return st;
            }
        }

        if (pinned_src && src_set) (VOID)src_if->pfnReleaseModeInfo(src_set, pinned_src);
        if (src_set) (VOID)vidpn_if->pfnReleaseSourceModeSet(pArg->hConstrainingVidPn, src_set);
        if (pinned_tgt && tgt_set) (VOID)tgt_if->pfnReleaseModeInfo(tgt_set, pinned_tgt);
        if (tgt_set) (VOID)vidpn_if->pfnReleaseTargetModeSet(pArg->hConstrainingVidPn, tgt_set);

        update_scaling = (path->ContentTransformation.Scaling == D3DKMDT_VPPS_UNPINNED) &&
            !(pArg->EnumPivotType == D3DKMDT_EPT_SCALING &&
              pArg->EnumPivot.VidPnSourceId == sid && pArg->EnumPivot.VidPnTargetId == tid);
        update_rotation = (path->ContentTransformation.Rotation == D3DKMDT_VPPR_UNPINNED) &&
            !(pArg->EnumPivotType == D3DKMDT_EPT_ROTATION &&
              pArg->EnumPivot.VidPnSourceId == sid && pArg->EnumPivot.VidPnTargetId == tid);

        if (update_scaling || update_rotation) {
            D3DKMDT_VIDPN_PRESENT_PATH upd = *path;
            if (update_scaling) {
                RtlZeroMemory(&upd.ContentTransformation.ScalingSupport,
                              sizeof(upd.ContentTransformation.ScalingSupport));
                upd.ContentTransformation.ScalingSupport.Identity = 1;
            }
            if (update_rotation) {
                RtlZeroMemory(&upd.ContentTransformation.RotationSupport,
                              sizeof(upd.ContentTransformation.RotationSupport));
                upd.ContentTransformation.RotationSupport.Identity = 1;
            }
            (VOID)topo_if->pfnUpdatePathSupportInfo(topo, &upd);
        }

        st = topo_if->pfnAcquireNextPathInfo(topo, path, &next_path);
        (VOID)topo_if->pfnReleasePathInfo(topo, path);
        if (st == STATUS_GRAPHICS_NO_MORE_ELEMENTS_IN_DATASET) {
            break;
        }
        if (!NT_SUCCESS(st)) return st;
        path = next_path;
    }

    return STATUS_SUCCESS;
}

NTSTATUS APIENTRY HeliosDdiSetVidPnSourceVisibility(
    PVOID MiniportDeviceContext,
    const DXGKARG_SETVIDPNSOURCEVISIBILITY *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    if (!dev || !pArg) {
        return STATUS_INVALID_PARAMETER;
    }
    dev->source_visible = pArg->Visible;
    if (!pArg->Visible && dev->gpu.fb_va && dev->gpu.fb_bytes > 0) {
        RtlZeroMemory(dev->gpu.fb_va, dev->gpu.fb_bytes);
        (VOID)VirtioGpuFlushRect(&dev->gpu, 0, 0, dev->gpu.fb_width, dev->gpu.fb_height, FALSE);
    }
    return STATUS_SUCCESS;
}

NTSTATUS APIENTRY HeliosDdiCommitVidPn(
    PVOID MiniportDeviceContext,
    const DXGKARG_COMMITVIDPN *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    const DXGK_VIDPN_INTERFACE *vidpn_if = NULL;
    D3DKMDT_HVIDPNSOURCEMODESET src_set = NULL;
    const DXGK_VIDPNSOURCEMODESET_INTERFACE *src_if = NULL;
    const D3DKMDT_VIDPN_SOURCE_MODE *pinned_src = NULL;
    UINT32 w = 0, h = 0;
    NTSTATUS st;

    if (!dev || !pArg) {
        return STATUS_INVALID_PARAMETER;
    }
    if (pArg->Flags.PathPoweredOff || !pArg->hFunctionalVidPn) {
        return VirtioGpuDisableScanout(&dev->gpu);
    }

    st = dev->dxgk.DxgkCbQueryVidPnInterface(
        pArg->hFunctionalVidPn, DXGK_VIDPN_INTERFACE_VERSION_V1, &vidpn_if);
    if (!NT_SUCCESS(st)) return st;

    st = vidpn_if->pfnAcquireSourceModeSet(pArg->hFunctionalVidPn, 0, &src_set, &src_if);
    if (!NT_SUCCESS(st)) {
        return VirtioGpuDisableScanout(&dev->gpu);
    }

    st = src_if->pfnAcquirePinnedModeInfo(src_set, &pinned_src);
    if (st == STATUS_SUCCESS && pinned_src && pinned_src->Type == D3DKMDT_RMT_GRAPHICS) {
        w = pinned_src->Format.Graphics.PrimSurfSize.cx;
        h = pinned_src->Format.Graphics.PrimSurfSize.cy;
        (VOID)src_if->pfnReleaseModeInfo(src_set, pinned_src);
    }
    (VOID)vidpn_if->pfnReleaseSourceModeSet(pArg->hFunctionalVidPn, src_set);

    if (w < 64U || h < 64U) {
        return VirtioGpuDisableScanout(&dev->gpu);
    }

    return VirtioGpuSetFramebuffer(&dev->gpu, w, h);
}

NTSTATUS APIENTRY HeliosDdiUpdateActiveVidPnPresentPath(
    PVOID MiniportDeviceContext,
    const DXGKARG_UPDATEACTIVEVIDPNPRESENTPATH *pArg
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    UNREFERENCED_PARAMETER(pArg);
    return STATUS_SUCCESS;
}

NTSTATUS APIENTRY HeliosDdiRecommendMonitorModes(
    PVOID MiniportDeviceContext,
    const DXGKARG_RECOMMENDMONITORMODES *pArg
)
{
    HELIOS_VGA_DEVICE *dev = (HELIOS_VGA_DEVICE *)MiniportDeviceContext;
    HELIOS_MODE_ENTRY modes[16];
    UINT32 count;
    UINT32 i;

    if (!dev || !pArg || !pArg->pMonitorSourceModeSetInterface) {
        return STATUS_INVALID_PARAMETER;
    }

    count = BuildModeList(dev, modes, 16U);
    for (i = 0; i < count; i++) {
        D3DKMDT_MONITOR_SOURCE_MODE *mode = NULL;
        NTSTATUS st = pArg->pMonitorSourceModeSetInterface->pfnCreateNewModeInfo(
            pArg->hMonitorSourceModeSet, &mode);
        if (!NT_SUCCESS(st) || !mode) {
            return NT_SUCCESS(st) ? STATUS_INSUFFICIENT_RESOURCES : st;
        }
        FillVideoSignalInfo(dev, modes[i].width, modes[i].height, &mode->VideoSignalInfo);
        mode->ColorBasis = D3DKMDT_CB_SRGB;
        mode->ColorCoeffDynamicRanges.FirstChannel  = 8;
        mode->ColorCoeffDynamicRanges.SecondChannel = 8;
        mode->ColorCoeffDynamicRanges.ThirdChannel  = 8;
        mode->ColorCoeffDynamicRanges.FourthChannel = 0;
        mode->Origin     = D3DKMDT_MCO_DRIVER;
        mode->Preference = (i == 0) ? D3DKMDT_MP_PREFERRED : D3DKMDT_MP_NOTPREFERRED;

        st = pArg->pMonitorSourceModeSetInterface->pfnAddMode(pArg->hMonitorSourceModeSet, mode);
        if (!NT_SUCCESS(st)) {
            (VOID)pArg->pMonitorSourceModeSetInterface->pfnReleaseModeInfo(
                pArg->hMonitorSourceModeSet, mode);
        }
    }
    return STATUS_SUCCESS;
}

NTSTATUS APIENTRY HeliosDdiQueryVidPnHWCapability(
    PVOID MiniportDeviceContext,
    DXGKARG_QUERYVIDPNHWCAPABILITY *pArg
)
{
    UNREFERENCED_PARAMETER(MiniportDeviceContext);
    if (!pArg) {
        return STATUS_INVALID_PARAMETER;
    }
    RtlZeroMemory(&pArg->VidPnHWCaps, sizeof(pArg->VidPnHWCaps));
    return STATUS_SUCCESS;
}
