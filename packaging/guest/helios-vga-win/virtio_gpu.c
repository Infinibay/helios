/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * virtio_gpu.c — VirtIO-GPU 2D protocol implementation, NonPagedPoolNx scatter-gather
 * backing attachment, dirty-rect host flush, and EDID DTD timing extraction.
 */

#include "virtio_gpu.h"

#define HELIOS_GPU_POOL_TAG 0x50474C48UL /* 'HLGP' */

static NTSTATUS GpuSendSimpleCmd(
    VIRTIO_GPU_DEV *gpu,
    const VOID *cmd,
    UINT32 cmd_len,
    VOID *resp,
    UINT32 resp_len,
    BOOLEAN poll_only
)
{
    VIRTIO_SG_ENTRY sg[2];
    NTSTATUS status;

    if (cmd_len > 4096U || resp_len > 4096U) {
        return STATUS_BUFFER_OVERFLOW;
    }

    RtlCopyMemory(gpu->cmd_va, cmd, cmd_len);
    RtlZeroMemory(gpu->resp_va, resp_len);

    sg[0].phys_addr       = (UINT64)gpu->cmd_pa.QuadPart;
    sg[0].length          = cmd_len;
    sg[0].device_writable = FALSE;

    sg[1].phys_addr       = (UINT64)gpu->resp_pa.QuadPart;
    sg[1].length          = resp_len;
    sg[1].device_writable = TRUE;

    status = VirtioQueueSubmitSync(&gpu->pci, &gpu->pci.controlq, sg, 2, poll_only);
    if (!NT_SUCCESS(status)) {
        return status;
    }
    if (resp && resp_len > 0) {
        RtlCopyMemory(resp, gpu->resp_va, resp_len);
    }
    return STATUS_SUCCESS;
}

static VOID ParseEdidPreferredDtd(const UINT8 *edid, UINT32 size, HELIOS_EDID_TIMING *out)
{
    const UINT8 *dtd;
    UINT32 pclk_10khz;
    UINT32 h_active, h_blank, v_active, v_blank;
    UINT64 pclk_hz, total_pixels, hz;

    RtlZeroMemory(out, sizeof(*out));
    if (!edid || size < 128U) {
        return;
    }
    /* Verify standard EDID 1.x magic header 00 FF FF FF FF FF FF 00 */
    if (edid[0] != 0x00 || edid[1] != 0xFF || edid[2] != 0xFF || edid[3] != 0xFF ||
        edid[4] != 0xFF || edid[5] != 0xFF || edid[6] != 0xFF || edid[7] != 0x00) {
        return;
    }

    dtd = edid + 54;
    pclk_10khz = (UINT32)dtd[0] | ((UINT32)dtd[1] << 8);
    if (pclk_10khz == 0) {
        return;
    }

    h_active = (UINT32)dtd[2] | (((UINT32)(dtd[4] >> 4)) << 8);
    h_blank  = (UINT32)dtd[3] | (((UINT32)(dtd[4] & 0x0F)) << 8);
    v_active = (UINT32)dtd[5] | (((UINT32)(dtd[7] >> 4)) << 8);
    v_blank  = (UINT32)dtd[6] | (((UINT32)(dtd[7] & 0x0F)) << 8);

    if (h_active < 640U || v_active < 480U ||
        h_active > HELIOS_MAX_DISPLAY_WIDTH || v_active > HELIOS_MAX_DISPLAY_HEIGHT) {
        return;
    }

    pclk_hz = (UINT64)pclk_10khz * 10000ULL;
    total_pixels = (UINT64)(h_active + h_blank) * (UINT64)(v_active + v_blank);
    if (total_pixels == 0) {
        return;
    }

    hz = (pclk_hz + (total_pixels / 2ULL)) / total_pixels;
    if (hz < 50ULL || hz > 240ULL) {
        hz = 60ULL;
    }

    out->width          = h_active;
    out->height         = v_active;
    out->h_total        = h_active + h_blank;
    out->v_total        = v_active + v_blank;
    out->refresh_hz     = (UINT32)hz;
    out->pixel_clock_hz = pclk_hz;
    out->valid          = TRUE;
}

static VOID QueryEdidFromHost(VIRTIO_GPU_DEV *gpu)
{
    VIRTIO_GPU_GET_EDID cmd;
    VIRTIO_GPU_RESP_EDID *resp;
    NTSTATUS status;

    if ((gpu->pci.negotiated_features & VIRTIO_GPU_F_EDID) == 0) {
        return;
    }

    resp = (VIRTIO_GPU_RESP_EDID *)ExAllocatePoolWithTag(
        NonPagedPoolNx, sizeof(VIRTIO_GPU_RESP_EDID), HELIOS_GPU_POOL_TAG);
    if (!resp) {
        return;
    }

    RtlZeroMemory(&cmd, sizeof(cmd));
    cmd.hdr.type = VIRTIO_GPU_CMD_GET_EDID;
    cmd.scanout  = 0;

    status = GpuSendSimpleCmd(gpu, &cmd, sizeof(cmd), resp, sizeof(*resp), FALSE);
    if (NT_SUCCESS(status) && resp->hdr.type == VIRTIO_GPU_RESP_OK_EDID && resp->size >= 128U) {
        UINT32 copy_sz = resp->size <= HELIOS_EDID_MAX_BYTES ? resp->size : HELIOS_EDID_MAX_BYTES;
        RtlCopyMemory(gpu->edid_data, resp->edid, copy_sz);
        gpu->edid_size = copy_sz;
        ParseEdidPreferredDtd(gpu->edid_data, gpu->edid_size, &gpu->edid_timing);
        DbgPrint("helios_vga: QEMU EDID retrieved (%u bytes, DTD valid=%u %ux%u@%uHz)\n",
                 (unsigned)gpu->edid_size,
                 (unsigned)gpu->edid_timing.valid,
                 (unsigned)gpu->edid_timing.width,
                 (unsigned)gpu->edid_timing.height,
                 (unsigned)gpu->edid_timing.refresh_hz);
    }

    ExFreePoolWithTag(resp, HELIOS_GPU_POOL_TAG);
}

NTSTATUS VirtioGpuRefreshDisplayInfo(VIRTIO_GPU_DEV *gpu)
{
    VIRTIO_GPU_CTRL_HDR cmd;
    VIRTIO_GPU_RESP_DISPLAY_INFO resp;
    NTSTATUS status;

    RtlZeroMemory(&cmd, sizeof(cmd));
    cmd.type = VIRTIO_GPU_CMD_GET_DISPLAY_INFO;

    status = GpuSendSimpleCmd(gpu, &cmd, sizeof(cmd), &resp, sizeof(resp), FALSE);
    if (!NT_SUCCESS(status)) {
        return status;
    }
    if (resp.hdr.type != VIRTIO_GPU_RESP_OK_DISPLAY_INFO) {
        return STATUS_UNSUCCESSFUL;
    }

    if (resp.pmodes[0].enabled &&
        resp.pmodes[0].r.width >= 640U && resp.pmodes[0].r.height >= 480U &&
        resp.pmodes[0].r.width <= HELIOS_MAX_DISPLAY_WIDTH &&
        resp.pmodes[0].r.height <= HELIOS_MAX_DISPLAY_HEIGHT) {
        gpu->preferred_width  = resp.pmodes[0].r.width;
        gpu->preferred_height = resp.pmodes[0].r.height;
    } else if (gpu->edid_timing.valid) {
        gpu->preferred_width  = gpu->edid_timing.width;
        gpu->preferred_height = gpu->edid_timing.height;
    } else {
        gpu->preferred_width  = 1920U;
        gpu->preferred_height = 1080U;
    }

    gpu->preferred_refresh_hz = 60U;

    DbgPrint("helios_vga: display info preferred=%ux%u@%uHz\n",
             (unsigned)gpu->preferred_width,
             (unsigned)gpu->preferred_height,
             (unsigned)gpu->preferred_refresh_hz);
    return STATUS_SUCCESS;
}

static VOID DestroyGpuResource(VIRTIO_GPU_DEV *gpu, UINT32 res_id, UINT8 *fb_va)
{
    VIRTIO_GPU_CTRL_HDR resp;

    if (res_id != 0) {
        VIRTIO_GPU_RESOURCE_DETACH_BACKING detach;
        VIRTIO_GPU_RESOURCE_UNREF unref;

        RtlZeroMemory(&detach, sizeof(detach));
        detach.hdr.type    = VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING;
        detach.resource_id = res_id;
        (VOID)GpuSendSimpleCmd(gpu, &detach, sizeof(detach), &resp, sizeof(resp), FALSE);

        RtlZeroMemory(&unref, sizeof(unref));
        unref.hdr.type    = VIRTIO_GPU_CMD_RESOURCE_UNREF;
        unref.resource_id = res_id;
        (VOID)GpuSendSimpleCmd(gpu, &unref, sizeof(unref), &resp, sizeof(resp), FALSE);
    }

    if (fb_va) {
        ExFreePoolWithTag(fb_va, HELIOS_GPU_POOL_TAG);
    }
}

NTSTATUS VirtioGpuInit(
    VIRTIO_GPU_DEV *gpu,
    DXGKRNL_INTERFACE *dxgk,
    const CM_RESOURCE_LIST *translated_res
)
{
    NTSTATUS status;
    PHYSICAL_ADDRESS max_pa;

    RtlZeroMemory(gpu, sizeof(*gpu));
    gpu->next_resource_id     = 1;
    gpu->preferred_width      = 1920U;
    gpu->preferred_height     = 1080U;
    gpu->preferred_refresh_hz = 60U;

    status = VirtioPciInit(&gpu->pci, dxgk, translated_res, VIRTIO_F_VERSION_1 | VIRTIO_GPU_F_EDID);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    max_pa.QuadPart = -1LL;
    gpu->cmd_va  = MmAllocateContiguousMemory(4096U, max_pa);
    gpu->resp_va = MmAllocateContiguousMemory(4096U, max_pa);
    if (!gpu->cmd_va || !gpu->resp_va) {
        VirtioGpuCleanup(gpu);
        return STATUS_INSUFFICIENT_RESOURCES;
    }
    RtlZeroMemory(gpu->cmd_va, 4096U);
    RtlZeroMemory(gpu->resp_va, 4096U);
    gpu->cmd_pa  = MmGetPhysicalAddress(gpu->cmd_va);
    gpu->resp_pa = MmGetPhysicalAddress(gpu->resp_va);

    QueryEdidFromHost(gpu);
    (VOID)VirtioGpuRefreshDisplayInfo(gpu);
    return STATUS_SUCCESS;
}

VOID VirtioGpuCleanup(VIRTIO_GPU_DEV *gpu)
{
    if (!gpu) {
        return;
    }

    if (gpu->active_resource_id != 0) {
        (VOID)VirtioGpuDisableScanout(gpu);
        DestroyGpuResource(gpu, gpu->active_resource_id, gpu->fb_va);
        gpu->active_resource_id = 0;
        gpu->fb_va     = NULL;
        gpu->fb_bytes  = 0;
        gpu->fb_width  = 0;
        gpu->fb_height = 0;
        gpu->fb_stride = 0;
    } else if (gpu->fb_va) {
        ExFreePoolWithTag(gpu->fb_va, HELIOS_GPU_POOL_TAG);
        gpu->fb_va = NULL;
    }

    VirtioPciCleanup(&gpu->pci);

    if (gpu->cmd_va) {
        MmFreeContiguousMemory(gpu->cmd_va);
        gpu->cmd_va = NULL;
    }
    if (gpu->resp_va) {
        MmFreeContiguousMemory(gpu->resp_va);
        gpu->resp_va = NULL;
    }
}

NTSTATUS VirtioGpuDisableScanout(VIRTIO_GPU_DEV *gpu)
{
    VIRTIO_GPU_SET_SCANOUT cmd;
    VIRTIO_GPU_CTRL_HDR resp;

    if (!gpu || !gpu->cmd_va || !gpu->pci.controlq.initialized) {
        return STATUS_SUCCESS;
    }

    RtlZeroMemory(&cmd, sizeof(cmd));
    cmd.hdr.type    = VIRTIO_GPU_CMD_SET_SCANOUT;
    cmd.scanout_id  = 0;
    cmd.resource_id = 0;
    return GpuSendSimpleCmd(gpu, &cmd, sizeof(cmd), &resp, sizeof(resp), FALSE);
}

NTSTATUS VirtioGpuSetFramebuffer(
    VIRTIO_GPU_DEV *gpu,
    UINT32 width,
    UINT32 height
)
{
    SIZE_T fb_bytes;
    UINT8 *new_fb;
    UINT32 new_res_id;
    SIZE_T max_pages;
    SIZE_T sg_buf_bytes;
    VIRTIO_GPU_MEM_ENTRY *entries = NULL;
    PHYSICAL_ADDRESS entries_pa;
    PHYSICAL_ADDRESS max_pa;
    UINT32 nr_entries = 0;
    SIZE_T off;
    VIRTIO_GPU_RESOURCE_CREATE_2D create_cmd;
    VIRTIO_GPU_RESOURCE_ATTACH_BACKING attach_cmd;
    VIRTIO_GPU_SET_SCANOUT scanout_cmd;
    VIRTIO_GPU_CTRL_HDR resp;
    VIRTIO_SG_ENTRY sg[3];
    NTSTATUS status;
    UINT32 old_res_id;
    UINT8 *old_fb;

    if (!gpu || width < 64U || height < 64U ||
        width > HELIOS_MAX_DISPLAY_WIDTH || height > HELIOS_MAX_DISPLAY_HEIGHT) {
        return STATUS_INVALID_PARAMETER;
    }

    /* Fast no-op if already configured at exact resolution. */
    if (gpu->active_resource_id != 0 && gpu->fb_va != NULL &&
        gpu->fb_width == width && gpu->fb_height == height) {
        return STATUS_SUCCESS;
    }

    fb_bytes = (SIZE_T)width * (SIZE_T)height * 4U;
    new_fb = (UINT8 *)ExAllocatePoolWithTag(NonPagedPoolNx, fb_bytes, HELIOS_GPU_POOL_TAG);
    if (!new_fb) {
        return STATUS_INSUFFICIENT_RESOURCES;
    }
    RtlZeroMemory(new_fb, fb_bytes);

    /* Pass 1: count physically-coalesced runs before allocating contiguous SG table. */
    {
        UINT64 prev_end = 0;
        UINT32 prev_len = 0;
        UINT32 run_count = 0;
        off = 0;
        while (off < fb_bytes) {
            UINT8 *va = new_fb + off;
            ULONG page_off = (ULONG)((ULONG_PTR)va & (PAGE_SIZE - 1U));
            SIZE_T chunk = PAGE_SIZE - page_off;
            UINT64 pa;

            if (chunk > fb_bytes - off) {
                chunk = fb_bytes - off;
            }
            pa = (UINT64)MmGetPhysicalAddress(va).QuadPart;
            if (run_count > 0 && prev_end == pa && prev_len <= 0xF0000000U) {
                prev_end += (UINT64)chunk;
                prev_len += (UINT32)chunk;
            } else {
                prev_end = pa + (UINT64)chunk;
                prev_len = (UINT32)chunk;
                run_count++;
            }
            off += chunk;
        }
        max_pages = run_count > 0 ? (SIZE_T)run_count : 1U;
    }

    sg_buf_bytes = max_pages * sizeof(VIRTIO_GPU_MEM_ENTRY);
    max_pa.QuadPart = -1LL;
    entries = (VIRTIO_GPU_MEM_ENTRY *)MmAllocateContiguousMemory(sg_buf_bytes, max_pa);
    if (!entries) {
        ExFreePoolWithTag(new_fb, HELIOS_GPU_POOL_TAG);
        return STATUS_INSUFFICIENT_RESOURCES;
    }
    entries_pa = MmGetPhysicalAddress(entries);

    /* Pass 2: populate coalesced VIRTIO_GPU_MEM_ENTRY array. */
    off = 0;
    while (off < fb_bytes) {
        UINT8 *va = new_fb + off;
        ULONG page_off = (ULONG)((ULONG_PTR)va & (PAGE_SIZE - 1U));
        SIZE_T chunk = PAGE_SIZE - page_off;
        UINT64 pa;

        if (chunk > fb_bytes - off) {
            chunk = fb_bytes - off;
        }
        pa = (UINT64)MmGetPhysicalAddress(va).QuadPart;

        if (nr_entries > 0 &&
            entries[nr_entries - 1].addr + entries[nr_entries - 1].length == pa &&
            entries[nr_entries - 1].length <= 0xF0000000U) {
            entries[nr_entries - 1].length += (UINT32)chunk;
        } else {
            entries[nr_entries].addr    = pa;
            entries[nr_entries].length  = (UINT32)chunk;
            entries[nr_entries].padding = 0;
            nr_entries++;
        }
        off += chunk;
    }

    new_res_id = gpu->next_resource_id++;
    if (new_res_id == 0) {
        new_res_id = gpu->next_resource_id++;
    }

    /* 1. RESOURCE_CREATE_2D (B8G8R8X8 matches Windows WDDM X8R8G8B8 byte-for-byte!) */
    RtlZeroMemory(&create_cmd, sizeof(create_cmd));
    create_cmd.hdr.type    = VIRTIO_GPU_CMD_RESOURCE_CREATE_2D;
    create_cmd.resource_id = new_res_id;
    create_cmd.format      = VIRTIO_GPU_FORMAT_B8G8R8X8_UNORM;
    create_cmd.width       = width;
    create_cmd.height      = height;

    status = GpuSendSimpleCmd(gpu, &create_cmd, sizeof(create_cmd), &resp, sizeof(resp), FALSE);
    if (!NT_SUCCESS(status) || resp.type != VIRTIO_GPU_RESP_OK_NODATA) {
        MmFreeContiguousMemory(entries);
        ExFreePoolWithTag(new_fb, HELIOS_GPU_POOL_TAG);
        return NT_SUCCESS(status) ? STATUS_UNSUCCESSFUL : status;
    }

    /* 2. RESOURCE_ATTACH_BACKING (2 device-readable SG descriptors + 1 device-writable resp) */
    RtlZeroMemory(&attach_cmd, sizeof(attach_cmd));
    attach_cmd.hdr.type    = VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING;
    attach_cmd.resource_id = new_res_id;
    attach_cmd.nr_entries  = nr_entries;

    RtlCopyMemory(gpu->cmd_va, &attach_cmd, sizeof(attach_cmd));
    RtlZeroMemory(gpu->resp_va, sizeof(resp));

    sg[0].phys_addr       = (UINT64)gpu->cmd_pa.QuadPart;
    sg[0].length          = sizeof(attach_cmd);
    sg[0].device_writable = FALSE;
    sg[1].phys_addr       = (UINT64)entries_pa.QuadPart;
    sg[1].length          = nr_entries * (UINT32)sizeof(VIRTIO_GPU_MEM_ENTRY);
    sg[1].device_writable = FALSE;
    sg[2].phys_addr       = (UINT64)gpu->resp_pa.QuadPart;
    sg[2].length          = sizeof(resp);
    sg[2].device_writable = TRUE;

    status = VirtioQueueSubmitSync(&gpu->pci, &gpu->pci.controlq, sg, 3, FALSE);
    RtlCopyMemory(&resp, gpu->resp_va, sizeof(resp));
    MmFreeContiguousMemory(entries);

    if (!NT_SUCCESS(status) || resp.type != VIRTIO_GPU_RESP_OK_NODATA) {
        DestroyGpuResource(gpu, new_res_id, new_fb);
        return NT_SUCCESS(status) ? STATUS_UNSUCCESSFUL : status;
    }

    /* 3. SET_SCANOUT (switch QEMU scanout 0 atomically before freeing old backing!) */
    RtlZeroMemory(&scanout_cmd, sizeof(scanout_cmd));
    scanout_cmd.hdr.type    = VIRTIO_GPU_CMD_SET_SCANOUT;
    scanout_cmd.r.x         = 0;
    scanout_cmd.r.y         = 0;
    scanout_cmd.r.width     = width;
    scanout_cmd.r.height    = height;
    scanout_cmd.scanout_id  = 0;
    scanout_cmd.resource_id = new_res_id;

    status = GpuSendSimpleCmd(gpu, &scanout_cmd, sizeof(scanout_cmd), &resp, sizeof(resp), FALSE);
    if (!NT_SUCCESS(status) || resp.type != VIRTIO_GPU_RESP_OK_NODATA) {
        DestroyGpuResource(gpu, new_res_id, new_fb);
        return NT_SUCCESS(status) ? STATUS_UNSUCCESSFUL : status;
    }

    old_res_id = gpu->active_resource_id;
    old_fb     = gpu->fb_va;

    gpu->active_resource_id = new_res_id;
    gpu->fb_va              = new_fb;
    gpu->fb_bytes           = fb_bytes;
    gpu->fb_width           = width;
    gpu->fb_height          = height;
    gpu->fb_stride          = width * 4U;

    if (old_res_id != 0 || old_fb != NULL) {
        DestroyGpuResource(gpu, old_res_id, old_fb);
    }

    DbgPrint("helios_vga: scanout 0 active (%ux%u, res_id=%u, sg_entries=%u)\n",
             (unsigned)width, (unsigned)height, (unsigned)new_res_id, (unsigned)nr_entries);
    return STATUS_SUCCESS;
}

NTSTATUS VirtioGpuFlushRect(
    VIRTIO_GPU_DEV *gpu,
    UINT32 x,
    UINT32 y,
    UINT32 w,
    UINT32 h,
    BOOLEAN poll_only
)
{
    VIRTIO_GPU_TRANSFER_TO_HOST_2D xfer;
    VIRTIO_GPU_RESOURCE_FLUSH flush;
    VIRTIO_GPU_CTRL_HDR resp;
    NTSTATUS status;

    if (!gpu || gpu->active_resource_id == 0 || !gpu->fb_va) {
        return STATUS_SUCCESS;
    }
    if (x >= gpu->fb_width || y >= gpu->fb_height || w == 0 || h == 0) {
        return STATUS_SUCCESS;
    }
    if (x + w > gpu->fb_width)  w = gpu->fb_width - x;
    if (y + h > gpu->fb_height) h = gpu->fb_height - y;

    RtlZeroMemory(&xfer, sizeof(xfer));
    xfer.hdr.type    = VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D;
    xfer.r.x         = x;
    xfer.r.y         = y;
    xfer.r.width     = w;
    xfer.r.height    = h;
    xfer.offset      = (UINT64)y * (UINT64)gpu->fb_stride + (UINT64)x * 4ULL;
    xfer.resource_id = gpu->active_resource_id;

    status = GpuSendSimpleCmd(gpu, &xfer, sizeof(xfer), &resp, sizeof(resp), poll_only);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    RtlZeroMemory(&flush, sizeof(flush));
    flush.hdr.type    = VIRTIO_GPU_CMD_RESOURCE_FLUSH;
    flush.r.x         = x;
    flush.r.y         = y;
    flush.r.width     = w;
    flush.r.height    = h;
    flush.resource_id = gpu->active_resource_id;

    return GpuSendSimpleCmd(gpu, &flush, sizeof(flush), &resp, sizeof(resp), poll_only);
}
