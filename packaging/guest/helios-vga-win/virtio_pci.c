/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * virtio_pci.c — VirtIO 1.0 Modern PCI transport + split virtqueue implementation
 * for Infinibay Helios Windows x64 display driver.
 */

#include "virtio_pci.h"

#define HELIOS_VGA_POOL_TAG 0x47564C48UL /* 'HLVG' */

#ifndef CM_RESOURCE_MEMORY_LARGE_40
#define CM_RESOURCE_MEMORY_LARGE_40 0x0200
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE_48
#define CM_RESOURCE_MEMORY_LARGE_48 0x0400
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE_64
#define CM_RESOURCE_MEMORY_LARGE_64 0x0800
#endif

static ULONGLONG DecodeCmMemLength(const CM_PARTIAL_RESOURCE_DESCRIPTOR *d)
{
    ULONGLONG len = (ULONGLONG)d->u.Memory.Length;
    if (d->Type == CmResourceTypeMemory) {
        return len;
    }
    if (d->Type == CmResourceTypeMemoryLarge) {
        if (d->Flags & CM_RESOURCE_MEMORY_LARGE_40) return len << 8;
        if (d->Flags & CM_RESOURCE_MEMORY_LARGE_48) return len << 16;
        if (d->Flags & CM_RESOURCE_MEMORY_LARGE_64) return len << 32;
        return len;
    }
    return 0;
}

static NTSTATUS ReadPciConfig(
    DXGKRNL_INTERFACE *dxgk,
    ULONG offset,
    PVOID buf,
    ULONG len
)
{
    ULONG bytes_read = 0;
    NTSTATUS st = dxgk->DxgkCbReadDeviceSpace(
        dxgk->DeviceHandle,
        DXGK_WHICHSPACE_CONFIG,
        buf,
        offset,
        len,
        &bytes_read
    );
    if (!NT_SUCCESS(st) || bytes_read != len) {
        return NT_SUCCESS(st) ? STATUS_DEVICE_CONFIGURATION_ERROR : st;
    }
    return STATUS_SUCCESS;
}

static NTSTATUS DiscoverPciBars(
    VIRTIO_PCI_DEV *vdev,
    const CM_RESOURCE_LIST *res_list
)
{
    UINT32 raw_bars[6];
    PHYSICAL_ADDRESS cm_starts[16];
    ULONGLONG cm_lens[16];
    ULONG cm_count = 0;
    ULONG i;

    RtlZeroMemory(raw_bars, sizeof(raw_bars));
    if (!NT_SUCCESS(ReadPciConfig(vdev->dxgk, 0x10, raw_bars, sizeof(raw_bars)))) {
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }

    if (res_list && res_list->Count > 0) {
        const CM_FULL_RESOURCE_DESCRIPTOR *full = &res_list->List[0];
        for (i = 0; i < full->PartialResourceList.Count && cm_count < 16; i++) {
            const CM_PARTIAL_RESOURCE_DESCRIPTOR *d =
                &full->PartialResourceList.PartialDescriptors[i];
            if (d->Type == CmResourceTypeMemory || d->Type == CmResourceTypeMemoryLarge) {
                ULONGLONG len = DecodeCmMemLength(d);
                if (len > 0) {
                    cm_starts[cm_count] = d->u.Memory.Start;
                    cm_lens[cm_count] = len;
                    cm_count++;
                }
            }
        }
    }

    /* Walk PCI BAR0..BAR5; match each active memory BAR against TranslatedResourceList. */
    {
        ULONG mem_ordinal = 0;
        for (i = 0; i < 6; i++) {
            UINT32 lo = raw_bars[i];
            BOOLEAN is_io = (lo & 1U) != 0;
            BOOLEAN is_64 = (!is_io) && ((lo & 0x6U) == 0x4U);
            ULONGLONG addr = 0;

            if (is_io) {
                continue;
            }
            if (is_64 && (i + 1) < 6) {
                addr = ((ULONGLONG)raw_bars[i + 1] << 32) | (ULONGLONG)(lo & ~0xFULL);
            } else {
                addr = (ULONGLONG)(lo & ~0xFULL);
            }

            if (addr != 0) {
                ULONG j;
                BOOLEAN matched = FALSE;
                for (j = 0; j < cm_count; j++) {
                    if ((ULONGLONG)cm_starts[j].QuadPart == addr) {
                        vdev->bars[i].phys = cm_starts[j];
                        vdev->bars[i].length = cm_lens[j];
                        matched = TRUE;
                        break;
                    }
                }
                if (!matched && mem_ordinal < cm_count) {
                    vdev->bars[i].phys = cm_starts[mem_ordinal];
                    vdev->bars[i].length = cm_lens[mem_ordinal];
                }
                mem_ordinal++;
            }

            if (is_64) {
                i++; /* Skip upper 32-bit half of 64-bit BAR */
            }
        }
    }

    return STATUS_SUCCESS;
}

static volatile UINT8 *MapBarRegion(VIRTIO_PCI_DEV *vdev, UINT8 bar_idx, UINT32 offset, UINT32 len)
{
    VIRTIO_PCI_BAR *bar;

    if (bar_idx >= 6) {
        return NULL;
    }
    bar = &vdev->bars[bar_idx];
    if (bar->phys.QuadPart == 0 || bar->length == 0) {
        return NULL;
    }
    if ((ULONGLONG)offset + (ULONGLONG)len > bar->length) {
        return NULL;
    }
    if (!bar->mapped) {
        bar->va = MmMapIoSpace(bar->phys, (SIZE_T)bar->length, MmNonCached);
        if (!bar->va) {
            return NULL;
        }
        bar->mapped = TRUE;
    }
    return (volatile UINT8 *)bar->va + offset;
}

static NTSTATUS ParseVirtioCapabilities(VIRTIO_PCI_DEV *vdev)
{
    UINT16 pci_status = 0;
    UINT8 cap_ptr = 0;
    ULONG guard = 0;

    if (!NT_SUCCESS(ReadPciConfig(vdev->dxgk, 0x06, &pci_status, sizeof(pci_status)))) {
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }
    if ((pci_status & 0x0010U) == 0) {
        DbgPrint("helios_vga: PCI device lacks capability list\n");
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }
    if (!NT_SUCCESS(ReadPciConfig(vdev->dxgk, 0x34, &cap_ptr, sizeof(cap_ptr)))) {
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }

    cap_ptr &= 0xFCU;
    while (cap_ptr >= 0x40U && guard < 64U) {
        UINT8 cap_hdr[16];
        guard++;
        if (!NT_SUCCESS(ReadPciConfig(vdev->dxgk, cap_ptr, cap_hdr, sizeof(cap_hdr)))) {
            break;
        }
        if (cap_hdr[0] == 0x09U && cap_hdr[2] >= 16U) {
            UINT8 cfg_type = cap_hdr[3];
            UINT8 bar = cap_hdr[4];
            UINT32 offset = *(const UINT32 *)(cap_hdr + 8);
            UINT32 length = *(const UINT32 *)(cap_hdr + 12);

            switch (cfg_type) {
            case VIRTIO_PCI_CAP_COMMON_CFG:
                if (!vdev->common_cfg && length >= sizeof(VIRTIO_PCI_COMMON_CFG)) {
                    vdev->common_cfg = (volatile VIRTIO_PCI_COMMON_CFG *)
                        MapBarRegion(vdev, bar, offset, length);
                }
                break;
            case VIRTIO_PCI_CAP_NOTIFY_CFG:
                if (!vdev->notify_base && cap_hdr[2] >= 20U) {
                    UINT32 mul = 0;
                    if (NT_SUCCESS(ReadPciConfig(vdev->dxgk, (ULONG)cap_ptr + 16U, &mul, sizeof(mul)))) {
                        vdev->notify_base = MapBarRegion(vdev, bar, offset, length);
                        vdev->notify_len = length;
                        vdev->notify_off_mul = mul;
                    }
                }
                break;
            case VIRTIO_PCI_CAP_ISR_CFG:
                if (!vdev->isr_cfg && length >= 1U) {
                    vdev->isr_cfg = MapBarRegion(vdev, bar, offset, length);
                }
                break;
            case VIRTIO_PCI_CAP_DEVICE_CFG:
                if (!vdev->device_cfg && length >= 16U) {
                    vdev->device_cfg = MapBarRegion(vdev, bar, offset, length);
                    vdev->device_cfg_len = length;
                }
                break;
            default:
                break;
            }
        }
        cap_ptr = (UINT8)(cap_hdr[1] & 0xFCU);
    }

    if (!vdev->common_cfg || !vdev->notify_base || !vdev->isr_cfg) {
        DbgPrint("helios_vga: missing VirtIO 1.0 PCI caps (common=%p notify=%p isr=%p)\n",
                 (PVOID)vdev->common_cfg, (PVOID)vdev->notify_base, (PVOID)vdev->isr_cfg);
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }

    return STATUS_SUCCESS;
}

static NTSTATUS SetupVirtQueue(VIRTIO_PCI_DEV *vdev, VIRTIO_QUEUE *q, UINT16 q_index)
{
    volatile VIRTIO_PCI_COMMON_CFG *cfg = vdev->common_cfg;
    UINT16 q_size;
    SIZE_T desc_bytes;
    SIZE_T avail_bytes;
    SIZE_T used_offset;
    SIZE_T used_bytes;
    SIZE_T total_bytes;
    PHYSICAL_ADDRESS max_pa;
    UINT64 base_pa;

    RtlZeroMemory(q, sizeof(*q));
    q->index = q_index;
    KeInitializeMutex(&q->mutex, 0);
    KeInitializeEvent(&q->done_event, SynchronizationEvent, FALSE);

    WRITE_REGISTER_USHORT((PUSHORT)&cfg->queue_select, q_index);
    KeMemoryBarrier();
    q_size = READ_REGISTER_USHORT((PUSHORT)&cfg->queue_size);
    if (q_size == 0) {
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }
    if (q_size > 256U) {
        q_size = 256U;
        WRITE_REGISTER_USHORT((PUSHORT)&cfg->queue_size, q_size);
    }

    desc_bytes  = (SIZE_T)q_size * sizeof(VRING_DESC);
    avail_bytes = 6U + (SIZE_T)q_size * sizeof(UINT16);
    used_offset = (desc_bytes + avail_bytes + 4095U) & ~(SIZE_T)4095U;
    used_bytes  = 6U + (SIZE_T)q_size * sizeof(VRING_USED_ELEM);
    total_bytes = (used_offset + used_bytes + 4095U) & ~(SIZE_T)4095U;

    max_pa.QuadPart = -1LL;
    q->ring_va = MmAllocateContiguousMemory(total_bytes, max_pa);
    if (!q->ring_va) {
        return STATUS_INSUFFICIENT_RESOURCES;
    }
    RtlZeroMemory(q->ring_va, total_bytes);
    q->ring_pa = MmGetPhysicalAddress(q->ring_va);
    q->ring_bytes = total_bytes;
    q->size = q_size;

    q->desc          = (volatile VRING_DESC *)q->ring_va;
    q->avail_flags   = (volatile UINT16 *)((UINT8 *)q->ring_va + desc_bytes);
    q->avail_idx_ptr = q->avail_flags + 1;
    q->avail_ring    = q->avail_flags + 2;
    q->used_flags    = (volatile UINT16 *)((UINT8 *)q->ring_va + used_offset);
    q->used_idx_ptr  = q->used_flags + 1;
    q->used_ring     = (volatile VRING_USED_ELEM *)((UINT8 *)q->ring_va + used_offset + 4U);

    base_pa = (UINT64)q->ring_pa.QuadPart;
    WRITE_REGISTER_ULONG((PULONG)&cfg->queue_desc, (ULONG)(base_pa & 0xFFFFFFFFULL));
    WRITE_REGISTER_ULONG((PULONG)((UINT8 *)&cfg->queue_desc + 4), (ULONG)(base_pa >> 32));

    {
        UINT64 avail_pa = base_pa + desc_bytes;
        WRITE_REGISTER_ULONG((PULONG)&cfg->queue_avail, (ULONG)(avail_pa & 0xFFFFFFFFULL));
        WRITE_REGISTER_ULONG((PULONG)((UINT8 *)&cfg->queue_avail + 4), (ULONG)(avail_pa >> 32));
    }
    {
        UINT64 used_pa = base_pa + used_offset;
        WRITE_REGISTER_ULONG((PULONG)&cfg->queue_used, (ULONG)(used_pa & 0xFFFFFFFFULL));
        WRITE_REGISTER_ULONG((PULONG)((UINT8 *)&cfg->queue_used + 4), (ULONG)(used_pa >> 32));
    }

    WRITE_REGISTER_USHORT((PUSHORT)&cfg->queue_msix_vector, 0xFFFFU);
    q->notify_off = READ_REGISTER_USHORT((PUSHORT)&cfg->queue_notify_off);
    KeMemoryBarrier();
    WRITE_REGISTER_USHORT((PUSHORT)&cfg->queue_enable, 1U);
    KeMemoryBarrier();

    q->initialized = TRUE;
    return STATUS_SUCCESS;
}

static VOID FreeVirtQueue(VIRTIO_QUEUE *q)
{
    if (q->ring_va) {
        MmFreeContiguousMemory(q->ring_va);
        q->ring_va = NULL;
    }
    q->initialized = FALSE;
}

NTSTATUS VirtioPciInit(
    VIRTIO_PCI_DEV *vdev,
    DXGKRNL_INTERFACE *dxgk,
    const CM_RESOURCE_LIST *translated_res,
    UINT64 wanted_features
)
{
    NTSTATUS status;
    volatile VIRTIO_PCI_COMMON_CFG *cfg;
    UINT32 dev_feat_lo, dev_feat_hi;
    UINT64 dev_features, drv_features;
    UINT8 st_reg;
    ULONG tries;

    RtlZeroMemory(vdev, sizeof(*vdev));
    vdev->dxgk = dxgk;

    status = DiscoverPciBars(vdev, translated_res);
    if (!NT_SUCCESS(status)) {
        return status;
    }
    status = ParseVirtioCapabilities(vdev);
    if (!NT_SUCCESS(status)) {
        VirtioPciCleanup(vdev);
        return status;
    }

    cfg = vdev->common_cfg;

    /* VirtIO 1.0 §3.1.1: Reset device */
    WRITE_REGISTER_UCHAR((PUCHAR)&cfg->device_status, 0);
    KeMemoryBarrier();
    for (tries = 0; tries < 1000; tries++) {
        if (READ_REGISTER_UCHAR((PUCHAR)&cfg->device_status) == 0) {
            break;
        }
        KeStallExecutionProcessor(10);
    }

    /* Acknowledge + Driver */
    WRITE_REGISTER_UCHAR((PUCHAR)&cfg->device_status, VIRTIO_STATUS_ACKNOWLEDGE);
    KeMemoryBarrier();
    WRITE_REGISTER_UCHAR((PUCHAR)&cfg->device_status,
                         VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER);
    KeMemoryBarrier();

    /* Feature negotiation */
    WRITE_REGISTER_ULONG((PULONG)&cfg->device_feature_select, 0);
    KeMemoryBarrier();
    dev_feat_lo = READ_REGISTER_ULONG((PULONG)&cfg->device_feature);
    WRITE_REGISTER_ULONG((PULONG)&cfg->device_feature_select, 1);
    KeMemoryBarrier();
    dev_feat_hi = READ_REGISTER_ULONG((PULONG)&cfg->device_feature);
    dev_features = ((UINT64)dev_feat_hi << 32) | (UINT64)dev_feat_lo;

    if ((dev_features & VIRTIO_F_VERSION_1) == 0) {
        DbgPrint("helios_vga: VirtIO device missing VIRTIO_F_VERSION_1 (feat=0x%llx)\n",
                 (unsigned long long)dev_features);
        VirtioPciCleanup(vdev);
        return STATUS_NOT_SUPPORTED;
    }

    drv_features = (wanted_features | VIRTIO_F_VERSION_1) & dev_features;
    WRITE_REGISTER_ULONG((PULONG)&cfg->driver_feature_select, 0);
    WRITE_REGISTER_ULONG((PULONG)&cfg->driver_feature, (ULONG)(drv_features & 0xFFFFFFFFULL));
    WRITE_REGISTER_ULONG((PULONG)&cfg->driver_feature_select, 1);
    WRITE_REGISTER_ULONG((PULONG)&cfg->driver_feature, (ULONG)(drv_features >> 32));
    KeMemoryBarrier();

    WRITE_REGISTER_UCHAR(
        (PUCHAR)&cfg->device_status,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK
    );
    KeMemoryBarrier();
    st_reg = READ_REGISTER_UCHAR((PUCHAR)&cfg->device_status);
    if ((st_reg & VIRTIO_STATUS_FEATURES_OK) == 0) {
        DbgPrint("helios_vga: VirtIO device rejected features 0x%llx\n",
                 (unsigned long long)drv_features);
        VirtioPciCleanup(vdev);
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }
    vdev->negotiated_features = drv_features;

    /* Setup controlq (0) and optional cursorq (1) */
    status = SetupVirtQueue(vdev, &vdev->controlq, 0);
    if (!NT_SUCCESS(status)) {
        VirtioPciCleanup(vdev);
        return status;
    }
    (VOID)SetupVirtQueue(vdev, &vdev->cursorq, 1);

    /* Mark DRIVER_OK */
    WRITE_REGISTER_UCHAR(
        (PUCHAR)&cfg->device_status,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER |
            VIRTIO_STATUS_FEATURES_OK | VIRTIO_STATUS_DRIVER_OK
    );
    KeMemoryBarrier();

    DbgPrint("helios_vga: VirtIO 1.0 modern PCI ready (features=0x%llx, controlq_size=%u)\n",
             (unsigned long long)vdev->negotiated_features, (unsigned)vdev->controlq.size);
    return STATUS_SUCCESS;
}

VOID VirtioPciCleanup(VIRTIO_PCI_DEV *vdev)
{
    ULONG i;

    if (vdev->common_cfg) {
        WRITE_REGISTER_UCHAR((PUCHAR)&vdev->common_cfg->device_status, 0);
        KeMemoryBarrier();
    }

    FreeVirtQueue(&vdev->cursorq);
    FreeVirtQueue(&vdev->controlq);

    for (i = 0; i < 6; i++) {
        if (vdev->bars[i].mapped && vdev->bars[i].va) {
            MmUnmapIoSpace(vdev->bars[i].va, (SIZE_T)vdev->bars[i].length);
            vdev->bars[i].va = NULL;
            vdev->bars[i].mapped = FALSE;
        }
    }

    vdev->common_cfg = NULL;
    vdev->notify_base = NULL;
    vdev->isr_cfg = NULL;
    vdev->device_cfg = NULL;
}

NTSTATUS VirtioQueueSubmitSync(
    VIRTIO_PCI_DEV *vdev,
    VIRTIO_QUEUE *q,
    const VIRTIO_SG_ENTRY *entries,
    UINT32 count,
    BOOLEAN poll_only
)
{
    BOOLEAN locked = FALSE;
    UINT32 i;
    UINT16 expected_used;
    UINT32 notify_byte_off;
    ULONG spin;

    if (!vdev || !q || !q->initialized || !entries || count == 0 || count > q->size) {
        return STATUS_INVALID_PARAMETER;
    }

    if (!poll_only && KeGetCurrentIrql() == PASSIVE_LEVEL) {
        KeWaitForSingleObject(&q->mutex, Executive, KernelMode, FALSE, NULL);
        locked = TRUE;
        KeClearEvent(&q->done_event);
    }

    /* Populate descriptor chain 0..count-1 (exclusively owned while synchronous). */
    for (i = 0; i < count; i++) {
        UINT16 flags = 0;
        if (entries[i].device_writable) {
            flags |= VRING_DESC_F_WRITE;
        }
        if (i + 1 < count) {
            flags |= VRING_DESC_F_NEXT;
        }
        q->desc[i].addr  = entries[i].phys_addr;
        q->desc[i].len   = entries[i].length;
        q->desc[i].flags = flags;
        q->desc[i].next  = (UINT16)(i + 1);
    }

    KeMemoryBarrier();
    q->avail_ring[q->avail_idx % q->size] = 0;
    KeMemoryBarrier();
    q->avail_idx++;
    *q->avail_idx_ptr = q->avail_idx;
    KeMemoryBarrier();

    expected_used = (UINT16)(q->last_used_idx + 1U);

    /* Ring VirtIO PCI notify doorbell */
    notify_byte_off = (UINT32)q->notify_off * vdev->notify_off_mul;
    if (notify_byte_off + sizeof(UINT16) <= vdev->notify_len) {
        WRITE_REGISTER_USHORT((PUSHORT)(vdev->notify_base + notify_byte_off), q->index);
    } else {
        WRITE_REGISTER_USHORT((PUSHORT)vdev->notify_base, q->index);
    }

    /* Phase 1: fast bounded stall-poll (~500 us) — catches 99.9% of QEMU responses in ~15 us. */
    for (spin = 0; spin < 250; spin++) {
        KeMemoryBarrier();
        if (*q->used_idx_ptr != q->last_used_idx) {
            q->last_used_idx = *q->used_idx_ptr;
            if (locked) {
                KeReleaseMutex(&q->mutex, FALSE);
            }
            return STATUS_SUCCESS;
        }
        KeStallExecutionProcessor(2);
    }

    /* Phase 2: interrupt-assisted bounded wait (or longer stall if poll_only / high IRQL). */
    if (!poll_only && KeGetCurrentIrql() == PASSIVE_LEVEL) {
        ULONG waits;
        for (waits = 0; waits < 1000; waits++) {
            LARGE_INTEGER timeout;
            timeout.QuadPart = -20000LL; /* 2 ms */
            (VOID)KeWaitForSingleObject(&q->done_event, Executive, KernelMode, FALSE, &timeout);
            KeMemoryBarrier();
            if (*q->used_idx_ptr != q->last_used_idx) {
                q->last_used_idx = *q->used_idx_ptr;
                if (locked) {
                    KeReleaseMutex(&q->mutex, FALSE);
                }
                return STATUS_SUCCESS;
            }
        }
    } else {
        for (spin = 0; spin < 5000; spin++) {
            KeMemoryBarrier();
            if (*q->used_idx_ptr != q->last_used_idx) {
                q->last_used_idx = *q->used_idx_ptr;
                if (locked) {
                    KeReleaseMutex(&q->mutex, FALSE);
                }
                return STATUS_SUCCESS;
            }
            KeStallExecutionProcessor(10);
        }
    }

    DbgPrint("helios_vga: VirtIO queue %u command timed out (used=%u expected=%u)\n",
             (unsigned)q->index, (unsigned)*q->used_idx_ptr, (unsigned)expected_used);
    if (locked) {
        KeReleaseMutex(&q->mutex, FALSE);
    }
    return STATUS_IO_TIMEOUT;
}

BOOLEAN VirtioPciHandleIsr(VIRTIO_PCI_DEV *vdev)
{
    UINT8 isr;

    if (!vdev || !vdev->isr_cfg) {
        return FALSE;
    }
    isr = READ_REGISTER_UCHAR((PUCHAR)vdev->isr_cfg);
    if (isr == 0) {
        return FALSE;
    }
    if ((isr & 0x02U) != 0) {
        InterlockedExchange(&vdev->config_changed, 1);
    }
    if (vdev->dxgk && vdev->dxgk->DxgkCbQueueDpc) {
        (VOID)vdev->dxgk->DxgkCbQueueDpc(vdev->dxgk->DeviceHandle);
    }
    return TRUE;
}

VOID VirtioPciHandleDpc(VIRTIO_PCI_DEV *vdev)
{
    if (!vdev) {
        return;
    }
    if (vdev->controlq.initialized) {
        KeSetEvent(&vdev->controlq.done_event, IO_NO_INCREMENT, FALSE);
    }
    if (vdev->cursorq.initialized) {
        KeSetEvent(&vdev->cursorq.done_event, IO_NO_INCREMENT, FALSE);
    }
}
