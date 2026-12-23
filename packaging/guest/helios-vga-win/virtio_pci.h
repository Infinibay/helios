/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * virtio_pci.h — Clean VirtIO 1.0 Modern PCI transport + split virtqueue engine
 * for Infinibay Helios Windows x64 display driver (PCI\VEN_1AF4&DEV_1050).
 */

#ifndef HELIOS_VIRTIO_PCI_H
#define HELIOS_VIRTIO_PCI_H

#include "helios_wddm.h"

/* VirtIO PCI vendor capability types (VirtIO 1.0 §4.1.4) */
#define VIRTIO_PCI_CAP_COMMON_CFG  1
#define VIRTIO_PCI_CAP_NOTIFY_CFG  2
#define VIRTIO_PCI_CAP_ISR_CFG     3
#define VIRTIO_PCI_CAP_DEVICE_CFG  4

/* VirtIO device status bits (VirtIO 1.0 §2.1) */
#define VIRTIO_STATUS_ACKNOWLEDGE  0x01U
#define VIRTIO_STATUS_DRIVER       0x02U
#define VIRTIO_STATUS_DRIVER_OK    0x04U
#define VIRTIO_STATUS_FEATURES_OK  0x08U
#define VIRTIO_STATUS_FAILED       0x80U

/* VirtIO feature bits */
#define VIRTIO_GPU_F_VIRGL         (1ULL << 0)
#define VIRTIO_GPU_F_EDID          (1ULL << 1)
#define VIRTIO_F_VERSION_1         (1ULL << 32)

/* Split virtqueue descriptor flags */
#define VRING_DESC_F_NEXT          1U
#define VRING_DESC_F_WRITE         2U

#pragma pack(push, 1)
typedef struct _VIRTIO_PCI_COMMON_CFG {
    UINT32 device_feature_select;
    UINT32 device_feature;
    UINT32 driver_feature_select;
    UINT32 driver_feature;
    UINT16 msix_config;
    UINT16 num_queues;
    UINT8  device_status;
    UINT8  config_generation;

    UINT16 queue_select;
    UINT16 queue_size;
    UINT16 queue_msix_vector;
    UINT16 queue_enable;
    UINT16 queue_notify_off;
    UINT64 queue_desc;
    UINT64 queue_avail;
    UINT64 queue_used;
} VIRTIO_PCI_COMMON_CFG;

typedef struct _VRING_DESC {
    UINT64 addr;
    UINT32 len;
    UINT16 flags;
    UINT16 next;
} VRING_DESC;

typedef struct _VRING_USED_ELEM {
    UINT32 id;
    UINT32 len;
} VRING_USED_ELEM;
#pragma pack(pop)

_Static_assert(sizeof(VIRTIO_PCI_COMMON_CFG) == 56, "VIRTIO_PCI_COMMON_CFG must be 56 B");
_Static_assert(sizeof(VRING_DESC) == 16, "VRING_DESC must be 16 B");
_Static_assert(sizeof(VRING_USED_ELEM) == 8, "VRING_USED_ELEM must be 8 B");

typedef struct _VIRTIO_SG_ENTRY {
    UINT64 phys_addr;
    UINT32 length;
    BOOLEAN device_writable;
} VIRTIO_SG_ENTRY;

typedef struct _VIRTIO_QUEUE {
    UINT16           index;
    UINT16           size;
    UINT16           notify_off;
    UINT16           last_used_idx;
    UINT16           avail_idx;

    PVOID            ring_va;
    PHYSICAL_ADDRESS ring_pa;
    SIZE_T           ring_bytes;

    volatile VRING_DESC *desc;
    volatile UINT16     *avail_flags;
    volatile UINT16     *avail_idx_ptr;
    volatile UINT16     *avail_ring;
    volatile UINT16     *used_flags;
    volatile UINT16     *used_idx_ptr;
    volatile VRING_USED_ELEM *used_ring;

    KMUTEX           mutex;
    KEVENT           done_event;
    BOOLEAN          initialized;
} VIRTIO_QUEUE;

typedef struct _VIRTIO_PCI_BAR {
    PHYSICAL_ADDRESS phys;
    ULONGLONG        length;
    PVOID            va;
    BOOLEAN          mapped;
} VIRTIO_PCI_BAR;

typedef struct _VIRTIO_PCI_DEV {
    DXGKRNL_INTERFACE *dxgk;
    VIRTIO_PCI_BAR     bars[6];

    volatile VIRTIO_PCI_COMMON_CFG *common_cfg;
    volatile UINT8                 *notify_base;
    UINT32                          notify_len;
    UINT32                          notify_off_mul;
    volatile UINT8                 *isr_cfg;
    volatile UINT8                 *device_cfg;
    UINT32                          device_cfg_len;

    UINT64              negotiated_features;
    VIRTIO_QUEUE        controlq;
    VIRTIO_QUEUE        cursorq;
    volatile LONG       config_changed;
} VIRTIO_PCI_DEV;

NTSTATUS VirtioPciInit(
    VIRTIO_PCI_DEV *vdev,
    DXGKRNL_INTERFACE *dxgk,
    const CM_RESOURCE_LIST *translated_res,
    UINT64 wanted_features
);

VOID VirtioPciCleanup(VIRTIO_PCI_DEV *vdev);

/* Submits a scatter-gather chain synchronously on `q` (safe at PASSIVE_LEVEL or high IRQL if poll_only=TRUE). */
NTSTATUS VirtioQueueSubmitSync(
    VIRTIO_PCI_DEV *vdev,
    VIRTIO_QUEUE *q,
    const VIRTIO_SG_ENTRY *entries,
    UINT32 count,
    BOOLEAN poll_only
);

/* ISR + DPC helpers for VirtIO legacy INTx / config change notifications. */
BOOLEAN VirtioPciHandleIsr(VIRTIO_PCI_DEV *vdev);
VOID    VirtioPciHandleDpc(VIRTIO_PCI_DEV *vdev);

#endif /* HELIOS_VIRTIO_PCI_H */
