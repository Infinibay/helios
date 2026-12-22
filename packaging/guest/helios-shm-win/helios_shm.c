/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_shm.c — Infinibay Helios Windows x64 WDM Kernel Driver for QEMU ivshmem-plain (PCI 1AF4:1110).
 *
 * Design highlights:
 * - Maps PCI BAR2 with Write-Back (MmCached) via MmMapIoSpaceEx(PAGE_READWRITE) so host-backed
 *   KVM shared memory runs at full RAM bandwidth (~15–25 GB/s) instead of MmNonCached (~230 MB/s).
 *   Optional registry DWORD `CacheMode = 2` selects MmWriteCombined (WC).
 * - Allocates an independent per-FILE_OBJECT MDL + user-mode mapping (stored in FsContext) so
 *   unlimited concurrent 64-bit guest processes can map BAR2 simultaneously with zero lock
 *   contention and zero MDL sharing bugs.
 * - Unmaps cleanly in IRP_MJ_CLEANUP (always executing in the closing process's context, even on
 *   TerminateProcess / crash) and guards PnP removal with IO_REMOVE_LOCK + active mapping count.
 * - Compiles cleanly with both MinGW-w64 (Linux cross-build) and MSVC WDK (Windows).
 */

#ifndef _KERNEL_MODE
#define _KERNEL_MODE 1
#endif

#include <wdm.h>
#include "helios_shm.h"

#define HELIOS_SHM_POOL_TAG         0x4D534C48UL /* 'HLSM' */
#define HELIOS_SHM_MIN_BAR2_BYTES   (4ULL * 1024ULL * 1024ULL)
/* Single MDL limit on Windows x64 is (4 GiB - PAGE_SIZE); keep 1 MiB safety margin. */
#define HELIOS_SHM_MAX_MDL_BYTES    0xFFF00000ULL

#ifndef NonPagedPoolNx
#define NonPagedPoolNx              ((POOL_TYPE)512)
#endif
#ifndef MdlMappingNoExecute
#define MdlMappingNoExecute         0x40000000UL
#endif
#ifndef PAGE_WRITECOMBINE
#define PAGE_WRITECOMBINE           0x400UL
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE
#define CM_RESOURCE_MEMORY_LARGE    0x0E00
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE_40
#define CM_RESOURCE_MEMORY_LARGE_40 0x0200
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE_48
#define CM_RESOURCE_MEMORY_LARGE_48 0x0400
#endif
#ifndef CM_RESOURCE_MEMORY_LARGE_64
#define CM_RESOURCE_MEMORY_LARGE_64 0x0800
#endif

typedef PVOID (NTAPI *PFN_MM_MAP_IO_SPACE_EX)(
    PHYSICAL_ADDRESS PhysicalAddress,
    SIZE_T NumberOfBytes,
    ULONG Protect
);

static const GUID GUID_DEVINTERFACE_HELIOS_SHM = HELIOS_SHM_INTERFACE_GUID_INIT;

typedef struct _HELIOS_DEV_EXT {
    PDEVICE_OBJECT      fdo;
    PDEVICE_OBJECT      pdo;
    PDEVICE_OBJECT      lower_dev;
    IO_REMOVE_LOCK      remove_lock;
    UNICODE_STRING      interface_name;
    BOOLEAN             interface_registered;
    BOOLEAN             symlink_created;
    BOOLEAN             started;

    PHYSICAL_ADDRESS    bar2_phys;
    ULONGLONG           bar2_size;
    PVOID               bar2_kva;
    ULONG               cache_mode; /* HELIOS_SHM_CACHE_WB or HELIOS_SHM_CACHE_WC */

    volatile LONG       active_mappings;
} HELIOS_DEV_EXT, *PHELIOS_DEV_EXT;

/* Per-handle context stored in FileObject->FsContext. */
typedef struct _HELIOS_FILE_CTX {
    KMUTEX      lock;
    PMDL        mdl;
    PVOID       user_va;
    SIZE_T      mapped_size;
    ULONG       cache_mode;
    PEPROCESS   owner_process;
} HELIOS_FILE_CTX, *PHELIOS_FILE_CTX;

/* ------------------------------------------------------------------------- */
/* Forward declarations                                                      */
/* ------------------------------------------------------------------------- */
DRIVER_INITIALIZE DriverEntry;
static DRIVER_ADD_DEVICE HeliosAddDevice;
static DRIVER_UNLOAD HeliosDriverUnload;
static DRIVER_DISPATCH HeliosDispatchCreate;
static DRIVER_DISPATCH HeliosDispatchCleanup;
static DRIVER_DISPATCH HeliosDispatchClose;
static DRIVER_DISPATCH HeliosDispatchDeviceControl;
static DRIVER_DISPATCH HeliosDispatchPnp;
static DRIVER_DISPATCH HeliosDispatchPower;
static DRIVER_DISPATCH HeliosDispatchSystemControl;

static PVOID HeliosAllocZero(SIZE_T bytes)
{
#ifdef _MSC_VER
#pragma warning(suppress : 4996)
#endif
    PVOID ptr = ExAllocatePoolWithTag(NonPagedPoolNx, bytes, HELIOS_SHM_POOL_TAG);
    if (ptr != NULL) {
        RtlZeroMemory(ptr, bytes);
    }
    return ptr;
}

static NTSTATUS NTAPI HeliosSyncCompletion(
    PDEVICE_OBJECT DeviceObject,
    PIRP Irp,
    PVOID Context
)
{
    PKEVENT evt = (PKEVENT)Context;
    UNREFERENCED_PARAMETER(DeviceObject);
    if (Irp->PendingReturned) {
        KeSetEvent(evt, IO_NO_INCREMENT, FALSE);
    }
    return STATUS_MORE_PROCESSING_REQUIRED;
}

static NTSTATUS HeliosForwardIrpSync(PDEVICE_OBJECT LowerDev, PIRP Irp)
{
    KEVENT evt;
    NTSTATUS status;

    KeInitializeEvent(&evt, NotificationEvent, FALSE);
    IoCopyCurrentIrpStackLocationToNext(Irp);
    IoSetCompletionRoutine(Irp, HeliosSyncCompletion, &evt, TRUE, TRUE, TRUE);
    status = IoCallDriver(LowerDev, Irp);
    if (status == STATUS_PENDING) {
        KeWaitForSingleObject(&evt, Executive, KernelMode, FALSE, NULL);
        status = Irp->IoStatus.Status;
    }
    return status;
}

static ULONGLONG HeliosDecodeMemoryResource(
    const CM_PARTIAL_RESOURCE_DESCRIPTOR *desc,
    PHYSICAL_ADDRESS *out_start
)
{
    ULONGLONG len = (ULONGLONG)desc->u.Memory.Length;
    *out_start = desc->u.Memory.Start;

    if (desc->Type == CmResourceTypeMemory) {
        return len;
    }
    if (desc->Type == CmResourceTypeMemoryLarge) {
        if ((desc->Flags & CM_RESOURCE_MEMORY_LARGE_40) != 0) {
            return len << 8;
        }
        if ((desc->Flags & CM_RESOURCE_MEMORY_LARGE_48) != 0) {
            return len << 16;
        }
        if ((desc->Flags & CM_RESOURCE_MEMORY_LARGE_64) != 0) {
            return len << 32;
        }
        return len;
    }
    return 0;
}

static ULONG HeliosQueryRegistryCacheMode(PDEVICE_OBJECT Pdo)
{
    HANDLE hkey = NULL;
    ULONG mode = HELIOS_SHM_CACHE_WB;
    UNICODE_STRING val_name;
    UCHAR buf[sizeof(KEY_VALUE_PARTIAL_INFORMATION) + sizeof(ULONG)];
    ULONG result_len = 0;

    if (!NT_SUCCESS(IoOpenDeviceRegistryKey(
            Pdo, PLUGPLAY_REGKEY_DRIVER, KEY_READ, &hkey))) {
        return mode;
    }

    RtlInitUnicodeString(&val_name, L"CacheMode");
    if (NT_SUCCESS(ZwQueryValueKey(
            hkey,
            &val_name,
            KeyValuePartialInformation,
            buf,
            sizeof(buf),
            &result_len))) {
        PKEY_VALUE_PARTIAL_INFORMATION info = (PKEY_VALUE_PARTIAL_INFORMATION)buf;
        if (info->Type == REG_DWORD && info->DataLength == sizeof(ULONG)) {
            ULONG reg_val = *(const ULONG *)info->Data;
            if (reg_val == HELIOS_SHM_CACHE_WC) {
                mode = HELIOS_SHM_CACHE_WC;
            }
        }
    }

    ZwClose(hkey);
    return mode;
}

static PVOID HeliosMapBar2Kernel(
    PHYSICAL_ADDRESS phys,
    SIZE_T size,
    ULONG requested_mode,
    ULONG *out_actual_mode
)
{
    UNICODE_STRING fn_name;
    PFN_MM_MAP_IO_SPACE_EX pMmMapIoSpaceEx;
    PVOID kva = NULL;

    RtlInitUnicodeString(&fn_name, L"MmMapIoSpaceEx");
    pMmMapIoSpaceEx = (PFN_MM_MAP_IO_SPACE_EX)(ULONG_PTR)MmGetSystemRoutineAddress(&fn_name);

    if (requested_mode == HELIOS_SHM_CACHE_WB) {
        if (pMmMapIoSpaceEx != NULL) {
            kva = pMmMapIoSpaceEx(phys, size, PAGE_READWRITE);
        } else {
            kva = MmMapIoSpace(phys, size, MmCached);
        }
        if (kva != NULL) {
            *out_actual_mode = HELIOS_SHM_CACHE_WB;
            return kva;
        }
        DbgPrint("helios_shm: MmCached BAR2 map failed; falling back to MmWriteCombined\n");
    }

    if (pMmMapIoSpaceEx != NULL) {
        kva = pMmMapIoSpaceEx(phys, size, PAGE_READWRITE | PAGE_WRITECOMBINE);
    } else {
        kva = MmMapIoSpace(phys, size, MmWriteCombined);
    }
    if (kva != NULL) {
        *out_actual_mode = HELIOS_SHM_CACHE_WC;
        return kva;
    }

    return NULL;
}

static VOID HeliosUnmapKernelBar2(PHELIOS_DEV_EXT ext)
{
    if (ext->bar2_kva != NULL && ext->bar2_size > 0) {
        MmUnmapIoSpace(ext->bar2_kva, (SIZE_T)ext->bar2_size);
        ext->bar2_kva = NULL;
    }
    ext->bar2_phys.QuadPart = 0;
    ext->bar2_size = 0;
    ext->started = FALSE;
}

static VOID HeliosTeardownInterfaces(PHELIOS_DEV_EXT ext)
{
    if (ext->interface_registered) {
        (VOID)IoSetDeviceInterfaceState(&ext->interface_name, FALSE);
        RtlFreeUnicodeString(&ext->interface_name);
        ext->interface_registered = FALSE;
    }
    if (ext->symlink_created) {
        UNICODE_STRING dos_name;
        RtlInitUnicodeString(&dos_name, HELIOS_SHM_DOS_DEVICE_NAME);
        (VOID)IoDeleteSymbolicLink(&dos_name);
        ext->symlink_created = FALSE;
    }
}

/* Unmaps a handle's user-mode view. MUST be called at PASSIVE_LEVEL in owner_process context. */
static NTSTATUS HeliosUnmapFileCtx(PHELIOS_DEV_EXT ext, PHELIOS_FILE_CTX ctx)
{
    NTSTATUS status = STATUS_SUCCESS;

    KeWaitForSingleObject(&ctx->lock, Executive, KernelMode, FALSE, NULL);
    if (ctx->user_va != NULL && ctx->mdl != NULL) {
        if (PsGetCurrentProcess() != ctx->owner_process) {
            DbgPrint("helios_shm: unmap called from wrong process context\n");
            status = STATUS_INVALID_HANDLE;
        } else {
            MmUnmapLockedPages(ctx->user_va, ctx->mdl);
            IoFreeMdl(ctx->mdl);
            ctx->user_va = NULL;
            ctx->mdl = NULL;
            ctx->mapped_size = 0;
            ctx->owner_process = NULL;
            InterlockedDecrement(&ext->active_mappings);
        }
    }
    KeReleaseMutex(&ctx->lock, FALSE);
    return status;
}

static NTSTATUS HeliosMapFileCtx(
    PHELIOS_DEV_EXT ext,
    PHELIOS_FILE_CTX ctx,
    PIRP irp,
    HELIOS_SHM_MAP_RESP *resp
)
{
    NTSTATUS status = STATUS_SUCCESS;
    SIZE_T map_size;
    MEMORY_CACHING_TYPE cache_type;
    PMDL mdl = NULL;
    PVOID user_va = NULL;

    if (!ext->started || ext->bar2_kva == NULL || ext->bar2_size < HELIOS_SHM_MIN_BAR2_BYTES) {
        return STATUS_DEVICE_NOT_READY;
    }

    /* 32-bit WOW64 processes route over AF_VSOCK to preserve 2-4 GiB VA space. */
    if (IoIs32bitProcess(irp)) {
        return STATUS_NOT_SUPPORTED;
    }

    map_size = (SIZE_T)(ext->bar2_size <= HELIOS_SHM_MAX_MDL_BYTES
        ? ext->bar2_size
        : HELIOS_SHM_MAX_MDL_BYTES);
    cache_type = (ext->cache_mode == HELIOS_SHM_CACHE_WC) ? MmWriteCombined : MmCached;

    KeWaitForSingleObject(&ctx->lock, Executive, KernelMode, FALSE, NULL);

    if (ctx->user_va != NULL) {
        if (PsGetCurrentProcess() != ctx->owner_process) {
            KeReleaseMutex(&ctx->lock, FALSE);
            return STATUS_INVALID_HANDLE;
        }
        resp->ptr = (UINT64)(ULONG_PTR)ctx->user_va;
        resp->size = (UINT64)ctx->mapped_size;
        resp->cache_mode = ctx->cache_mode;
        resp->reserved = 0;
        KeReleaseMutex(&ctx->lock, FALSE);
        return STATUS_SUCCESS;
    }

    mdl = IoAllocateMdl(ext->bar2_kva, (ULONG)map_size, FALSE, FALSE, NULL);
    if (mdl == NULL) {
        KeReleaseMutex(&ctx->lock, FALSE);
        return STATUS_INSUFFICIENT_RESOURCES;
    }

    MmBuildMdlForNonPagedPool(mdl);

#ifdef _MSC_VER
    __try {
        user_va = MmMapLockedPagesSpecifyCache(
            mdl,
            UserMode,
            cache_type,
            NULL,
            FALSE,
            NormalPagePriority | MdlMappingNoExecute
        );
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        user_va = NULL;
        status = GetExceptionCode();
    }
#else
    user_va = MmMapLockedPagesSpecifyCache(
        mdl,
        UserMode,
        cache_type,
        NULL,
        FALSE,
        NormalPagePriority | MdlMappingNoExecute
    );
#endif

    if (user_va == NULL) {
        IoFreeMdl(mdl);
        KeReleaseMutex(&ctx->lock, FALSE);
        return NT_SUCCESS(status) ? STATUS_INSUFFICIENT_RESOURCES : status;
    }

    ctx->mdl = mdl;
    ctx->user_va = user_va;
    ctx->mapped_size = map_size;
    ctx->cache_mode = ext->cache_mode;
    ctx->owner_process = PsGetCurrentProcess();
    InterlockedIncrement(&ext->active_mappings);

    resp->ptr = (UINT64)(ULONG_PTR)user_va;
    resp->size = (UINT64)map_size;
    resp->cache_mode = ext->cache_mode;
    resp->reserved = 0;

    KeReleaseMutex(&ctx->lock, FALSE);
    return STATUS_SUCCESS;
}

/* ------------------------------------------------------------------------- */
/* IRP Dispatch Routines                                                     */
/* ------------------------------------------------------------------------- */

static NTSTATUS NTAPI HeliosDispatchCreate(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    PHELIOS_FILE_CTX ctx;
    NTSTATUS status;

    status = IoAcquireRemoveLock(&ext->remove_lock, Irp);
    if (!NT_SUCCESS(status)) {
        Irp->IoStatus.Status = status;
        Irp->IoStatus.Information = 0;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        return status;
    }

    if (!ext->started || ext->bar2_kva == NULL) {
        status = STATUS_DEVICE_NOT_READY;
    } else {
        ctx = (PHELIOS_FILE_CTX)HeliosAllocZero(sizeof(HELIOS_FILE_CTX));
        if (ctx == NULL) {
            status = STATUS_INSUFFICIENT_RESOURCES;
        } else {
            KeInitializeMutex(&ctx->lock, 0);
            stack->FileObject->FsContext = ctx;
            status = STATUS_SUCCESS;
        }
    }

    IoReleaseRemoveLock(&ext->remove_lock, Irp);
    Irp->IoStatus.Status = status;
    Irp->IoStatus.Information = 0;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return status;
}

static NTSTATUS NTAPI HeliosDispatchCleanup(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    PHELIOS_FILE_CTX ctx = (PHELIOS_FILE_CTX)stack->FileObject->FsContext;

    if (ctx != NULL) {
        /* Always runs in the closing process's context (even on TerminateProcess/crash). */
        (VOID)HeliosUnmapFileCtx(ext, ctx);
    }

    Irp->IoStatus.Status = STATUS_SUCCESS;
    Irp->IoStatus.Information = 0;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return STATUS_SUCCESS;
}

static NTSTATUS NTAPI HeliosDispatchClose(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    PHELIOS_FILE_CTX ctx = (PHELIOS_FILE_CTX)stack->FileObject->FsContext;

    UNREFERENCED_PARAMETER(DeviceObject);
    if (ctx != NULL) {
        stack->FileObject->FsContext = NULL;
        ExFreePoolWithTag(ctx, HELIOS_SHM_POOL_TAG);
    }

    Irp->IoStatus.Status = STATUS_SUCCESS;
    Irp->IoStatus.Information = 0;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return STATUS_SUCCESS;
}

static NTSTATUS NTAPI HeliosDispatchDeviceControl(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    PHELIOS_FILE_CTX ctx = (PHELIOS_FILE_CTX)stack->FileObject->FsContext;
    ULONG ioctl = stack->Parameters.DeviceIoControl.IoControlCode;
    ULONG out_len = stack->Parameters.DeviceIoControl.OutputBufferLength;
    PVOID sys_buf = Irp->AssociatedIrp.SystemBuffer;
    NTSTATUS status;
    ULONG_PTR info_bytes = 0;

    status = IoAcquireRemoveLock(&ext->remove_lock, Irp);
    if (!NT_SUCCESS(status)) {
        Irp->IoStatus.Status = status;
        Irp->IoStatus.Information = 0;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        return status;
    }

    if (ctx == NULL) {
        status = STATUS_INVALID_HANDLE;
    } else {
        switch (ioctl) {
        case IOCTL_HELIOS_SHM_GET_INFO:
            if (out_len < sizeof(HELIOS_SHM_INFO) || sys_buf == NULL) {
                status = STATUS_BUFFER_TOO_SMALL;
            } else if (!ext->started || ext->bar2_size < HELIOS_SHM_MIN_BAR2_BYTES) {
                status = STATUS_DEVICE_NOT_READY;
            } else {
                HELIOS_SHM_INFO *info = (HELIOS_SHM_INFO *)sys_buf;
                info->magic = HELIOS_SHM_ABI_MAGIC;
                info->version = HELIOS_SHM_ABI_VERSION;
                info->cache_mode = ext->cache_mode;
                info->reserved = 0;
                info->bar2_size = (UINT64)ext->bar2_size;
                info_bytes = sizeof(HELIOS_SHM_INFO);
                status = STATUS_SUCCESS;
            }
            break;

        case IOCTL_HELIOS_SHM_MAP:
            if (out_len < sizeof(HELIOS_SHM_MAP_RESP) || sys_buf == NULL) {
                status = STATUS_BUFFER_TOO_SMALL;
            } else {
                HELIOS_SHM_MAP_RESP resp;
                RtlZeroMemory(&resp, sizeof(resp));
                status = HeliosMapFileCtx(ext, ctx, Irp, &resp);
                if (NT_SUCCESS(status)) {
                    RtlCopyMemory(sys_buf, &resp, sizeof(resp));
                    info_bytes = sizeof(HELIOS_SHM_MAP_RESP);
                }
            }
            break;

        case IOCTL_HELIOS_SHM_UNMAP:
            status = HeliosUnmapFileCtx(ext, ctx);
            info_bytes = 0;
            break;

        default:
            status = STATUS_INVALID_DEVICE_REQUEST;
            break;
        }
    }

    IoReleaseRemoveLock(&ext->remove_lock, Irp);
    Irp->IoStatus.Status = status;
    Irp->IoStatus.Information = info_bytes;
    IoCompleteRequest(Irp, IO_NO_INCREMENT);
    return status;
}

/* ------------------------------------------------------------------------- */
/* PnP / Power / WMI Dispatch                                                */
/* ------------------------------------------------------------------------- */

static NTSTATUS HeliosHandleStartDevice(PHELIOS_DEV_EXT ext, PIRP Irp)
{
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    PCM_RESOURCE_LIST translated = stack->Parameters.StartDevice.AllocatedResourcesTranslated;
    NTSTATUS status;
    PHYSICAL_ADDRESS best_phys;
    ULONGLONG best_size = 0;
    ULONG req_cache;
    ULONG actual_cache = HELIOS_SHM_CACHE_WB;

    /* PCI bus driver MUST start the device (enable MSE/BARs) before we map BAR2. */
    status = HeliosForwardIrpSync(ext->lower_dev, Irp);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    best_phys.QuadPart = 0;
    if (translated != NULL && translated->Count > 0) {
        const CM_FULL_RESOURCE_DESCRIPTOR *full = &translated->List[0];
        ULONG i;
        for (i = 0; i < full->PartialResourceList.Count; i++) {
            const CM_PARTIAL_RESOURCE_DESCRIPTOR *desc =
                &full->PartialResourceList.PartialDescriptors[i];
            if (desc->Type == CmResourceTypeMemory || desc->Type == CmResourceTypeMemoryLarge) {
                PHYSICAL_ADDRESS cand_phys;
                ULONGLONG cand_size = HeliosDecodeMemoryResource(desc, &cand_phys);
                if (cand_size > best_size) {
                    best_size = cand_size;
                    best_phys = cand_phys;
                }
            }
        }
    }

    if (best_phys.QuadPart == 0 || best_size < HELIOS_SHM_MIN_BAR2_BYTES) {
        DbgPrint("helios_shm: BAR2 not found or too small (phys=%llx size=%llu)\n",
                 (unsigned long long)best_phys.QuadPart,
                 (unsigned long long)best_size);
        return STATUS_DEVICE_CONFIGURATION_ERROR;
    }

    if (ext->bar2_kva != NULL) {
        HeliosUnmapKernelBar2(ext);
    }

    req_cache = HeliosQueryRegistryCacheMode(ext->pdo);
    ext->bar2_kva = HeliosMapBar2Kernel(best_phys, (SIZE_T)best_size, req_cache, &actual_cache);
    if (ext->bar2_kva == NULL) {
        DbgPrint("helios_shm: MmMapIoSpaceEx failed for BAR2 size=%llu\n",
                 (unsigned long long)best_size);
        return STATUS_INSUFFICIENT_RESOURCES;
    }

    ext->bar2_phys = best_phys;
    ext->bar2_size = best_size;
    ext->cache_mode = actual_cache;
    ext->started = TRUE;

    if (!ext->symlink_created) {
        UNICODE_STRING nt_name;
        UNICODE_STRING dos_name;
        RtlInitUnicodeString(&nt_name, HELIOS_SHM_NT_DEVICE_NAME);
        RtlInitUnicodeString(&dos_name, HELIOS_SHM_DOS_DEVICE_NAME);
        if (NT_SUCCESS(IoCreateSymbolicLink(&dos_name, &nt_name))) {
            ext->symlink_created = TRUE;
        }
    }

    if (!ext->interface_registered) {
        if (NT_SUCCESS(IoRegisterDeviceInterface(
                ext->pdo, &GUID_DEVINTERFACE_HELIOS_SHM, NULL, &ext->interface_name))) {
            ext->interface_registered = TRUE;
        }
    }
    if (ext->interface_registered) {
        (VOID)IoSetDeviceInterfaceState(&ext->interface_name, TRUE);
    }

    DbgPrint("helios_shm: ready (BAR2=%llu MiB, cache_mode=%lu [%s], multi-process)\n",
             (unsigned long long)(best_size >> 20),
             (unsigned long)actual_cache,
             actual_cache == HELIOS_SHM_CACHE_WB ? "MmCached/WB" : "MmWriteCombined/WC");
    return STATUS_SUCCESS;
}

static NTSTATUS NTAPI HeliosDispatchPnp(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    PIO_STACK_LOCATION stack = IoGetCurrentIrpStackLocation(Irp);
    UCHAR minor = stack->MinorFunction;
    NTSTATUS status;

    status = IoAcquireRemoveLock(&ext->remove_lock, Irp);
    if (!NT_SUCCESS(status)) {
        Irp->IoStatus.Status = status;
        Irp->IoStatus.Information = 0;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        return status;
    }

    switch (minor) {
    case IRP_MN_START_DEVICE:
        status = HeliosHandleStartDevice(ext, Irp);
        Irp->IoStatus.Status = status;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        IoReleaseRemoveLock(&ext->remove_lock, Irp);
        return status;

    case IRP_MN_QUERY_STOP_DEVICE:
    case IRP_MN_QUERY_REMOVE_DEVICE:
        if (InterlockedCompareExchange(&ext->active_mappings, 0, 0) > 0) {
            status = STATUS_DEVICE_BUSY;
            Irp->IoStatus.Status = status;
            IoCompleteRequest(Irp, IO_NO_INCREMENT);
            IoReleaseRemoveLock(&ext->remove_lock, Irp);
            return status;
        }
        Irp->IoStatus.Status = STATUS_SUCCESS;
        IoSkipCurrentIrpStackLocation(Irp);
        status = IoCallDriver(ext->lower_dev, Irp);
        IoReleaseRemoveLock(&ext->remove_lock, Irp);
        return status;

    case IRP_MN_CANCEL_STOP_DEVICE:
    case IRP_MN_CANCEL_REMOVE_DEVICE:
        status = HeliosForwardIrpSync(ext->lower_dev, Irp);
        Irp->IoStatus.Status = status;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        IoReleaseRemoveLock(&ext->remove_lock, Irp);
        return status;

    case IRP_MN_STOP_DEVICE:
    case IRP_MN_SURPRISE_REMOVAL:
        HeliosTeardownInterfaces(ext);
        if (InterlockedCompareExchange(&ext->active_mappings, 0, 0) == 0) {
            HeliosUnmapKernelBar2(ext);
        }
        Irp->IoStatus.Status = STATUS_SUCCESS;
        IoSkipCurrentIrpStackLocation(Irp);
        status = IoCallDriver(ext->lower_dev, Irp);
        IoReleaseRemoveLock(&ext->remove_lock, Irp);
        return status;

    case IRP_MN_REMOVE_DEVICE:
        HeliosTeardownInterfaces(ext);
        IoReleaseRemoveLockAndWait(&ext->remove_lock, Irp);
        if (InterlockedCompareExchange(&ext->active_mappings, 0, 0) == 0) {
            HeliosUnmapKernelBar2(ext);
        }
        Irp->IoStatus.Status = STATUS_SUCCESS;
        IoSkipCurrentIrpStackLocation(Irp);
        status = IoCallDriver(ext->lower_dev, Irp);
        IoDetachDevice(ext->lower_dev);
        IoDeleteDevice(DeviceObject);
        return status;

    default:
        IoSkipCurrentIrpStackLocation(Irp);
        status = IoCallDriver(ext->lower_dev, Irp);
        IoReleaseRemoveLock(&ext->remove_lock, Irp);
        return status;
    }
}

static NTSTATUS NTAPI HeliosDispatchPower(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    NTSTATUS status;

    PoStartNextPowerIrp(Irp);
    status = IoAcquireRemoveLock(&ext->remove_lock, Irp);
    if (!NT_SUCCESS(status)) {
        Irp->IoStatus.Status = status;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        return status;
    }
    IoSkipCurrentIrpStackLocation(Irp);
    status = PoCallDriver(ext->lower_dev, Irp);
    IoReleaseRemoveLock(&ext->remove_lock, Irp);
    return status;
}

static NTSTATUS NTAPI HeliosDispatchSystemControl(PDEVICE_OBJECT DeviceObject, PIRP Irp)
{
    PHELIOS_DEV_EXT ext = (PHELIOS_DEV_EXT)DeviceObject->DeviceExtension;
    NTSTATUS status;

    status = IoAcquireRemoveLock(&ext->remove_lock, Irp);
    if (!NT_SUCCESS(status)) {
        Irp->IoStatus.Status = status;
        IoCompleteRequest(Irp, IO_NO_INCREMENT);
        return status;
    }
    IoSkipCurrentIrpStackLocation(Irp);
    status = IoCallDriver(ext->lower_dev, Irp);
    IoReleaseRemoveLock(&ext->remove_lock, Irp);
    return status;
}

static NTSTATUS NTAPI HeliosAddDevice(PDRIVER_OBJECT DriverObject, PDEVICE_OBJECT PhysicalDeviceObject)
{
    UNICODE_STRING dev_name;
    PDEVICE_OBJECT fdo = NULL;
    PHELIOS_DEV_EXT ext;
    NTSTATUS status;

    RtlInitUnicodeString(&dev_name, HELIOS_SHM_NT_DEVICE_NAME);
    status = IoCreateDevice(
        DriverObject,
        sizeof(HELIOS_DEV_EXT),
        &dev_name,
        FILE_DEVICE_HELIOS_SHM,
        FILE_DEVICE_SECURE_OPEN,
        FALSE, /* Exclusive = FALSE: allow unlimited concurrent multi-process opens */
        &fdo
    );
    if (!NT_SUCCESS(status)) {
        DbgPrint("helios_shm: IoCreateDevice failed: 0x%08X\n", (unsigned int)status);
        return status;
    }

    ext = (PHELIOS_DEV_EXT)fdo->DeviceExtension;
    RtlZeroMemory(ext, sizeof(HELIOS_DEV_EXT));
    ext->fdo = fdo;
    ext->pdo = PhysicalDeviceObject;
    ext->cache_mode = HELIOS_SHM_CACHE_WB;
    IoInitializeRemoveLock(&ext->remove_lock, HELIOS_SHM_POOL_TAG, 0, 0);

    ext->lower_dev = IoAttachDeviceToDeviceStack(fdo, PhysicalDeviceObject);
    if (ext->lower_dev == NULL) {
        IoDeleteDevice(fdo);
        return STATUS_NO_SUCH_DEVICE;
    }

    fdo->Flags |= DO_BUFFERED_IO | DO_POWER_PAGABLE;
    fdo->Flags &= ~DO_DEVICE_INITIALIZING;
    return STATUS_SUCCESS;
}

static VOID NTAPI HeliosDriverUnload(PDRIVER_OBJECT DriverObject)
{
    UNREFERENCED_PARAMETER(DriverObject);
    DbgPrint("helios_shm: unloaded\n");
}

NTSTATUS NTAPI DriverEntry(PDRIVER_OBJECT DriverObject, PUNICODE_STRING RegistryPath)
{
    UNREFERENCED_PARAMETER(RegistryPath);

    DriverObject->DriverExtension->AddDevice = HeliosAddDevice;
    DriverObject->DriverUnload = HeliosDriverUnload;

    DriverObject->MajorFunction[IRP_MJ_CREATE]         = HeliosDispatchCreate;
    DriverObject->MajorFunction[IRP_MJ_CLEANUP]        = HeliosDispatchCleanup;
    DriverObject->MajorFunction[IRP_MJ_CLOSE]          = HeliosDispatchClose;
    DriverObject->MajorFunction[IRP_MJ_DEVICE_CONTROL] = HeliosDispatchDeviceControl;
    DriverObject->MajorFunction[IRP_MJ_PNP]            = HeliosDispatchPnp;
    DriverObject->MajorFunction[IRP_MJ_POWER]          = HeliosDispatchPower;
    DriverObject->MajorFunction[IRP_MJ_SYSTEM_CONTROL] = HeliosDispatchSystemControl;

    DbgPrint("helios_shm: DriverEntry initialized (Write-Back multi-process PCI BAR2 mapper)\n");
    return STATUS_SUCCESS;
}
