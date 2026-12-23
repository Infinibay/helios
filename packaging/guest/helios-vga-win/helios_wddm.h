/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_wddm.h — Clean-room, ABI-asserted WDDM 1.2 (DXGKDDI_INTERFACE_VERSION_WIN8 = 0x300E)
 * VidPN/Monitor vtable interfaces, DXGKRNL_INTERFACE, KMDDOD_INITIALIZATION_DATA,
 * compile-time ABI assertions, and self-contained DxgkInitializeDisplayOnlyDriver bootstrap.
 */

#ifndef HELIOS_WDDM_H
#define HELIOS_WDDM_H

#include "helios_wddm_types.h"

/* ------------------------------------------------------------------------- */
/* VidPN & Monitor COM-Style Kernel Interfaces                               */
/* ------------------------------------------------------------------------- */

typedef struct _DXGK_MONITORSOURCEMODESET_INTERFACE {
    NTSTATUS (APIENTRY *pfnGetNumModes)(D3DKMDT_HMONITORSOURCEMODESET, SIZE_T *);
    NTSTATUS (APIENTRY *pfnAcquirePreferredModeInfo)(D3DKMDT_HMONITORSOURCEMODESET, const D3DKMDT_MONITOR_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAcquireFirstModeInfo)(D3DKMDT_HMONITORSOURCEMODESET, const D3DKMDT_MONITOR_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAcquireNextModeInfo)(D3DKMDT_HMONITORSOURCEMODESET, const D3DKMDT_MONITOR_SOURCE_MODE *, const D3DKMDT_MONITOR_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnCreateNewModeInfo)(D3DKMDT_HMONITORSOURCEMODESET, D3DKMDT_MONITOR_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAddMode)(D3DKMDT_HMONITORSOURCEMODESET, D3DKMDT_MONITOR_SOURCE_MODE *);
    NTSTATUS (APIENTRY *pfnReleaseModeInfo)(D3DKMDT_HMONITORSOURCEMODESET, const D3DKMDT_MONITOR_SOURCE_MODE *);
} DXGK_MONITORSOURCEMODESET_INTERFACE;

typedef struct _DXGKARG_RECOMMENDMONITORMODES {
    D3DDDI_VIDEO_PRESENT_TARGET_ID             VideoPresentTargetId;
    D3DKMDT_HMONITORSOURCEMODESET              hMonitorSourceModeSet;
    const DXGK_MONITORSOURCEMODESET_INTERFACE *pMonitorSourceModeSetInterface;
} DXGKARG_RECOMMENDMONITORMODES;

typedef struct _DXGK_VIDPNTOPOLOGY_INTERFACE {
    NTSTATUS (APIENTRY *pfnGetNumPaths)(D3DKMDT_HVIDPNTOPOLOGY, SIZE_T *);
    NTSTATUS (APIENTRY *pfnGetNumPathsFromSource)(D3DKMDT_HVIDPNTOPOLOGY, D3DDDI_VIDEO_PRESENT_SOURCE_ID, SIZE_T *);
    NTSTATUS (APIENTRY *pfnEnumPathTargetsFromSource)(D3DKMDT_HVIDPNTOPOLOGY, D3DDDI_VIDEO_PRESENT_SOURCE_ID, SIZE_T, D3DDDI_VIDEO_PRESENT_TARGET_ID *);
    NTSTATUS (APIENTRY *pfnGetPathSourceFromTarget)(D3DKMDT_HVIDPNTOPOLOGY, D3DDDI_VIDEO_PRESENT_TARGET_ID, D3DDDI_VIDEO_PRESENT_SOURCE_ID *);
    NTSTATUS (APIENTRY *pfnAcquirePathInfo)(D3DKMDT_HVIDPNTOPOLOGY, D3DDDI_VIDEO_PRESENT_SOURCE_ID, D3DDDI_VIDEO_PRESENT_TARGET_ID, const D3DKMDT_VIDPN_PRESENT_PATH **);
    NTSTATUS (APIENTRY *pfnAcquireFirstPathInfo)(D3DKMDT_HVIDPNTOPOLOGY, const D3DKMDT_VIDPN_PRESENT_PATH **);
    NTSTATUS (APIENTRY *pfnAcquireNextPathInfo)(D3DKMDT_HVIDPNTOPOLOGY, const D3DKMDT_VIDPN_PRESENT_PATH *, const D3DKMDT_VIDPN_PRESENT_PATH **);
    NTSTATUS (APIENTRY *pfnUpdatePathSupportInfo)(D3DKMDT_HVIDPNTOPOLOGY, const D3DKMDT_VIDPN_PRESENT_PATH *);
    NTSTATUS (APIENTRY *pfnReleasePathInfo)(D3DKMDT_HVIDPNTOPOLOGY, const D3DKMDT_VIDPN_PRESENT_PATH *);
    NTSTATUS (APIENTRY *pfnCreateNewPathInfo)(D3DKMDT_HVIDPNTOPOLOGY, D3DKMDT_VIDPN_PRESENT_PATH **);
    NTSTATUS (APIENTRY *pfnAddPath)(D3DKMDT_HVIDPNTOPOLOGY, D3DKMDT_VIDPN_PRESENT_PATH *);
    NTSTATUS (APIENTRY *pfnRemovePath)(D3DKMDT_HVIDPNTOPOLOGY, D3DDDI_VIDEO_PRESENT_SOURCE_ID, D3DDDI_VIDEO_PRESENT_TARGET_ID);
} DXGK_VIDPNTOPOLOGY_INTERFACE;

typedef struct _DXGK_VIDPNSOURCEMODESET_INTERFACE {
    NTSTATUS (APIENTRY *pfnGetNumModes)(D3DKMDT_HVIDPNSOURCEMODESET, SIZE_T *);
    NTSTATUS (APIENTRY *pfnAcquireFirstModeInfo)(D3DKMDT_HVIDPNSOURCEMODESET, const D3DKMDT_VIDPN_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAcquireNextModeInfo)(D3DKMDT_HVIDPNSOURCEMODESET, const D3DKMDT_VIDPN_SOURCE_MODE *, const D3DKMDT_VIDPN_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAcquirePinnedModeInfo)(D3DKMDT_HVIDPNSOURCEMODESET, const D3DKMDT_VIDPN_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnReleaseModeInfo)(D3DKMDT_HVIDPNSOURCEMODESET, const D3DKMDT_VIDPN_SOURCE_MODE *);
    NTSTATUS (APIENTRY *pfnCreateNewModeInfo)(D3DKMDT_HVIDPNSOURCEMODESET, D3DKMDT_VIDPN_SOURCE_MODE **);
    NTSTATUS (APIENTRY *pfnAddMode)(D3DKMDT_HVIDPNSOURCEMODESET, D3DKMDT_VIDPN_SOURCE_MODE *);
    NTSTATUS (APIENTRY *pfnPinMode)(D3DKMDT_HVIDPNSOURCEMODESET, D3DKMDT_VIDEO_PRESENT_SOURCE_MODE_ID);
} DXGK_VIDPNSOURCEMODESET_INTERFACE;

typedef struct _DXGK_VIDPNTARGETMODESET_INTERFACE {
    NTSTATUS (APIENTRY *pfnGetNumModes)(D3DKMDT_HVIDPNTARGETMODESET, SIZE_T *);
    NTSTATUS (APIENTRY *pfnAcquireFirstModeInfo)(D3DKMDT_HVIDPNTARGETMODESET, const D3DKMDT_VIDPN_TARGET_MODE **);
    NTSTATUS (APIENTRY *pfnAcquireNextModeInfo)(D3DKMDT_HVIDPNTARGETMODESET, const D3DKMDT_VIDPN_TARGET_MODE *, const D3DKMDT_VIDPN_TARGET_MODE **);
    NTSTATUS (APIENTRY *pfnAcquirePinnedModeInfo)(D3DKMDT_HVIDPNTARGETMODESET, const D3DKMDT_VIDPN_TARGET_MODE **);
    NTSTATUS (APIENTRY *pfnReleaseModeInfo)(D3DKMDT_HVIDPNTARGETMODESET, const D3DKMDT_VIDPN_TARGET_MODE *);
    NTSTATUS (APIENTRY *pfnCreateNewModeInfo)(D3DKMDT_HVIDPNTARGETMODESET, D3DKMDT_VIDPN_TARGET_MODE **);
    NTSTATUS (APIENTRY *pfnAddMode)(D3DKMDT_HVIDPNTARGETMODESET, D3DKMDT_VIDPN_TARGET_MODE *);
    NTSTATUS (APIENTRY *pfnPinMode)(D3DKMDT_HVIDPNTARGETMODESET, D3DKMDT_VIDEO_PRESENT_TARGET_MODE_ID);
} DXGK_VIDPNTARGETMODESET_INTERFACE;

typedef struct _DXGK_VIDPN_INTERFACE {
    DXGK_VIDPN_INTERFACE_VERSION Version;
    NTSTATUS (APIENTRY *pfnGetTopology)(D3DKMDT_HVIDPN, D3DKMDT_HVIDPNTOPOLOGY *, const DXGK_VIDPNTOPOLOGY_INTERFACE **);
    NTSTATUS (APIENTRY *pfnAcquireSourceModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_SOURCE_ID, D3DKMDT_HVIDPNSOURCEMODESET *, const DXGK_VIDPNSOURCEMODESET_INTERFACE **);
    NTSTATUS (APIENTRY *pfnReleaseSourceModeSet)(D3DKMDT_HVIDPN, D3DKMDT_HVIDPNSOURCEMODESET);
    NTSTATUS (APIENTRY *pfnCreateNewSourceModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_SOURCE_ID, D3DKMDT_HVIDPNSOURCEMODESET *, const DXGK_VIDPNSOURCEMODESET_INTERFACE **);
    NTSTATUS (APIENTRY *pfnAssignSourceModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_SOURCE_ID, D3DKMDT_HVIDPNSOURCEMODESET);
    PVOID    pfnAssignMultisamplingMethodSet;
    NTSTATUS (APIENTRY *pfnAcquireTargetModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_TARGET_ID, D3DKMDT_HVIDPNTARGETMODESET *, const DXGK_VIDPNTARGETMODESET_INTERFACE **);
    NTSTATUS (APIENTRY *pfnReleaseTargetModeSet)(D3DKMDT_HVIDPN, D3DKMDT_HVIDPNTARGETMODESET);
    NTSTATUS (APIENTRY *pfnCreateNewTargetModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_TARGET_ID, D3DKMDT_HVIDPNTARGETMODESET *, const DXGK_VIDPNTARGETMODESET_INTERFACE **);
    NTSTATUS (APIENTRY *pfnAssignTargetModeSet)(D3DKMDT_HVIDPN, D3DDDI_VIDEO_PRESENT_TARGET_ID, D3DKMDT_HVIDPNTARGETMODESET);
} DXGK_VIDPN_INTERFACE;

/* ------------------------------------------------------------------------- */
/* DXGKRNL_INTERFACE & KMDDOD_INITIALIZATION_DATA (WDDM 1.2)                 */
/* ------------------------------------------------------------------------- */

typedef struct _DXGKRNL_INTERFACE {
    ULONG  Size;
    ULONG  Version;
    HANDLE DeviceHandle;

    PVOID  DxgkCbEvalAcpiMethod;
    NTSTATUS (APIENTRY *DxgkCbGetDeviceInformation)(HANDLE, PDXGK_DEVICE_INFO);
    NTSTATUS (APIENTRY *DxgkCbIndicateChildStatus)(HANDLE, PDXGK_CHILD_STATUS);
    NTSTATUS (APIENTRY *DxgkCbMapMemory)(HANDLE, PHYSICAL_ADDRESS, ULONG, BOOLEAN, BOOLEAN, MEMORY_CACHING_TYPE, PVOID *);
    BOOLEAN  (APIENTRY *DxgkCbQueueDpc)(HANDLE);
    PVOID  DxgkCbQueryServices;
    NTSTATUS (APIENTRY *DxgkCbReadDeviceSpace)(HANDLE, ULONG, PVOID, ULONG, ULONG, PULONG);
    NTSTATUS (APIENTRY *DxgkCbSynchronizeExecution)(HANDLE, DXGKCB_SYNCHRONIZE_ROUTINE, PVOID, ULONG, PBOOLEAN);
    NTSTATUS (APIENTRY *DxgkCbUnmapMemory)(HANDLE, PVOID);
    PVOID  DxgkCbWriteDeviceSpace;
    PVOID  DxgkCbIsDevicePresent;

    PVOID  DxgkCbGetHandleData;
    PVOID  DxgkCbGetHandleParent;
    PVOID  DxgkCbEnumHandleChildren;
    VOID   (APIENTRY *DxgkCbNotifyInterrupt)(HANDLE, const DXGKARGCB_NOTIFY_INTERRUPT_DATA *);
    VOID   (APIENTRY *DxgkCbNotifyDpc)(HANDLE);
    NTSTATUS (APIENTRY *DxgkCbQueryVidPnInterface)(D3DKMDT_HVIDPN, DXGK_VIDPN_INTERFACE_VERSION, const DXGK_VIDPN_INTERFACE **);
    PVOID  DxgkCbQueryMonitorInterface;
    PVOID  DxgkCbGetCaptureAddress;
    PVOID  DxgkCbLogEtwEvent;
    PVOID  DxgkCbExcludeAdapterAccess;

    /* WDDM 1.2 (WIN8) additions */
    PVOID  DxgkCbCreateContextAllocation;
    PVOID  DxgkCbDestroyContextAllocation;
    PVOID  DxgkCbSetPowerComponentActive;
    PVOID  DxgkCbSetPowerComponentIdle;
    NTSTATUS (APIENTRY *DxgkCbAcquirePostDisplayOwnership)(HANDLE, PDXGK_DISPLAY_INFORMATION);
    PVOID  DxgkCbPowerRuntimeControlRequest;
    PVOID  DxgkCbSetPowerComponentLatency;
    PVOID  DxgkCbSetPowerComponentResidency;
    PVOID  DxgkCbCompleteFStateTransition;
} DXGKRNL_INTERFACE, *PDXGKRNL_INTERFACE;

typedef struct _KMDDOD_INITIALIZATION_DATA {
    ULONG Version;
    NTSTATUS (APIENTRY *DxgkDdiAddDevice)(PDEVICE_OBJECT, PVOID *);
    NTSTATUS (APIENTRY *DxgkDdiStartDevice)(PVOID, PDXGK_START_INFO, PDXGKRNL_INTERFACE, PULONG, PULONG);
    NTSTATUS (APIENTRY *DxgkDdiStopDevice)(PVOID);
    NTSTATUS (APIENTRY *DxgkDdiRemoveDevice)(PVOID);
    NTSTATUS (APIENTRY *DxgkDdiDispatchIoRequest)(PVOID, ULONG, PVOID);
    BOOLEAN  (APIENTRY *DxgkDdiInterruptRoutine)(PVOID, ULONG);
    VOID     (APIENTRY *DxgkDdiDpcRoutine)(PVOID);
    NTSTATUS (APIENTRY *DxgkDdiQueryChildRelations)(PVOID, PDXGK_CHILD_DESCRIPTOR, ULONG);
    NTSTATUS (APIENTRY *DxgkDdiQueryChildStatus)(PVOID, PDXGK_CHILD_STATUS, BOOLEAN);
    NTSTATUS (APIENTRY *DxgkDdiQueryDeviceDescriptor)(PVOID, ULONG, PDXGK_DEVICE_DESCRIPTOR);
    NTSTATUS (APIENTRY *DxgkDdiSetPowerState)(PVOID, ULONG, DEVICE_POWER_STATE, POWER_ACTION);
    NTSTATUS (APIENTRY *DxgkDdiNotifyAcpiEvent)(PVOID, DXGK_EVENT_TYPE, ULONG, PVOID, PULONG);
    VOID     (APIENTRY *DxgkDdiResetDevice)(PVOID);
    VOID     (APIENTRY *DxgkDdiUnload)(VOID);
    NTSTATUS (APIENTRY *DxgkDdiQueryInterface)(PVOID, PVOID);
    VOID     (APIENTRY *DxgkDdiControlEtwLogging)(BOOLEAN, ULONG, UCHAR);
    NTSTATUS (APIENTRY *DxgkDdiQueryAdapterInfo)(PVOID, const DXGKARG_QUERYADAPTERINFO *);
    PVOID    DxgkDdiSetPalette;
    NTSTATUS (APIENTRY *DxgkDdiSetPointerPosition)(PVOID, const VOID *);
    NTSTATUS (APIENTRY *DxgkDdiSetPointerShape)(PVOID, const VOID *);
    NTSTATUS (APIENTRY *DxgkDdiEscape)(PVOID, const VOID *);
    PVOID    DxgkDdiCollectDbgInfo;
    NTSTATUS (APIENTRY *DxgkDdiIsSupportedVidPn)(PVOID, DXGKARG_ISSUPPORTEDVIDPN *);
    NTSTATUS (APIENTRY *DxgkDdiRecommendFunctionalVidPn)(PVOID, const DXGKARG_RECOMMENDFUNCTIONALVIDPN *);
    NTSTATUS (APIENTRY *DxgkDdiEnumVidPnCofuncModality)(PVOID, const DXGKARG_ENUMVIDPNCOFUNCMODALITY *);
    NTSTATUS (APIENTRY *DxgkDdiSetVidPnSourceVisibility)(PVOID, const DXGKARG_SETVIDPNSOURCEVISIBILITY *);
    NTSTATUS (APIENTRY *DxgkDdiCommitVidPn)(PVOID, const DXGKARG_COMMITVIDPN *);
    NTSTATUS (APIENTRY *DxgkDdiUpdateActiveVidPnPresentPath)(PVOID, const DXGKARG_UPDATEACTIVEVIDPNPRESENTPATH *);
    NTSTATUS (APIENTRY *DxgkDdiRecommendMonitorModes)(PVOID, const DXGKARG_RECOMMENDMONITORMODES *);
    NTSTATUS (APIENTRY *DxgkDdiGetScanLine)(PVOID, DXGKARG_GETSCANLINE *);
    NTSTATUS (APIENTRY *DxgkDdiQueryVidPnHWCapability)(PVOID, DXGKARG_QUERYVIDPNHWCAPABILITY *);
    NTSTATUS (APIENTRY *DxgkDdiPresentDisplayOnly)(PVOID, const DXGKARG_PRESENT_DISPLAYONLY *);
    NTSTATUS (APIENTRY *DxgkDdiStopDeviceAndReleasePostDisplayOwnership)(PVOID, D3DDDI_VIDEO_PRESENT_TARGET_ID, PDXGK_DISPLAY_INFORMATION);
    NTSTATUS (APIENTRY *DxgkDdiSystemDisplayEnable)(PVOID, D3DDDI_VIDEO_PRESENT_TARGET_ID, PDXGKARG_SYSTEM_DISPLAY_ENABLE_FLAGS, UINT *, UINT *, D3DDDIFORMAT *);
    VOID     (APIENTRY *DxgkDdiSystemDisplayWrite)(PVOID, PVOID, UINT, UINT, UINT, UINT, UINT);
    PVOID    DxgkDdiGetChildContainerId;
    NTSTATUS (APIENTRY *DxgkDdiControlInterrupt)(PVOID, DXGK_INTERRUPT_TYPE, BOOLEAN);
    PVOID    DxgkDdiSetPowerComponentFState;
    PVOID    DxgkDdiPowerRuntimeControlRequest;
    NTSTATUS (APIENTRY *DxgkDdiNotifySurpriseRemoval)(PVOID, DXGK_SURPRISE_REMOVAL_TYPE);
    PVOID    DxgkDdiPowerRuntimeSetDeviceHandle;
} KMDDOD_INITIALIZATION_DATA, *PKMDDOD_INITIALIZATION_DATA;

/* ------------------------------------------------------------------------- */
/* Compile-Time x64 ABI Layout Assertions (Zero Padding/Drift Tolerance!)    */
/* ------------------------------------------------------------------------- */

_Static_assert(sizeof(D3DKMDT_VIDEO_SIGNAL_INFO) == 56, "D3DKMDT_VIDEO_SIGNAL_INFO must be 56 B");
_Static_assert(offsetof(D3DKMDT_VIDEO_SIGNAL_INFO, PixelRate) == 40, "PixelRate offset");
_Static_assert(offsetof(D3DKMDT_VIDEO_SIGNAL_INFO, ScanLineOrdering) == 48, "ScanLineOrdering offset");
_Static_assert(sizeof(D3DKMDT_VIDPN_SOURCE_MODE) == 40, "D3DKMDT_VIDPN_SOURCE_MODE must be 40 B");
_Static_assert(sizeof(D3DKMDT_VIDPN_TARGET_MODE) == 72, "D3DKMDT_VIDPN_TARGET_MODE must be 72 B");
_Static_assert(offsetof(D3DKMDT_VIDPN_TARGET_MODE, VideoSignalInfo) == 8, "TargetMode.VideoSignalInfo offset");
_Static_assert(offsetof(D3DKMDT_VIDPN_TARGET_MODE, Preference) == 64, "TargetMode.Preference offset");
_Static_assert(sizeof(D3DKMDT_MONITOR_SOURCE_MODE) == 96, "D3DKMDT_MONITOR_SOURCE_MODE must be 96 B");
_Static_assert(offsetof(D3DKMDT_MONITOR_SOURCE_MODE, Preference) == 88, "MonitorMode.Preference offset");
_Static_assert(offsetof(DXGK_CHILD_CAPABILITIES, HpdAwareness) == 12, "HpdAwareness offset");
_Static_assert(sizeof(DXGK_CHILD_DESCRIPTOR) == 28, "DXGK_CHILD_DESCRIPTOR must be 28 B");
_Static_assert(sizeof(DXGK_DISPLAY_INFORMATION) == 32, "DXGK_DISPLAY_INFORMATION must be 32 B");
_Static_assert(offsetof(DXGK_DISPLAY_INFORMATION, PhysicAddress) == 16, "PhysicAddress offset");
_Static_assert(offsetof(DXGK_START_INFO, AdapterLuid) == 20, "AdapterLuid offset");
_Static_assert(sizeof(DXGK_DRIVERCAPS) == 544, "DXGK_DRIVERCAPS (WDDM 1.2) must be 544 B");
_Static_assert(offsetof(DXGK_DRIVERCAPS, WDDMVersion) == 336, "WDDMVersion offset");
_Static_assert(offsetof(DXGK_DRIVERCAPS, SupportNonVGA) == 536, "SupportNonVGA offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DeviceHandle) == 8, "DeviceHandle offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbGetDeviceInformation) == 24, "GetDeviceInformation offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbReadDeviceSpace) == 64, "ReadDeviceSpace offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbSynchronizeExecution) == 72, "SynchronizeExecution offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbNotifyInterrupt) == 128, "NotifyInterrupt offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbNotifyDpc) == 136, "NotifyDpc offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbQueryVidPnInterface) == 144, "QueryVidPnInterface offset");
_Static_assert(offsetof(DXGKRNL_INTERFACE, DxgkCbAcquirePostDisplayOwnership) == 216, "AcquirePostDisplayOwnership offset");
_Static_assert(sizeof(KMDDOD_INITIALIZATION_DATA) == 336, "KMDDOD_INITIALIZATION_DATA must be 336 B (0x150)");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiStartDevice) == 16, "DxgkDdiStartDevice offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiSetPointerPosition) == 0x98, "SetPointerPosition offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiSetPointerShape) == 0xA0, "SetPointerShape offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiEscape) == 0xA8, "Escape offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiGetScanLine) == 0xF0, "GetScanLine offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiPresentDisplayOnly) == 256, "PresentDisplayOnly offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiControlInterrupt) == 0x128, "ControlInterrupt offset");
_Static_assert(offsetof(KMDDOD_INITIALIZATION_DATA, DxgkDdiNotifySurpriseRemoval) == 320, "NotifySurpriseRemoval offset");
_Static_assert(sizeof(DXGKARG_GETSCANLINE) == 12, "DXGKARG_GETSCANLINE must be 12 B");
_Static_assert(offsetof(DXGKARGCB_NOTIFY_INTERRUPT_DATA, DisplayOnlyVsync) == 8, "DisplayOnlyVsync union offset");
_Static_assert(sizeof(DXGKARGCB_NOTIFY_INTERRUPT_DATA) >= 128, "DXGKARGCB_NOTIFY_INTERRUPT_DATA size");
_Static_assert(sizeof(DXGKARG_PRESENT_DISPLAYONLY) == 64, "DXGKARG_PRESENT_DISPLAYONLY must be 64 B");
_Static_assert(offsetof(DXGKARG_PRESENT_DISPLAYONLY, pDirtyRect) == 48, "pDirtyRect offset");
_Static_assert(offsetof(DXGK_VIDPN_INTERFACE, pfnGetTopology) == 8, "pfnGetTopology offset");
_Static_assert(offsetof(DXGK_VIDPN_INTERFACE, pfnAcquireTargetModeSet) == 56, "pfnAcquireTargetModeSet offset");

/* ------------------------------------------------------------------------- */
/* Self-Contained displib DxgkInitializeDisplayOnlyDriver (ntoskrnl-only)    */
/* ------------------------------------------------------------------------- */

typedef NTSTATUS (APIENTRY *PFN_DPI_INITIALIZE_DISPLAY_ONLY)(
    PDRIVER_OBJECT DriverObject,
    PUNICODE_STRING RegistryPath,
    PKMDDOD_INITIALIZATION_DATA KmdDodInitializationData
);

static inline NTSTATUS HeliosDxgkInitializeDisplayOnlyDriver(
    PDRIVER_OBJECT DriverObject,
    PUNICODE_STRING RegistryPath,
    PKMDDOD_INITIALIZATION_DATA InitData
)
{
    UNICODE_STRING drv_svc;
    UNICODE_STRING dev_name;
    PFILE_OBJECT file_obj = NULL;
    PDEVICE_OBJECT dev_obj = NULL;
    KEVENT evt;
    IO_STATUS_BLOCK iosb;
    PIRP irp;
    PFN_DPI_INITIALIZE_DISPLAY_ONLY pfn_init = NULL;
    NTSTATUS status;

    if (!DriverObject || !RegistryPath || !InitData ||
        InitData->Version < DXGKDDI_INTERFACE_VERSION_WIN8) {
        return STATUS_INVALID_PARAMETER;
    }

    /* Ensure dxgkrnl.sys is loaded (STATUS_IMAGE_ALREADY_LOADED is normal & expected). */
    RtlInitUnicodeString(
        &drv_svc,
        L"\\Registry\\Machine\\System\\CurrentControlSet\\Services\\DXGKrnl"
    );
    status = ZwLoadDriver(&drv_svc);
    if (!NT_SUCCESS(status) && status != STATUS_IMAGE_ALREADY_LOADED) {
        DbgPrint("helios_vga: ZwLoadDriver(DXGKrnl) failed: 0x%08X\n", (unsigned)status);
        return status;
    }

    RtlInitUnicodeString(&dev_name, L"\\Device\\DxgKrnl");
    status = IoGetDeviceObjectPointer(&dev_name, FILE_ALL_ACCESS, &file_obj, &dev_obj);
    if (!NT_SUCCESS(status)) {
        DbgPrint("helios_vga: IoGetDeviceObjectPointer(\\Device\\DxgKrnl) failed: 0x%08X\n",
                 (unsigned)status);
        return status;
    }

    KeInitializeEvent(&evt, NotificationEvent, FALSE);
    RtlZeroMemory(&iosb, sizeof(iosb));
    irp = IoBuildDeviceIoControlRequest(
        IOCTL_DXGKRNL_INITIALIZE_DISPLAY_ONLY,
        dev_obj,
        NULL,
        0,
        &pfn_init,
        sizeof(pfn_init),
        TRUE, /* InternalDeviceIoControl */
        &evt,
        &iosb
    );
    if (!irp) {
        ObDereferenceObject(file_obj);
        return STATUS_INSUFFICIENT_RESOURCES;
    }

    status = IoCallDriver(dev_obj, irp);
    if (status == STATUS_PENDING) {
        KeWaitForSingleObject(&evt, Executive, KernelMode, FALSE, NULL);
        status = iosb.Status;
    }

    ObDereferenceObject(file_obj);

    if (!NT_SUCCESS(status) || pfn_init == NULL) {
        DbgPrint("helios_vga: DxgKrnl KMDOD init IOCTL failed: 0x%08X (pfn=%p)\n",
                 (unsigned)status, pfn_init);
        return NT_SUCCESS(status) ? STATUS_UNSUCCESSFUL : status;
    }

    return pfn_init(DriverObject, RegistryPath, InitData);
}

#endif /* HELIOS_WDDM_H */
