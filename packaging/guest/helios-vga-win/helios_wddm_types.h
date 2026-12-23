/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * helios_wddm_types.h — Clean-room WDDM 1.2 (DXGKDDI_INTERFACE_VERSION_WIN8 = 0x300E)
 * Kernel-Mode Display-Only Driver (KMDOD) enums and data structures for MinGW-w64 & MSVC x64.
 */

#ifndef HELIOS_WDDM_TYPES_H
#define HELIOS_WDDM_TYPES_H

#include <ntddk.h>
#include <ntstatus.h>
#include <stddef.h>

#if defined(__x86_64__) && !defined(KeMemoryBarrier)
#define KeMemoryBarrier() __asm__ __volatile__("mfence" ::: "memory")
#endif

#ifndef APIENTRY
#define APIENTRY NTAPI
#endif

#ifndef NonPagedPoolNx
#define NonPagedPoolNx ((POOL_TYPE)512)
#endif

#ifndef PCI_WHICHSPACE_CONFIG
#define PCI_WHICHSPACE_CONFIG 0
#endif

#ifndef DXGK_WHICHSPACE_CONFIG
#define DXGK_WHICHSPACE_CONFIG PCI_WHICHSPACE_CONFIG
#endif

#define DXGKDDI_INTERFACE_VERSION_WIN8 0x300EU

/* Internal IOCTL sent to \Device\DxgKrnl by displib's DxgkInitializeDisplayOnlyDriver:
 * CTL_CODE(FILE_DEVICE_VIDEO [0x23], 0x10, METHOD_NEITHER [3], FILE_ANY_ACCESS [0]) */
#define IOCTL_DXGKRNL_INITIALIZE_DISPLAY_ONLY 0x00230043UL

#ifndef STATUS_IMAGE_ALREADY_LOADED
#define STATUS_IMAGE_ALREADY_LOADED                   ((NTSTATUS)0xC000010EL)
#endif
#ifndef STATUS_MONITOR_NO_DESCRIPTOR
#define STATUS_MONITOR_NO_DESCRIPTOR                  ((NTSTATUS)0xC01D0001L)
#endif
#ifndef STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA
#define STATUS_MONITOR_NO_MORE_DESCRIPTOR_DATA        ((NTSTATUS)0xC01D0008L)
#endif
#ifndef STATUS_GRAPHICS_MODE_NOT_PINNED
#define STATUS_GRAPHICS_MODE_NOT_PINNED               ((NTSTATUS)0x401E0307L)
#endif
#ifndef STATUS_GRAPHICS_DATASET_IS_EMPTY
#define STATUS_GRAPHICS_DATASET_IS_EMPTY              ((NTSTATUS)0x401E034BL)
#endif
#ifndef STATUS_GRAPHICS_NO_MORE_ELEMENTS_IN_DATASET
#define STATUS_GRAPHICS_NO_MORE_ELEMENTS_IN_DATASET   ((NTSTATUS)0x401E034CL)
#endif

#define D3DDDI_ID_UNINITIALIZED                   ((UINT)~0u)
#define D3DKMDT_DIMENSION_NOTSPECIFIED            ((UINT)~1u)
#define D3DKMDT_FREQUENCY_NOTSPECIFIED            ((UINT)~1u)
#define D3DKMDT_MACROVISION_OEMCOPYPROTECTION_SIZE 256
#define DXGK_MAX_ASYMETRICAL_PROCESSING_NODES     64
#define DXGK_ACPI_CHAIN_NOT_HANDLED               0x00000008UL

/* Basic Win32 scalar & geometry types absent from pure MinGW <ddk/wdm.h> */
#ifndef _HELIOS_WIN32_BASIC_TYPES
#define _HELIOS_WIN32_BASIC_TYPES
typedef unsigned int  UINT;
typedef unsigned long DWORD;
typedef unsigned char BYTE;
typedef int           BOOL;
typedef struct _HELIOS_POINT {
    LONG x;
    LONG y;
} HELIOS_POINT;
typedef struct _HELIOS_RECT {
    LONG left;
    LONG top;
    LONG right;
    LONG bottom;
} HELIOS_RECT;
#endif

typedef UINT D3DDDI_VIDEO_PRESENT_SOURCE_ID;
typedef UINT D3DDDI_VIDEO_PRESENT_TARGET_ID;
typedef UINT D3DKMDT_VIDEO_PRESENT_SOURCE_MODE_ID;
typedef UINT D3DKMDT_VIDEO_PRESENT_TARGET_MODE_ID;
typedef UINT D3DKMDT_MONITOR_SOURCE_MODE_ID;

/* Opaque WDDM VidPN / Monitor handles */
typedef struct D3DKMDT_HVIDPN__                  *D3DKMDT_HVIDPN;
typedef struct D3DKMDT_HVIDPNTOPOLOGY__          *D3DKMDT_HVIDPNTOPOLOGY;
typedef struct D3DKMDT_HVIDPNSOURCEMODESET__     *D3DKMDT_HVIDPNSOURCEMODESET;
typedef struct D3DKMDT_HVIDPNTARGETMODESET__     *D3DKMDT_HVIDPNTARGETMODESET;
typedef struct D3DKMDT_HMONITORSOURCEMODESET__   *D3DKMDT_HMONITORSOURCEMODESET;

/* ------------------------------------------------------------------------- */
/* Core D3D / WDDM Enums                                                     */
/* ------------------------------------------------------------------------- */

typedef enum _D3DDDIFORMAT {
    D3DDDIFMT_UNKNOWN    = 0,
    D3DDDIFMT_R8G8B8     = 20,
    D3DDDIFMT_A8R8G8B8   = 21,
    D3DDDIFMT_X8R8G8B8   = 22,
    D3DDDIFMT_R5G6B5     = 23,
    D3DDDIFMT_A8B8G8R8   = 32,
    D3DDDIFMT_X8B8G8R8   = 33,
    D3DDDIFMT_FORCE_UINT = 0x7fffffff
} D3DDDIFORMAT;

typedef struct _D3DDDI_RATIONAL {
    UINT Numerator;
    UINT Denominator;
} D3DDDI_RATIONAL;

typedef enum _D3DDDI_VIDEO_SIGNAL_SCANLINE_ORDERING {
    D3DDDI_VSSLO_UNINITIALIZED              = 0,
    D3DDDI_VSSLO_PROGRESSIVE                = 1,
    D3DDDI_VSSLO_INTERLACED_UPPERFIELDFIRST = 2,
    D3DDDI_VSSLO_INTERLACED_LOWERFIELDFIRST = 3,
    D3DDDI_VSSLO_OTHER                      = 255
} D3DDDI_VIDEO_SIGNAL_SCANLINE_ORDERING;

typedef enum _D3DDDI_GAMMARAMP_TYPE {
    D3DDDI_GAMMARAMP_UNINITIALIZED = 0,
    D3DDDI_GAMMARAMP_DEFAULT       = 1,
    D3DDDI_GAMMARAMP_RGB256x3x16   = 2,
    D3DDDI_GAMMARAMP_DXGI_1        = 3
} D3DDDI_GAMMARAMP_TYPE;

typedef enum _D3DKMDT_VIDEO_OUTPUT_TECHNOLOGY {
    D3DKMDT_VOT_UNINITIALIZED        = -2,
    D3DKMDT_VOT_OTHER                = -1,
    D3DKMDT_VOT_HD15                 = 0,
    D3DKMDT_VOT_DVI                  = 4,
    D3DKMDT_VOT_HDMI                 = 5,
    D3DKMDT_VOT_DISPLAYPORT_EXTERNAL = 10,
    D3DKMDT_VOT_INTERNAL             = (int)0x80000000
} D3DKMDT_VIDEO_OUTPUT_TECHNOLOGY;

typedef enum _D3DKMDT_MONITOR_ORIENTATION_AWARENESS {
    D3DKMDT_MOA_UNINITIALIZED = 0,
    D3DKMDT_MOA_NONE          = 1,
    D3DKMDT_MOA_POLLED        = 2,
    D3DKMDT_MOA_INTERRUPTIBLE = 3
} D3DKMDT_MONITOR_ORIENTATION_AWARENESS;

typedef enum _DXGK_CHILD_DEVICE_HPD_AWARENESS {
    HpdAwarenessUninitialized   = 0,
    HpdAwarenessAlwaysConnected = 1,
    HpdAwarenessNone            = 2,
    HpdAwarenessPolled          = 3,
    HpdAwarenessInterruptible   = 4
} DXGK_CHILD_DEVICE_HPD_AWARENESS;

typedef enum _DXGK_CHILD_DEVICE_TYPE {
    TypeUninitialized     = 0,
    TypeVideoOutput       = 1,
    TypeOther             = 2,
    TypeIntegratedDisplay = 3
} DXGK_CHILD_DEVICE_TYPE;

typedef enum _DXGK_CHILD_STATUS_TYPE {
    StatusUninitialized = 0,
    StatusConnection    = 1,
    StatusRotation      = 2
} DXGK_CHILD_STATUS_TYPE;

typedef enum _DXGK_EVENT_TYPE {
    DxgkUndefinedEvent   = 0,
    DxgkAcpiEvent        = 1,
    DxgkPowerStateEvent  = 2,
    DxgkDockingEvent     = 3,
    DxgkChainedAcpiEvent = 4
} DXGK_EVENT_TYPE;

typedef enum _DXGK_SURPRISE_REMOVAL_TYPE {
    DxgkRemovalHibernation = 0,
    DxgkRemovalPnPNotify   = 1
} DXGK_SURPRISE_REMOVAL_TYPE;

typedef enum _DXGK_QUERYADAPTERINFOTYPE {
    DXGKQAITYPE_UMDRIVERPRIVATE    = 0,
    DXGKQAITYPE_DRIVERCAPS         = 1,
    DXGKQAITYPE_QUERYSEGMENT       = 2,
    DXGKQAITYPE_RESERVED           = 3,
    DXGKQAITYPE_QUERYSEGMENT2      = 4,
    DXGKQAITYPE_QUERYSEGMENT3      = 5,
    DXGKQAITYPE_NUMPOWERCOMPONENTS = 6,
    DXGKQAITYPE_POWERCOMPONENTINFO = 7,
    DXGKQAITYPE_PREFERREDGPUNODE   = 8
} DXGK_QUERYADAPTERINFOTYPE;

typedef enum _DXGK_WDDMVERSION {
    DXGKDDI_WDDMv1   = 0x1000,
    DXGKDDI_WDDMv1_2 = 0x1200,
    DXGKDDI_WDDMv1_3 = 0x1300
} DXGK_WDDMVERSION;

typedef enum _DXGK_VIDPN_INTERFACE_VERSION {
    DXGK_VIDPN_INTERFACE_VERSION_UNINITIALIZED = 0,
    DXGK_VIDPN_INTERFACE_VERSION_V1            = 1
} DXGK_VIDPN_INTERFACE_VERSION;

typedef enum _D3DKMDT_VIDEO_SIGNAL_STANDARD {
    D3DKMDT_VSS_UNINITIALIZED = 0,
    D3DKMDT_VSS_VESA_DMT      = 1,
    D3DKMDT_VSS_VESA_GTF      = 2,
    D3DKMDT_VSS_VESA_CVT      = 3,
    D3DKMDT_VSS_OTHER         = 255
} D3DKMDT_VIDEO_SIGNAL_STANDARD;

typedef enum _D3DKMDT_VIDPN_SOURCE_MODE_TYPE {
    D3DKMDT_RMT_UNINITIALIZED = 0,
    D3DKMDT_RMT_GRAPHICS      = 1,
    D3DKMDT_RMT_TEXT          = 2
} D3DKMDT_VIDPN_SOURCE_MODE_TYPE;

typedef enum _D3DKMDT_TEXT_RENDERING_FORMAT {
    D3DKMDT_TRF_UNINITIALIZED = 0
} D3DKMDT_TEXT_RENDERING_FORMAT;

typedef enum _D3DKMDT_COLOR_BASIS {
    D3DKMDT_CB_UNINITIALIZED = 0,
    D3DKMDT_CB_INTENSITY     = 1,
    D3DKMDT_CB_SRGB          = 2,
    D3DKMDT_CB_SCRGB         = 3,
    D3DKMDT_CB_YCBCR         = 4,
    D3DKMDT_CB_YPBPR         = 5
} D3DKMDT_COLOR_BASIS;

typedef enum _D3DKMDT_PIXEL_VALUE_ACCESS_MODE {
    D3DKMDT_PVAM_UNINITIALIZED   = 0,
    D3DKMDT_PVAM_DIRECT          = 1,
    D3DKMDT_PVAM_PRESETPALETTE   = 2,
    D3DKMDT_PVAM_SETTABLEPALETTE = 3
} D3DKMDT_PIXEL_VALUE_ACCESS_MODE;

typedef enum _D3DKMDT_MODE_PREFERENCE {
    D3DKMDT_MP_UNINITIALIZED = 0,
    D3DKMDT_MP_PREFERRED     = 1,
    D3DKMDT_MP_NOTPREFERRED  = 2
} D3DKMDT_MODE_PREFERENCE;

typedef enum _D3DKMDT_MONITOR_CAPABILITIES_ORIGIN {
    D3DKMDT_MCO_UNINITIALIZED                      = 0,
    D3DKMDT_MCO_DEFAULTMONITORPROFILE              = 1,
    D3DKMDT_MCO_MONITORDESCRIPTOR                  = 2,
    D3DKMDT_MCO_MONITORDESCRIPTOR_REGISTRYOVERRIDE = 3,
    D3DKMDT_MCO_SPECIFICCAP_REGISTRYOVERRIDE       = 4,
    D3DKMDT_MCO_DRIVER                             = 5
} D3DKMDT_MONITOR_CAPABILITIES_ORIGIN;

typedef enum _D3DKMDT_ENUMCOFUNCMODALITY_PIVOT_TYPE {
    D3DKMDT_EPT_UNINITIALIZED = 0,
    D3DKMDT_EPT_VIDPNSOURCE   = 1,
    D3DKMDT_EPT_VIDPNTARGET   = 2,
    D3DKMDT_EPT_SCALING       = 3,
    D3DKMDT_EPT_ROTATION      = 4,
    D3DKMDT_EPT_NOPIVOT       = 5
} D3DKMDT_ENUMCOFUNCMODALITY_PIVOT_TYPE;

typedef enum _D3DKMDT_VIDPN_PRESENT_PATH_IMPORTANCE {
    D3DKMDT_VPPI_UNINITIALIZED = 0,
    D3DKMDT_VPPI_PRIMARY       = 1,
    D3DKMDT_VPPI_SECONDARY     = 2
} D3DKMDT_VIDPN_PRESENT_PATH_IMPORTANCE;

typedef enum _D3DKMDT_VIDPN_PRESENT_PATH_SCALING {
    D3DKMDT_VPPS_UNINITIALIZED          = 0,
    D3DKMDT_VPPS_IDENTITY               = 1,
    D3DKMDT_VPPS_CENTERED               = 2,
    D3DKMDT_VPPS_STRETCHED              = 3,
    D3DKMDT_VPPS_ASPECTRATIOCENTEREDMAX = 4,
    D3DKMDT_VPPS_CUSTOM                 = 5,
    D3DKMDT_VPPS_UNPINNED               = 254,
    D3DKMDT_VPPS_NOTSPECIFIED           = 255
} D3DKMDT_VIDPN_PRESENT_PATH_SCALING;

typedef enum _D3DKMDT_VIDPN_PRESENT_PATH_ROTATION {
    D3DKMDT_VPPR_UNINITIALIZED = 0,
    D3DKMDT_VPPR_IDENTITY      = 1,
    D3DKMDT_VPPR_ROTATE90      = 2,
    D3DKMDT_VPPR_ROTATE180     = 3,
    D3DKMDT_VPPR_ROTATE270     = 4,
    D3DKMDT_VPPR_UNPINNED      = 254,
    D3DKMDT_VPPR_NOTSPECIFIED  = 255
} D3DKMDT_VIDPN_PRESENT_PATH_ROTATION;

typedef enum _D3DKMDT_VIDPN_PRESENT_PATH_CONTENT {
    D3DKMDT_VPPC_UNINITIALIZED = 0,
    D3DKMDT_VPPC_GRAPHICS      = 1,
    D3DKMDT_VPPC_VIDEO         = 2,
    D3DKMDT_VPPC_NOTSPECIFIED  = 255
} D3DKMDT_VIDPN_PRESENT_PATH_CONTENT;

typedef enum _D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_TYPE {
    D3DKMDT_VPPMT_UNINITIALIZED           = 0,
    D3DKMDT_VPPMT_NOPROTECTION            = 1,
    D3DKMDT_VPPMT_MACROVISION_APSTRIGGER  = 2,
    D3DKMDT_VPPMT_MACROVISION_FULLSUPPORT = 3
} D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_TYPE;

typedef enum _D3DKMDT_MONITOR_CONNECTIVITY_CHECKS {
    D3DKMDT_MCC_UNINITIALIZED = 0,
    D3DKMDT_MCC_IGNORE        = 1,
    D3DKMDT_MCC_ENFORCE       = 2
} D3DKMDT_MONITOR_CONNECTIVITY_CHECKS;

typedef enum _DXGK_RECOMMENDFUNCTIONALVIDPN_REASON {
    DXGK_RFVR_UNINITIALIZED = 0,
    DXGK_RFVR_HOTKEY        = 1,
    DXGK_RFVR_USERMODE      = 2,
    DXGK_RFVR_FIRMWARE      = 3
} DXGK_RECOMMENDFUNCTIONALVIDPN_REASON;

typedef enum _D3DKMDT_GRAPHICS_PREEMPTION_GRANULARITY {
    D3DKMDT_GRAPHICS_PREEMPTION_NONE = 0
} D3DKMDT_GRAPHICS_PREEMPTION_GRANULARITY;

typedef enum _D3DKMDT_COMPUTE_PREEMPTION_GRANULARITY {
    D3DKMDT_COMPUTE_PREEMPTION_NONE = 0
} D3DKMDT_COMPUTE_PREEMPTION_GRANULARITY;

/* ------------------------------------------------------------------------- */
/* Core WDDM 1.2 Data Structures (x64 ABI Verified)                          */
/* ------------------------------------------------------------------------- */

typedef struct _D3DKMDT_2DREGION {
    UINT cx;
    UINT cy;
} D3DKMDT_2DREGION;

typedef struct _D3DKMDT_2DOFFSET {
    INT cx;
    INT cy;
} D3DKMDT_2DOFFSET;

typedef struct _D3DKMDT_COLOR_COEFF_DYNAMIC_RANGES {
    UINT FirstChannel;
    UINT SecondChannel;
    UINT ThirdChannel;
    UINT FourthChannel;
} D3DKMDT_COLOR_COEFF_DYNAMIC_RANGES;

typedef struct _D3DKMDT_VIDEO_SIGNAL_INFO {
    D3DKMDT_VIDEO_SIGNAL_STANDARD         VideoStandard;
    D3DKMDT_2DREGION                      TotalSize;
    D3DKMDT_2DREGION                      ActiveSize;
    D3DDDI_RATIONAL                       VSyncFreq;
    D3DDDI_RATIONAL                       HSyncFreq;
    SIZE_T                                PixelRate;
    D3DDDI_VIDEO_SIGNAL_SCANLINE_ORDERING ScanLineOrdering;
} D3DKMDT_VIDEO_SIGNAL_INFO;

typedef struct _D3DKMDT_GRAPHICS_RENDERING_FORMAT {
    D3DKMDT_2DREGION                PrimSurfSize;
    D3DKMDT_2DREGION                VisibleRegionSize;
    DWORD                           Stride;
    D3DDDIFORMAT                    PixelFormat;
    D3DKMDT_COLOR_BASIS             ColorBasis;
    D3DKMDT_PIXEL_VALUE_ACCESS_MODE PixelValueAccessMode;
} D3DKMDT_GRAPHICS_RENDERING_FORMAT;

typedef struct _D3DKMDT_VIDPN_SOURCE_MODE {
    D3DKMDT_VIDEO_PRESENT_SOURCE_MODE_ID Id;
    D3DKMDT_VIDPN_SOURCE_MODE_TYPE       Type;
    union {
        D3DKMDT_GRAPHICS_RENDERING_FORMAT Graphics;
        D3DKMDT_TEXT_RENDERING_FORMAT     Text;
    } Format;
} D3DKMDT_VIDPN_SOURCE_MODE;

typedef struct _D3DKMDT_VIDPN_TARGET_MODE {
    D3DKMDT_VIDEO_PRESENT_TARGET_MODE_ID Id;
    D3DKMDT_VIDEO_SIGNAL_INFO            VideoSignalInfo;
    D3DKMDT_MODE_PREFERENCE              Preference;
} D3DKMDT_VIDPN_TARGET_MODE;

typedef struct _D3DKMDT_MONITOR_SOURCE_MODE {
    D3DKMDT_MONITOR_SOURCE_MODE_ID      Id;
    D3DKMDT_VIDEO_SIGNAL_INFO           VideoSignalInfo;
    D3DKMDT_COLOR_BASIS                 ColorBasis;
    D3DKMDT_COLOR_COEFF_DYNAMIC_RANGES  ColorCoeffDynamicRanges;
    D3DKMDT_MONITOR_CAPABILITIES_ORIGIN Origin;
    D3DKMDT_MODE_PREFERENCE             Preference;
} D3DKMDT_MONITOR_SOURCE_MODE;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH_SCALING_SUPPORT {
    UINT Identity               : 1;
    UINT Centered               : 1;
    UINT Stretched              : 1;
    UINT AspectRatioCenteredMax : 1;
    UINT Custom                 : 1;
} D3DKMDT_VIDPN_PRESENT_PATH_SCALING_SUPPORT;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH_ROTATION_SUPPORT {
    UINT Identity  : 1;
    UINT Rotate90  : 1;
    UINT Rotate180 : 1;
    UINT Rotate270 : 1;
} D3DKMDT_VIDPN_PRESENT_PATH_ROTATION_SUPPORT;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH_TRANSFORMATION {
    D3DKMDT_VIDPN_PRESENT_PATH_SCALING          Scaling;
    D3DKMDT_VIDPN_PRESENT_PATH_SCALING_SUPPORT  ScalingSupport;
    D3DKMDT_VIDPN_PRESENT_PATH_ROTATION         Rotation;
    D3DKMDT_VIDPN_PRESENT_PATH_ROTATION_SUPPORT RotationSupport;
} D3DKMDT_VIDPN_PRESENT_PATH_TRANSFORMATION;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_SUPPORT {
    UINT NoProtection          : 1;
    UINT MacroVisionApsTrigger : 1;
    UINT MacroVisionFull       : 1;
    UINT Reserved              : 29;
} D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_SUPPORT;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION {
    D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_TYPE    CopyProtectionType;
    UINT                                              APSTriggerBits;
    BYTE                                              OEMCopyProtection[D3DKMDT_MACROVISION_OEMCOPYPROTECTION_SIZE];
    D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION_SUPPORT CopyProtectionSupport;
} D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION;

typedef struct _D3DKMDT_GAMMA_RAMP {
    D3DDDI_GAMMARAMP_TYPE Type;
    SIZE_T                DataSize;
    union {
        VOID *pRaw;
    } Data;
} D3DKMDT_GAMMA_RAMP;

typedef struct _D3DKMDT_VIDPN_PRESENT_PATH {
    D3DDDI_VIDEO_PRESENT_SOURCE_ID            VidPnSourceId;
    D3DDDI_VIDEO_PRESENT_TARGET_ID            VidPnTargetId;
    D3DKMDT_VIDPN_PRESENT_PATH_IMPORTANCE     ImportanceOrdinal;
    D3DKMDT_VIDPN_PRESENT_PATH_TRANSFORMATION ContentTransformation;
    D3DKMDT_2DOFFSET                          VisibleFromActiveTLOffset;
    D3DKMDT_2DOFFSET                          VisibleFromActiveBROffset;
    D3DKMDT_COLOR_BASIS                       VidPnTargetColorBasis;
    D3DKMDT_COLOR_COEFF_DYNAMIC_RANGES        VidPnTargetColorCoeffDynamicRanges;
    D3DKMDT_VIDPN_PRESENT_PATH_CONTENT        Content;
    D3DKMDT_VIDPN_PRESENT_PATH_COPYPROTECTION CopyProtection;
    D3DKMDT_GAMMA_RAMP                        GammaRamp;
} D3DKMDT_VIDPN_PRESENT_PATH;

typedef struct _DXGK_START_INFO {
    ULONG RequiredDmaQueueEntry;
    GUID  AdapterGuid;
    LUID  AdapterLuid;
} DXGK_START_INFO, *PDXGK_START_INFO;

typedef struct _DXGK_DEVICE_INFO {
    PVOID             MiniportDeviceContext;
    PDEVICE_OBJECT    PhysicalDeviceObject;
    UNICODE_STRING    DeviceRegistryPath;
    PCM_RESOURCE_LIST TranslatedResourceList;
    LARGE_INTEGER     SystemMemorySize;
    PHYSICAL_ADDRESS  HighestPhysicalAddress;
    PHYSICAL_ADDRESS  AgpApertureBase;
    SIZE_T            AgpApertureSize;
    ULONG             DockingState;
} DXGK_DEVICE_INFO, *PDXGK_DEVICE_INFO;

typedef struct _DXGK_VIDEO_OUTPUT_CAPABILITIES {
    D3DKMDT_VIDEO_OUTPUT_TECHNOLOGY       InterfaceTechnology;
    D3DKMDT_MONITOR_ORIENTATION_AWARENESS MonitorOrientationAwareness;
    BOOLEAN                               SupportsSdtvModes;
} DXGK_VIDEO_OUTPUT_CAPABILITIES;

typedef struct _DXGK_INTEGRATED_DISPLAY_CHILD {
    D3DKMDT_VIDEO_OUTPUT_TECHNOLOGY InterfaceTechnology;
    USHORT                          DescriptorLength;
} DXGK_INTEGRATED_DISPLAY_CHILD;

typedef struct _DXGK_CHILD_CAPABILITIES {
    union {
        DXGK_VIDEO_OUTPUT_CAPABILITIES VideoOutput;
        struct { UINT MustBeZero; }    Other;
        DXGK_INTEGRATED_DISPLAY_CHILD  IntegratedDisplayChild;
    } Type;
    DXGK_CHILD_DEVICE_HPD_AWARENESS HpdAwareness;
} DXGK_CHILD_CAPABILITIES;

typedef struct _DXGK_CHILD_DESCRIPTOR {
    DXGK_CHILD_DEVICE_TYPE  ChildDeviceType;
    DXGK_CHILD_CAPABILITIES ChildCapabilities;
    ULONG                   AcpiUid;
    ULONG                   ChildUid;
} DXGK_CHILD_DESCRIPTOR, *PDXGK_CHILD_DESCRIPTOR;

typedef struct _DXGK_CHILD_STATUS {
    DXGK_CHILD_STATUS_TYPE Type;
    ULONG                  ChildUid;
    union {
        struct { BOOLEAN Connected; } HotPlug;
        struct { UCHAR   Angle;     } Rotation;
    };
} DXGK_CHILD_STATUS, *PDXGK_CHILD_STATUS;

typedef struct _DXGK_DEVICE_DESCRIPTOR {
    ULONG DescriptorOffset;
    ULONG DescriptorLength;
    PVOID DescriptorBuffer;
} DXGK_DEVICE_DESCRIPTOR, *PDXGK_DEVICE_DESCRIPTOR;

typedef struct _DXGK_DISPLAY_INFORMATION {
    UINT                           Width;
    UINT                           Height;
    UINT                           Pitch;
    D3DDDIFORMAT                   ColorFormat;
    PHYSICAL_ADDRESS               PhysicAddress;
    D3DDDI_VIDEO_PRESENT_TARGET_ID TargetId;
    ULONG                          AcpiId;
} DXGK_DISPLAY_INFORMATION, *PDXGK_DISPLAY_INFORMATION;

typedef struct _D3DKMT_MOVE_RECT {
    HELIOS_POINT SourcePoint;
    HELIOS_RECT  DestRect;
} D3DKMT_MOVE_RECT;

typedef struct _D3DKMT_PRESENT_DISPLAY_ONLY_FLAGS {
    union {
        struct {
            UINT Rotate   : 1;
            UINT Reserved : 31;
        };
        UINT Value;
    };
} D3DKMT_PRESENT_DISPLAY_ONLY_FLAGS;

typedef struct _DXGKARGCB_PRESENT_DISPLAYONLY_PROGRESS {
    D3DDDI_VIDEO_PRESENT_SOURCE_ID VidPnSourceId;
    UINT                           ProgressId;
} DXGKARGCB_PRESENT_DISPLAYONLY_PROGRESS;

typedef VOID (APIENTRY *DXGKCB_PRESENT_DISPLAYONLY_PROGRESS)(
    HANDLE DeviceHandle,
    const DXGKARGCB_PRESENT_DISPLAYONLY_PROGRESS *pProgressInfo
);

typedef struct _DXGKARG_PRESENT_DISPLAYONLY {
    D3DDDI_VIDEO_PRESENT_SOURCE_ID      VidPnSourceId;
    VOID                               *pSource;
    ULONG                               BytesPerPixel;
    LONG                                Pitch;
    D3DKMT_PRESENT_DISPLAY_ONLY_FLAGS   Flags;
    ULONG                               NumMoves;
    D3DKMT_MOVE_RECT                   *pMoves;
    ULONG                               NumDirtyRects;
    HELIOS_RECT                        *pDirtyRect;
    DXGKCB_PRESENT_DISPLAYONLY_PROGRESS pfnPresentDisplayOnlyProgress;
} DXGKARG_PRESENT_DISPLAYONLY;

typedef struct _DXGKARG_COMMITVIDPN_FLAGS {
    UINT PathPowerTransition : 1;
    UINT PathPoweredOff      : 1;
    UINT Reserved            : 30;
} DXGKARG_COMMITVIDPN_FLAGS;

typedef struct _DXGKARG_COMMITVIDPN {
    D3DKMDT_HVIDPN                      hFunctionalVidPn;
    D3DDDI_VIDEO_PRESENT_SOURCE_ID      AffectedVidPnSourceId;
    D3DKMDT_MONITOR_CONNECTIVITY_CHECKS MonitorConnectivityChecks;
    HANDLE                              hPrimaryAllocation;
    DXGKARG_COMMITVIDPN_FLAGS           Flags;
} DXGKARG_COMMITVIDPN;

typedef struct _DXGK_ENUM_PIVOT {
    D3DDDI_VIDEO_PRESENT_SOURCE_ID VidPnSourceId;
    D3DDDI_VIDEO_PRESENT_TARGET_ID VidPnTargetId;
} DXGK_ENUM_PIVOT;

typedef struct _DXGKARG_ENUMVIDPNCOFUNCMODALITY {
    D3DKMDT_HVIDPN                        hConstrainingVidPn;
    D3DKMDT_ENUMCOFUNCMODALITY_PIVOT_TYPE EnumPivotType;
    DXGK_ENUM_PIVOT                       EnumPivot;
} DXGKARG_ENUMVIDPNCOFUNCMODALITY;

typedef struct _DXGKARG_RECOMMENDFUNCTIONALVIDPN {
    UINT                                  NumberOfVidPnTargets;
    const D3DDDI_VIDEO_PRESENT_TARGET_ID *pVidPnTargetPrioritizationVector;
    D3DKMDT_HVIDPN                        hRecommendedFunctionalVidPn;
    DXGK_RECOMMENDFUNCTIONALVIDPN_REASON  RequestReason;
    VOID                                 *pPrivateDriverData;
    UINT                                  PrivateDriverDataSize;
} DXGKARG_RECOMMENDFUNCTIONALVIDPN;

typedef struct _DXGKARG_ISSUPPORTEDVIDPN {
    D3DKMDT_HVIDPN hDesiredVidPn;
    BOOLEAN        IsVidPnSupported;
} DXGKARG_ISSUPPORTEDVIDPN;

typedef struct _DXGKARG_QUERYADAPTERINFO {
    DXGK_QUERYADAPTERINFOTYPE Type;
    VOID                     *pInputData;
    UINT                      InputDataSize;
    VOID                     *pOutputData;
    UINT                      OutputDataSize;
} DXGKARG_QUERYADAPTERINFO;

typedef struct _DXGKARG_SETVIDPNSOURCEVISIBILITY {
    D3DDDI_VIDEO_PRESENT_SOURCE_ID VidPnSourceId;
    BOOLEAN                        Visible;
} DXGKARG_SETVIDPNSOURCEVISIBILITY;

typedef struct _DXGKARG_UPDATEACTIVEVIDPNPRESENTPATH {
    D3DKMDT_VIDPN_PRESENT_PATH VidPnPresentPathInfo;
} DXGKARG_UPDATEACTIVEVIDPNPRESENTPATH;

typedef struct _D3DKMDT_VIDPN_HW_CAPABILITY {
    UINT DriverRotation             : 1;
    UINT DriverScaling              : 1;
    UINT DriverCloning              : 1;
    UINT DriverColorConvert         : 1;
    UINT DriverLinkedAdapaterOutput : 1;
    UINT DriverRemoteDisplay        : 1;
    UINT Reserved                   : 26;
} D3DKMDT_VIDPN_HW_CAPABILITY;

typedef struct _DXGKARG_QUERYVIDPNHWCAPABILITY {
    D3DKMDT_HVIDPN                 hFunctionalVidPn;
    D3DDDI_VIDEO_PRESENT_SOURCE_ID SourceId;
    D3DDDI_VIDEO_PRESENT_TARGET_ID TargetId;
    D3DKMDT_VIDPN_HW_CAPABILITY    VidPnHWCaps;
} DXGKARG_QUERYVIDPNHWCAPABILITY;

typedef struct _DXGKARG_SYSTEM_DISPLAY_ENABLE_FLAGS {
    union {
        struct { UINT Reserved : 32; };
        UINT Value;
    };
} DXGKARG_SYSTEM_DISPLAY_ENABLE_FLAGS, *PDXGKARG_SYSTEM_DISPLAY_ENABLE_FLAGS;

typedef struct _DXGK_POINTERFLAGS {
    union {
        struct {
            UINT Monochrome  : 1;
            UINT Color       : 1;
            UINT MaskedColor : 1;
            UINT Reserved    : 29;
        };
        UINT Value;
    };
} DXGK_POINTERFLAGS;

typedef struct _DXGK_GPUENGINETOPOLOGY {
    UINT NbAsymetricProcessingNodes;
    UINT Reserved[DXGK_MAX_ASYMETRICAL_PROCESSING_NODES];
} DXGK_GPUENGINETOPOLOGY;

typedef struct _DXGK_VIRTUALADDRESSCAPS_DEPRECATED {
    UINT Value;
    UINT VirtualAddressBitCount;
    UINT PageTableCoverageBitCount;
    UINT PageDirectoryEntrySize;
    UINT PageDirectorySegment;
    UINT PageTableSegment;
    UINT IdealGPUPageSize;
} DXGK_VIRTUALADDRESSCAPS_DEPRECATED;

typedef struct _DXGK_DMABUFFERCAPS_DEPRECATED {
    struct {
        UINT Size;
        UINT PrivateDriverDataSize;
        UINT SegmentId;
        UINT Reserved1;
        UINT Reserved[16];
    } PresentDmaBuffer;
    struct {
        UINT Size;
        UINT PrivateDriverDataSize;
        UINT SegmentId;
        UINT Reserved1;
        UINT Reserved[16];
    } PagingDmaBuffer;
} DXGK_DMABUFFERCAPS_DEPRECATED;

typedef struct _D3DKMDT_PREEMPTION_CAPS {
    D3DKMDT_GRAPHICS_PREEMPTION_GRANULARITY GraphicsPreemptionGranularity;
    D3DKMDT_COMPUTE_PREEMPTION_GRANULARITY  ComputePreemptionGranularity;
} D3DKMDT_PREEMPTION_CAPS;

/* WDDM 1.2 DXGK_DRIVERCAPS (DXGKDDI_INTERFACE_VERSION_WIN8) */
typedef struct _DXGK_DRIVERCAPS {
    PHYSICAL_ADDRESS                   HighestAcceptableAddress;
    UINT                               MaxAllocationListSlotId;
    SIZE_T                             ApertureSegmentCommitLimit;
    UINT                               MaxPointerWidth;
    UINT                               MaxPointerHeight;
    DXGK_POINTERFLAGS                  PointerCaps;
    UINT                               InterruptMessageNumber;
    UINT                               NumberOfSwizzlingRanges;
    UINT                               MaxOverlays;
    UINT                               GammaRampCaps;
    UINT                               PresentationCaps;
    UINT                               MaxQueuedFlipOnVSync;
    UINT                               FlipCaps;
    UINT                               SchedulingCaps;
    struct { UINT Value; UINT PagingNode; } MemoryManagementCaps;
    DXGK_GPUENGINETOPOLOGY             GpuEngineTopology;
    DXGK_WDDMVERSION                   WDDMVersion;
    DXGK_VIRTUALADDRESSCAPS_DEPRECATED Reserved;
    DXGK_DMABUFFERCAPS_DEPRECATED      Reserved1;
    D3DKMDT_PREEMPTION_CAPS            PreemptionCaps;
    BOOLEAN                            SupportNonVGA;
    BOOLEAN                            SupportSmoothRotation;
    BOOLEAN                            SupportPerEngineTDR;
    BOOLEAN                            SupportDirectFlip;
    BOOLEAN                            SupportMultiPlaneOverlay;
    BOOLEAN                            SupportRuntimePowerManagement;
    BOOLEAN                            SupportSurpriseRemovalInHibernation;
} DXGK_DRIVERCAPS;

typedef enum _DXGK_INTERRUPT_TYPE {
    DXGK_INTERRUPT_DMA_COMPLETED               = 1,
    DXGK_INTERRUPT_DMA_PREEMPTED               = 2,
    DXGK_INTERRUPT_CRTC_VSYNC                  = 3,
    DXGK_INTERRUPT_DMA_FAULTED                 = 4,
    DXGK_INTERRUPT_DISPLAYONLY_VSYNC           = 5,
    DXGK_INTERRUPT_DISPLAYONLY_PRESENT_PROGRESS = 6
} DXGK_INTERRUPT_TYPE;

typedef struct _DXGKARG_GETSCANLINE {
    D3DDDI_VIDEO_PRESENT_TARGET_ID VidPnTargetId;
    BOOLEAN                        InVerticalBlank;
    UINT                           ScanLine;
} DXGKARG_GETSCANLINE;

typedef struct _DXGKARGCB_NOTIFY_INTERRUPT_DATA {
    DXGK_INTERRUPT_TYPE InterruptType;
    union {
        struct {
            D3DDDI_VIDEO_PRESENT_TARGET_ID VidPnTargetId;
        } DisplayOnlyVsync;
        struct {
            D3DDDI_VIDEO_PRESENT_TARGET_ID VidPnTargetId;
            PHYSICAL_ADDRESS               PhysicalAddress;
        } CrtcVsync;
        UINT64 _align;
        UINT8  _pad[128];
    };
} DXGKARGCB_NOTIFY_INTERRUPT_DATA;

typedef BOOLEAN (APIENTRY *DXGKCB_SYNCHRONIZE_ROUTINE)(PVOID SynchronizeContext);

#endif /* HELIOS_WDDM_TYPES_H */
