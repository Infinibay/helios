/* SPDX-License-Identifier: MIT OR AGPL-3.0-or-later */
/*
 * wddm_ddi_ref.h — External WDK 10.0.22621 / 10.0.26100 + Helios Cross-ABI C Reference Oracle.
 *
 * Self-contained header (pure <stdint.h> + <stddef.h>, zero external WDK/DDK include deps)
 * compiled by BOTH x86_64-w64-mingw32-gcc and i686-w64-mingw32-gcc by extract_c_abi.py
 * to emit ground-truth sizeof / alignof / offsetof tables for Layer B1 Demantoid ABI diffing.
 *
 * Strictly lives in helios/tests/abi_verify/ — NEVER imported by helios/dm/.
 */

#ifndef HELIOS_WDDM_DDI_REF_H
#define HELIOS_WDDM_DDI_REF_H

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------------------------- */
/* Windows LLP64 (x64) & ILP32 (x86) Fundamental Scalar / Handle Types       */
/* ------------------------------------------------------------------------- */

typedef uint8_t   BYTE;
typedef uint8_t   BOOLEAN;
typedef uint8_t   UCHAR;
typedef uint16_t  USHORT;
typedef int32_t   INT;
typedef uint32_t  UINT;
typedef int32_t   LONG;
typedef uint32_t  ULONG;
typedef uint32_t  DWORD;
typedef uint32_t  UINT32;
typedef int64_t   LONGLONG;
typedef uint64_t  ULONGLONG;
typedef uint64_t  UINT64;
typedef size_t    SIZE_T;
typedef uintptr_t UINT_PTR;
typedef void     *PVOID;
typedef void     *HANDLE;

typedef uint64_t  D3DGPU_VIRTUAL_ADDRESS;
typedef uint32_t  D3DDDI_VIDEO_PRESENT_SOURCE_ID;
typedef uint32_t  D3DDDI_VIDEO_PRESENT_TARGET_ID;
typedef uint32_t  DXGI_FORMAT;

typedef union _LARGE_INTEGER {
    struct {
        ULONG LowPart;
        LONG  HighPart;
    };
    LONGLONG QuadPart;
} LARGE_INTEGER;

typedef LARGE_INTEGER PHYSICAL_ADDRESS;

typedef struct _LUID {
    ULONG LowPart;
    LONG  HighPart;
} LUID;

typedef struct _RECT {
    LONG left;
    LONG top;
    LONG right;
    LONG bottom;
} RECT;

typedef struct _DXGI_SAMPLE_DESC {
    UINT Count;
    UINT Quality;
} DXGI_SAMPLE_DESC;

/* ------------------------------------------------------------------------- */
/* 1. Helios Frozen Cross-ABI Contracts (IDENTICAL x86 & x64 Layout!)        */
/* ------------------------------------------------------------------------- */

#define HELIOS_UMD_PRIVATE_DATA_MAGIC   0x44504C48u /* 'HLPD' */
#define HELIOS_UMD_PRIVATE_DATA_VERSION 1u

typedef struct _HeliosUmdPrivateDriverData {
    uint32_t magic;            /* 0x00: 'HLPD' */
    uint32_t version;          /* 0x04: 1 */
    uint64_t global_surf_id;   /* 0x08: VM-scoped SharedResourceTable ID (0 = standard/private) */
    uint32_t width;            /* 0x10: width in pixels (or buffer byte length low) */
    uint32_t height;           /* 0x14: height in pixels (1 for buffers) */
    uint32_t depth_or_layers;  /* 0x18: depth (3D) or array layers */
    uint32_t mip_levels;       /* 0x1C: mip level count */
    uint32_t dxgi_format;      /* 0x20: DXGI_FORMAT */
    uint32_t vk_format;        /* 0x24: translated VkFormat */
    uint32_t pitch;            /* 0x28: row pitch in bytes (0 if tiled/opaque) */
    uint32_t sample_count;     /* 0x2C: MSAA sample count (1, 2, 4, 8) */
    uint32_t flags;            /* 0x30: bit0=primary,1=shared,2=nt_handle,3=keyed_mutex,4=staging,5=direct_flip */
    uint32_t usage_flags;      /* 0x34: bind/usage bitmask */
    uint64_t allocation_size;  /* 0x38: allocation size in bytes */
} HeliosUmdPrivateDriverData;

#define HELIOS_DMA_PRIVATE_DATA_MAGIC   0x54444C48u /* 'HLDT' */
#define HELIOS_DMA_PRIVATE_DATA_VERSION 1u

typedef struct _HeliosDmaPrivateData {
    uint32_t magic;            /* 0x00: 'HLDT' */
    uint32_t version;          /* 0x04: 1 */
    uint32_t opcode;           /* 0x08: 0=submit_dma_batch, 1=present_primary, 2=signal_fence */
    uint32_t flags;            /* 0x0C: bit0=flip_immediate,1=vsync,2=wait_sem,3=signal_slot */
    uint64_t host_sem_id;      /* 0x10: host Vulkan timeline semaphore ID (Q_UMD barrier) */
    uint64_t target_val;       /* 0x18: timeline milestone host waits for before KMD completion/present */
    uint64_t global_surf_id;   /* 0x20: shared surface ID for scanout/present (0 otherwise) */
    uint32_t sync_slot;        /* 0x28: KMD sync slot [320..383] or 0xFFFFFFFF */
    uint32_t context_id;       /* 0x2C: UMD Helios context ID */
} HeliosDmaPrivateData;

#define HELIOS_KMD_ESCAPE_MAGIC   0x53454C48u /* 'HLES' */
#define HELIOS_KMD_ESCAPE_VERSION 1u

typedef struct _HeliosKmdEscapeHeader {
    uint32_t magic;            /* 0x00: 'HLES' */
    uint32_t version;          /* 0x04: 1 */
    uint32_t opcode;           /* 0x08: HeliosKmdEscapeOpcode */
    uint32_t payload_size;     /* 0x0C: total struct size in bytes */
    int32_t  status;           /* 0x10: NTSTATUS written by KMD */
    uint32_t flags;            /* 0x14: request/response flags */
} HeliosKmdEscapeHeader;

typedef struct _HeliosKmdEscapeMapShm {
    HeliosKmdEscapeHeader header;  /* 0x00..0x17 (24 B) */
    uint64_t offset_bytes;         /* 0x18: page-aligned BAR4 SHM offset (in) */
    uint64_t length_bytes;         /* 0x20: page-aligned view length (in) */
    uint64_t mapped_user_va;       /* 0x28: mapped user VA widened to u64 for WoW64 parity (out) */
    uint64_t total_shm_size;       /* 0x30: total BAR4 SHM byte size (out) */
    uint32_t map_flags;            /* 0x38: bit0=read_only, bit1=wow64_subrange */
    uint32_t reserved;             /* 0x3C: must be 0 */
} HeliosKmdEscapeMapShm;

/* Static self-checks on Helios fixed-width cross-ABI structs */
_Static_assert(sizeof(HeliosUmdPrivateDriverData) == 64, "HeliosUmdPrivateDriverData must be 64 B");
_Static_assert(_Alignof(HeliosUmdPrivateDriverData) == 8, "HeliosUmdPrivateDriverData must be 8-byte aligned");
_Static_assert(sizeof(HeliosDmaPrivateData) == 48, "HeliosDmaPrivateData must be 48 B");
_Static_assert(_Alignof(HeliosDmaPrivateData) == 8, "HeliosDmaPrivateData must be 8-byte aligned");
_Static_assert(sizeof(HeliosKmdEscapeHeader) == 24, "HeliosKmdEscapeHeader must be 24 B");
_Static_assert(sizeof(HeliosKmdEscapeMapShm) == 64, "HeliosKmdEscapeMapShm must be 64 B");
_Static_assert(_Alignof(HeliosKmdEscapeMapShm) == 8, "HeliosKmdEscapeMapShm must be 8-byte aligned");

/* ------------------------------------------------------------------------- */
/* 2. WDDM 2.0 / 2.1 Kernel-Mode Structs (WDK 10.0.22621 / 10.0.26100)       */
/* ------------------------------------------------------------------------- */

typedef struct _DXGK_SEGMENTFLAGS {
    union {
        struct {
            UINT Aperture                     : 1;
            UINT Agp                          : 1;
            UINT CpuVisible                   : 1;
            UINT UseBanking                   : 1;
            UINT CacheCoherent                : 1;
            UINT PitchAlignment               : 1;
            UINT PopulatedFromSystemMemory    : 1;
            UINT PreservedDuringStandby       : 1;
            UINT PreservedDuringHibernate     : 1;
            UINT PartiallyPreservedDuringHibernate : 1;
            UINT DirectFlip                   : 1;
            UINT Use64KBPages                 : 1;
            UINT ReservedSysMem               : 1;
            UINT SupportsCpuHostAperture      : 1;
            UINT SupportsCachedCpuHostAperture: 1;
            UINT ApplicationTarget            : 1;
            UINT VprSupported                 : 1;
            UINT VprPreservedDuringStandby    : 1;
            UINT EncryptedPagingSupported     : 1;
            UINT LocalBudgetGroup             : 1;
            UINT NonLocalBudgetGroup          : 1;
            UINT PopulatedByReservedDDRByFirmware : 1;
            UINT Reserved                     : 10;
        };
        UINT Value;
    };
} DXGK_SEGMENTFLAGS;

typedef struct _DXGK_CPUHOSTAPERTURE {
    UINT64 PhysicalAddress;
    UINT32 SizeInPages;
} DXGK_CPUHOSTAPERTURE;

typedef struct _DXGK_SEGMENTDESCRIPTOR4 {
    DXGK_SEGMENTFLAGS Flags;
    PHYSICAL_ADDRESS  BaseAddress;
    SIZE_T            Size;
    SIZE_T            CommitLimit;
    SIZE_T            SystemMemoryEndAddress;
    union {
        PHYSICAL_ADDRESS     CpuTranslatedAddress;
        DXGK_CPUHOSTAPERTURE CpuHostAperture;
    };
    UINT              NumInvalidMemoryRanges;
    SIZE_T            VprRangeStartOffset;
    SIZE_T            VprRangeSize;
    UINT              VprAlignment;
    UINT              NumVprSupported;
    UINT              VprReserveSize;
    UINT              NumUEFIFrameBufferRanges;
} DXGK_SEGMENTDESCRIPTOR4;

typedef enum _DXGK_PAGETABLEUPDATEMODE {
    DXGK_PAGETABLEUPDATE_CPU_VIRTUAL = 0,
    DXGK_PAGETABLEUPDATE_GPU_VIRTUAL = 1,
    DXGK_PAGETABLEUPDATE_GPU_PHYSICAL = 2
} DXGK_PAGETABLEUPDATEMODE;

typedef struct _DXGK_GPUMMUCAPS {
    union {
        struct {
            UINT ReadOnlyMemorySupported              : 1;
            UINT NoExecuteMemorySupported             : 1;
            UINT ZeroInPteSupported                   : 1;
            UINT ExplicitPageTableInvalidation        : 1;
            UINT CacheCoherentMemorySupported         : 1;
            UINT PageTableUpdateRequireAddressSpaceIdle : 1;
            UINT LargePageSupported                   : 1;
            UINT DualPteSupported                     : 1;
            UINT AllowNonAlignedLargePageAddress      : 1;
            UINT SysMem64KBPageSupported              : 1;
            UINT InvalidTlbEntriesNotCached           : 1;
            UINT SysMemLargePageSupported             : 1;
            UINT CachedPageTables                     : 1;
            UINT PerPtePageSize                       : 1;
            UINT OpportunisticSysMem64KBPageSupported : 1;
            UINT Reserved                             : 17;
        };
        UINT Value;
    };
    DXGK_PAGETABLEUPDATEMODE PageTableUpdateMode;
    UINT                     VirtualAddressBitCount;
    UINT                     LeafPageTableSizeFor64KPagesInBytes;
    UINT                     PageTableLevelCount;
    struct {
        UINT SourcePageTableVaInTransfer : 1;
        UINT Reserved                    : 31;
    } LegacyBehaviors;
} DXGK_GPUMMUCAPS;

typedef enum _D3DDDI_FLIPINTERVAL_TYPE {
    D3DDDI_FLIPINTERVAL_IMMEDIATE = 0,
    D3DDDI_FLIPINTERVAL_ONE       = 1,
    D3DDDI_FLIPINTERVAL_TWO       = 2,
    D3DDDI_FLIPINTERVAL_THREE     = 3,
    D3DDDI_FLIPINTERVAL_FOUR      = 4,
    D3DDDI_FLIPINTERVAL_IMMEDIATE_ALLOW_TEARING = 5
} D3DDDI_FLIPINTERVAL_TYPE;

typedef struct _DXGK_SUBMITCOMMANDFLAGS {
    union {
        struct {
            UINT Paging           : 1;
            UINT Present          : 1;
            UINT RedirectedPresent: 1;
            UINT NullRendering    : 1;
            UINT Flip             : 1;
            UINT FlipWithNoWait   : 1;
            UINT ContextSwitch    : 1;
            UINT Resubmission     : 1;
            UINT VirtualMachineData : 1;
            UINT Reserved         : 23;
        };
        UINT Value;
    };
} DXGK_SUBMITCOMMANDFLAGS;

typedef struct _DXGKARG_SUBMITCOMMANDVIRTUAL {
    HANDLE                         hContext;
    D3DGPU_VIRTUAL_ADDRESS         DmaBufferVirtualAddress;
    UINT                           DmaBufferSize;
    PVOID                          pDmaBufferPrivateData;
    UINT                           DmaBufferPrivateDataSize;
    UINT                           DmaBufferUmdPrivateDataSize;
    UINT                           SubmissionFenceId;
    D3DDDI_VIDEO_PRESENT_SOURCE_ID VidPnSourceId;
    D3DDDI_FLIPINTERVAL_TYPE       FlipInterval;
    DXGK_SUBMITCOMMANDFLAGS        Flags;
    UINT                           EngineOrdinal;
    UINT                           NodeOrdinal;
} DXGKARG_SUBMITCOMMANDVIRTUAL;

typedef enum _DXGK_KERNEL_SUBMISSION_TYPE {
    DXGK_KERNEL_SUBMISSION_BUILD_PAGING_BUFFER = 0,
    DXGK_KERNEL_SUBMISSION_PRESENTBLT          = 1,
    DXGK_KERNEL_SUBMISSION_RENDERGDI           = 2,
    DXGK_KERNEL_SUBMISSION_SIGNAL_MONITORED_FENCE = 3
} DXGK_KERNEL_SUBMISSION_TYPE;

typedef struct _DXGKARG_SIGNALMONITOREDFENCE {
    DXGK_KERNEL_SUBMISSION_TYPE KernelSubmissionType;
    PVOID                       pDmaBuffer;
    D3DGPU_VIRTUAL_ADDRESS      DmaBufferGpuVirtualAddress;
    UINT                        DmaSize;
    PVOID                       pDmaBufferPrivateData;
    UINT                        DmaBufferPrivateDataSize;
    UINT                        MultipassOffset;
    D3DGPU_VIRTUAL_ADDRESS      MonitoredFenceGpuVa;
    UINT64                      MonitoredFenceValue;
    PVOID                       MonitoredFenceCpuVa;
    HANDLE                      hHwQueue;
} DXGKARG_SIGNALMONITOREDFENCE;

/* ------------------------------------------------------------------------- */
/* 3. D3D10 / D3D11 / DXGI User-Mode DDI Structs (d3d10umddi.h, dxgiddi.h)   */
/* ------------------------------------------------------------------------- */

typedef struct D3D10DDI_HRTADAPTER {
    PVOID handle;
} D3D10DDI_HRTADAPTER;

typedef struct D3D10DDI_HADAPTER {
    PVOID pDrvPrivate;
} D3D10DDI_HADAPTER;

typedef struct D3D10DDI_HRTDEVICE {
    PVOID handle;
} D3D10DDI_HRTDEVICE;

typedef struct D3D10DDI_HDEVICE {
    PVOID pDrvPrivate;
} D3D10DDI_HDEVICE;

typedef struct D3D10DDI_HRTCORELAYER {
    PVOID handle;
} D3D10DDI_HRTCORELAYER;

typedef struct D3D10DDIARG_OPENADAPTER {
    D3D10DDI_HRTADAPTER hRTAdapter;
    D3D10DDI_HADAPTER   hAdapter;
    UINT                Interface;
    UINT                Version;
    const void         *pAdapterCallbacks;
    union {
        void *pAdapterFuncs;
        void *pAdapterFuncs_2;
    };
} D3D10DDIARG_OPENADAPTER;

typedef struct DXGI_DDI_BASE_ARGS {
    void *pDXGIBaseCallbacks;
    union {
        void *pDXGIDDIBaseFunctions;
        void *pDXGIDDIBaseFunctions2;
        void *pDXGIDDIBaseFunctions3;
        void *pDXGIDDIBaseFunctions4;
        void *pDXGIDDIBaseFunctions5;
        void *pDXGIDDIBaseFunctions6;
        void *pDXGIDDIBaseFunctions6_1;
    };
} DXGI_DDI_BASE_ARGS;

typedef struct D3D10DDIARG_CREATEDEVICE {
    D3D10DDI_HRTDEVICE    hRTDevice;
    UINT                  Interface;
    UINT                  Version;
    const void           *pKTCallbacks;
    union {
        void *pDeviceFuncs;
        void *p10_1DeviceFuncs;
        void *p11DeviceFuncs;
        void *p11_1DeviceFuncs;
        void *pWDDM1_3DeviceFuncs;
        void *pWDDM2_0DeviceFuncs;
    };
    D3D10DDI_HDEVICE      hDrvDevice;
    DXGI_DDI_BASE_ARGS   *DXGIBaseDDI;
    D3D10DDI_HRTCORELAYER hRTCoreLayer;
    union {
        const void *pUMCallbacks;
        const void *p11UMCallbacks;
        const void *pWDDM2_0UMCallbacks;
    };
    UINT                  Flags;
    void                 *ppfnRetrieveSubObject;
} D3D10DDIARG_CREATEDEVICE;

typedef enum D3D10DDIRESOURCE_TYPE {
    D3D10DDIRESOURCE_BUFFER      = 1,
    D3D10DDIRESOURCE_TEXTURE1D   = 2,
    D3D10DDIRESOURCE_TEXTURE2D   = 3,
    D3D10DDIRESOURCE_TEXTURE3D   = 4,
    D3D10DDIRESOURCE_TEXTURECUBE = 5,
    D3D11DDIRESOURCE_BUFFEREX    = 6
} D3D10DDIRESOURCE_TYPE;

typedef enum D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE {
    D3D11_1DDI_VIDEO_DECODER_BUFFER_UNKNOWN = 0
} D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE;

typedef enum D3DWDDM2_0DDI_TEXTURE_LAYOUT {
    D3DWDDM2_0DDI_TL_UNDEFINED       = 0,
    D3DWDDM2_0DDI_TL_ROW_MAJOR       = 1,
    D3DWDDM2_0DDI_TL_64K_STANDARD_SWIZZLE = 2
} D3DWDDM2_0DDI_TEXTURE_LAYOUT;

typedef struct D3D11DDIARG_CREATERESOURCE {
    const void                           *pMipInfoList;
    const void                           *pInitialDataUP;
    D3D10DDIRESOURCE_TYPE                 ResourceDimension;
    UINT                                  Usage;
    UINT                                  BindFlags;
    UINT                                  MapFlags;
    UINT                                  MiscFlags;
    DXGI_FORMAT                           Format;
    DXGI_SAMPLE_DESC                      SampleDesc;
    UINT                                  MipLevels;
    UINT                                  ArraySize;
    void                                 *pPrimaryDesc;
    UINT                                  ByteStride;
    D3D11_1DDI_VIDEO_DECODER_BUFFER_TYPE  DecoderBufferType;
    D3DWDDM2_0DDI_TEXTURE_LAYOUT          TextureLayout;
} D3D11DDIARG_CREATERESOURCE;

typedef UINT_PTR DXGI_DDI_HDEVICE;
typedef UINT_PTR DXGI_DDI_HRESOURCE;

typedef struct DXGI_DDI_PRESENT_FLAGS {
    union {
        struct {
            UINT Blt              : 1;
            UINT Flip             : 1;
            UINT PreferRight      : 1;
            UINT TemporaryMono    : 1;
            UINT AllowTearing     : 1;
            UINT AllowFlexibleRefresh : 1;
            UINT NoScanoutTransform : 1;
            UINT Reserved         : 25;
        };
        UINT Value;
    };
} DXGI_DDI_PRESENT_FLAGS;

typedef enum DXGI_DDI_FLIP_INTERVAL_TYPE {
    DXGI_DDI_FLIP_INTERVAL_IMMEDIATE = 0,
    DXGI_DDI_FLIP_INTERVAL_ONE       = 1,
    DXGI_DDI_FLIP_INTERVAL_TWO       = 2,
    DXGI_DDI_FLIP_INTERVAL_THREE     = 3,
    DXGI_DDI_FLIP_INTERVAL_FOUR      = 4,
    DXGI_DDI_FLIP_INTERVAL_IMMEDIATE_ALLOW_TEARING = 5
} DXGI_DDI_FLIP_INTERVAL_TYPE;

typedef struct DXGI_DDI_ARG_PRESENT1 {
    DXGI_DDI_HDEVICE            hDevice;
    const void                 *phSurfacesToPresent;
    UINT                        SurfacesToPresent;
    DXGI_DDI_HRESOURCE          hDstResource;
    UINT                        DstSubResourceIndex;
    void                       *pDXGIContext;
    DXGI_DDI_PRESENT_FLAGS      Flags;
    DXGI_DDI_FLIP_INTERVAL_TYPE FlipInterval;
    UINT                        Reserved;
    const RECT                 *pDirtyRects;
    UINT                        DirtyRects;
    UINT                        BackBufferMultiplicity;
} DXGI_DDI_ARG_PRESENT1;

/* ------------------------------------------------------------------------- */
/* 4. D3D12 User-Mode DDI Structs (d3d12umddi.h)                             */
/* ------------------------------------------------------------------------- */

typedef struct D3D12DDI_HRTADAPTER {
    PVOID handle;
} D3D12DDI_HRTADAPTER;

typedef struct D3D12DDI_HADAPTER {
    PVOID pDrvPrivate;
} D3D12DDI_HADAPTER;

typedef struct D3D12DDIARG_OPENADAPTER {
    D3D12DDI_HRTADAPTER hRTAdapter;
    D3D12DDI_HADAPTER   hAdapter;
    const void         *pAdapterCallbacks;
    void               *pAdapterFuncs;
} D3D12DDIARG_OPENADAPTER;

/* ------------------------------------------------------------------------- */
/* 5. Windows OpenGL ICD Dispatch Table (GLCLTPROCTABLE — 336 entries)       */
/* ------------------------------------------------------------------------- */

#define OPENGL_VERSION_110_ENTRIES 336

typedef struct _GLDISPATCHTABLE {
    PVOID entries[OPENGL_VERSION_110_ENTRIES];
} GLDISPATCHTABLE;

typedef struct _GLCLTPROCTABLE {
    UINT            cEntries;
    GLDISPATCHTABLE glDispatchTable;
} GLCLTPROCTABLE;

#if defined(__x86_64__) || defined(_M_X64)
_Static_assert(offsetof(GLCLTPROCTABLE, glDispatchTable) == 8, "x64 GLCLTPROCTABLE must have 4 B padding (offset 8)");
_Static_assert(sizeof(GLCLTPROCTABLE) == 8 + 336 * 8, "x64 GLCLTPROCTABLE must be 2696 B");
#elif defined(__i386__) || defined(_M_IX86)
_Static_assert(offsetof(GLCLTPROCTABLE, glDispatchTable) == 4, "x86 GLCLTPROCTABLE must have 0 B padding (offset 4)");
_Static_assert(sizeof(GLCLTPROCTABLE) == 4 + 336 * 4, "x86 GLCLTPROCTABLE must be 1348 B");
#endif

#endif /* HELIOS_WDDM_DDI_REF_H */
