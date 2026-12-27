//! DirectX 12 GPU test backend (manual minimal COM vtable FFI via `d3d12.dll` + `dxgi.dll`).
//!
//! Designed to cross-compile cleanly for `x86_64-pc-windows-gnu` with zero heavy Win32 crates,
//! and return `Skip` on non-Windows hosts. Exercises VKD3D-Proton (or native D3D12) end-to-end:
//! device & queues, 4 MiB UPLOAD->DEFAULT->READBACK copy + fence sync + CRC32, offscreen
//! `B8G8R8A8_UNORM` RTT animated clear + `CopyTextureRegion` readback CRC32, and `IDXGISwapChain3`
//! `FLIP_DISCARD` present stress with per-stage watchdog heartbeats.

use crate::backends::run_case;
#[cfg(not(windows))]
use crate::backends::CaseOutcome;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx12";

/// Generate deterministic non-trivial `u32` payload bytes for upload/readback verification.
#[allow(dead_code)]
fn fill_deterministic_pattern(buf: &mut [u8], seed: u32) {
    let mut state = seed ^ 0x9E37_79B9;
    let (chunks, rem) = buf.as_chunks_mut::<4>();
    for (idx, chunk) in chunks.iter_mut().enumerate() {
        // xorshift32 mixed with word index so every 4-byte word is unique across 4 MiB.
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let word = state.wrapping_add((idx as u32).wrapping_mul(0x0100_0193));
        *chunk = word.to_le_bytes();
    }
    for (i, b) in rem.iter_mut().enumerate() {
        *b = ((state >> ((i & 3) * 8)) & 0xFF) as u8;
    }
}

/// Compute distinct animated background & moving bar colors for frame `frame_idx`.
#[allow(dead_code)]
fn animated_frame_colors(frame_idx: u64) -> ([f32; 4], [f32; 4]) {
    let t = (frame_idx % 240) as f32 / 240.0;
    let phase = t * std::f32::consts::TAU;
    let bg = [
        0.15 + 0.35 * (phase.sin() * 0.5 + 0.5),
        0.15 + 0.35 * ((phase + 2.094).sin() * 0.5 + 0.5),
        0.20 + 0.40 * ((phase + 4.188).sin() * 0.5 + 0.5),
        1.0,
    ];
    let bar = [
        0.95 - 0.35 * (phase.cos() * 0.5 + 0.5),
        0.85,
        0.20 + 0.65 * (phase.sin() * 0.5 + 0.5),
        1.0,
    ];
    (bg, bar)
}

/// Compute a moving sub-rectangle within `[0..width, 0..height]` for `ClearRenderTargetView`.
#[allow(dead_code)]
fn animated_bar_rect(frame_idx: u64, width: u32, height: u32) -> (i32, i32, i32, i32) {
    let w = width.max(16) as i32;
    let h = height.max(16) as i32;
    let bar_w = (w / 5).max(8);
    let travel = (w - bar_w).max(1) as u64;
    let step = (frame_idx.wrapping_mul(17)) % travel;
    let left = step as i32;
    let right = (left + bar_w).min(w);
    let top = (h / 6).max(2);
    let bottom = (h - top).max(top + 4).min(h);
    (left, top, right, bottom)
}

/// Format an `HRESULT` as `0xXXXXXXXX` with known DXGI/D3D12/Win32 names when recognized.
#[allow(dead_code)]
fn format_hresult(hr: i32) -> String {
    let u = hr as u32;
    let label = match u {
        0x0000_0000 => Some("S_OK"),
        0x8000_4002 => Some("E_NOINTERFACE"),
        0x8000_4005 => Some("E_FAIL"),
        0x8007_000E => Some("E_OUTOFMEMORY"),
        0x8007_0057 => Some("E_INVALIDARG"),
        0x887A_0001 => Some("DXGI_ERROR_INVALID_CALL"),
        0x887A_0002 => Some("DXGI_ERROR_NOT_FOUND"),
        0x887A_0004 => Some("DXGI_ERROR_UNSUPPORTED"),
        0x887A_0005 => Some("DXGI_ERROR_DEVICE_REMOVED"),
        0x887A_0006 => Some("DXGI_ERROR_DEVICE_HUNG"),
        0x887A_0007 => Some("DXGI_ERROR_DEVICE_RESET"),
        0x887A_0020 => Some("DXGI_ERROR_DRIVER_INTERNAL_ERROR"),
        _ => None,
    };
    match label {
        Some(name) => format!("0x{u:08X} ({name})"),
        None => format!("0x{u:08X}"),
    }
}

/// Entry point called by `crate::backends::run_selected_backends`.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    #[cfg(not(windows))]
    {
        for name in [
            "dx12_device_and_queues",
            "dx12_upload_readback_and_fence",
            "dx12_graphics_rtt_crc",
            "dx12_swapchain_present_stress",
        ] {
            if let Some(res) = run_case(API, name, cfg, wd, |_, _| {
                CaseOutcome::Skip("DirectX 12 tests are only supported on Windows".to_string())
            }) {
                results.push(res);
            }
        }
    }

    #[cfg(windows)]
    {
        if let Some(res) = run_case(
            API,
            "dx12_device_and_queues",
            cfg,
            wd,
            win::test_device_and_queues,
        ) {
            results.push(res);
        }
        if let Some(res) = run_case(
            API,
            "dx12_upload_readback_and_fence",
            cfg,
            wd,
            win::test_upload_readback_and_fence,
        ) {
            results.push(res);
        }
        if let Some(res) = run_case(
            API,
            "dx12_graphics_rtt_crc",
            cfg,
            wd,
            win::test_graphics_rtt_crc,
        ) {
            results.push(res);
        }
        if let Some(res) = run_case(
            API,
            "dx12_swapchain_present_stress",
            cfg,
            wd,
            win::test_swapchain_present_stress,
        ) {
            results.push(res);
        }
    }

    results
}

#[cfg(windows)]
mod win {
    use super::{animated_bar_rect, animated_frame_colors, fill_deterministic_pattern, format_hresult};
    use crate::backends::CaseOutcome;
    use crate::crc::{crc32, inspect_rgba_frame, verify_frame_change};
    use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
    use crate::watchdog::WatchdogHandle;
    use crate::win32_window::TestWindow;
    use std::ffi::{c_char, c_void};
    use std::marker::PhantomData;
    use std::mem::{offset_of, size_of, transmute_copy};
    use std::ptr::{self, NonNull};
    use std::sync::OnceLock;
    use std::time::Instant;

    type Hresult = i32;
    type Handle = *mut c_void;
    type Hmodule = *mut c_void;
    type Hwnd = *mut c_void;

    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;

    const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
    const DXGI_ERROR_DEVICE_REMOVED: Hresult = 0x887A_0005u32 as i32;
    const DXGI_ERROR_DEVICE_RESET: Hresult = 0x887A_0007u32 as i32;

    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MWA_NO_ALT_ENTER: u32 = 2;
    const DXGI_FORMAT_UNKNOWN: u32 = 0;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 32;
    const DXGI_SCALING_STRETCH: u32 = 0;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_ALPHA_MODE_UNSPECIFIED: u32 = 0;

    const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
    const D3D_FEATURE_LEVEL_12_0: u32 = 0xC000;

    const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
    const D3D12_COMMAND_QUEUE_PRIORITY_NORMAL: i32 = 0;
    const D3D12_COMMAND_QUEUE_FLAG_NONE: u32 = 0;
    const D3D12_DESCRIPTOR_HEAP_TYPE_RTV: u32 = 2;
    const D3D12_DESCRIPTOR_HEAP_FLAG_NONE: u32 = 0;
    const D3D12_HEAP_TYPE_DEFAULT: u32 = 1;
    const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
    const D3D12_HEAP_TYPE_READBACK: u32 = 3;
    const D3D12_CPU_PAGE_PROPERTY_UNKNOWN: u32 = 0;
    const D3D12_MEMORY_POOL_UNKNOWN: u32 = 0;
    const D3D12_HEAP_FLAG_NONE: u32 = 0;
    const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
    const D3D12_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
    const D3D12_TEXTURE_LAYOUT_UNKNOWN: u32 = 0;
    const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
    const D3D12_RESOURCE_FLAG_NONE: u32 = 0;
    const D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 1;
    const D3D12_RESOURCE_STATE_RENDER_TARGET: u32 = 4;
    const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 1024;
    const D3D12_RESOURCE_STATE_COPY_SOURCE: u32 = 2048;
    const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 2755;
    const D3D12_RESOURCE_STATE_PRESENT: u32 = 0;
    const D3D12_RESOURCE_BARRIER_TYPE_TRANSITION: u32 = 0;
    const D3D12_RESOURCE_BARRIER_FLAG_NONE: u32 = 0;
    const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
    const D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX: u32 = 0;
    const D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT: u32 = 1;
    const D3D12_FENCE_FLAG_NONE: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    const IID_IDXGIFACTORY2: Guid = Guid {
        data1: 0x50c8_3a1c,
        data2: 0xe072,
        data3: 0x4c48,
        data4: [0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0],
    };
    const IID_IDXGIFACTORY4: Guid = Guid {
        data1: 0x1bc6_ea02,
        data2: 0xef36,
        data3: 0x464f,
        data4: [0xbf, 0x0c, 0x21, 0xca, 0x39, 0xe5, 0x16, 0x8a],
    };
    const IID_IDXGISWAPCHAIN3: Guid = Guid {
        data1: 0x94d9_9bdb,
        data2: 0xf1f8,
        data3: 0x4ab0,
        data4: [0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1],
    };
    const IID_ID3D12DEVICE: Guid = Guid {
        data1: 0x1898_19f1,
        data2: 0x1db6,
        data3: 0x4b57,
        data4: [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
    };
    const IID_ID3D12COMMANDQUEUE: Guid = Guid {
        data1: 0x0ec8_70a6,
        data2: 0x5d7e,
        data3: 0x4c22,
        data4: [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    };
    const IID_ID3D12COMMANDALLOCATOR: Guid = Guid {
        data1: 0x6102_dee4,
        data2: 0xaf59,
        data3: 0x4b09,
        data4: [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    };
    const IID_ID3D12GRAPHICSCOMMANDLIST: Guid = Guid {
        data1: 0x5b16_0d0f,
        data2: 0xac1b,
        data3: 0x4185,
        data4: [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    };
    const IID_ID3D12FENCE: Guid = Guid {
        data1: 0x0a75_3dcf,
        data2: 0xc4d8,
        data3: 0x4b91,
        data4: [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    };
    const IID_ID3D12DESCRIPTORHEAP: Guid = Guid {
        data1: 0x8efb_471d,
        data2: 0x616c,
        data3: 0x4f49,
        data4: [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    };
    const IID_ID3D12RESOURCE: Guid = Guid {
        data1: 0x6964_42be,
        data2: 0xa72e,
        data3: 0x4059,
        data4: [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiSampleDesc {
        count: u32,
        quality: u32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid_low: u32,
        adapter_luid_high: i32,
        flags: u32,
    }

    impl Default for DxgiAdapterDesc1 {
        fn default() -> Self {
            Self {
                description: [0; 128],
                vendor_id: 0,
                device_id: 0,
                sub_sys_id: 0,
                revision: 0,
                dedicated_video_memory: 0,
                dedicated_system_memory: 0,
                shared_system_memory: 0,
                adapter_luid_low: 0,
                adapter_luid_high: 0,
                flags: 0,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiSwapChainDesc1 {
        width: u32,
        height: u32,
        format: u32,
        stereo: i32,
        sample_desc: DxgiSampleDesc,
        buffer_usage: u32,
        buffer_count: u32,
        scaling: u32,
        swap_effect: u32,
        alpha_mode: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12CommandQueueDesc {
        queue_type: u32,
        priority: i32,
        flags: u32,
        node_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12DescriptorHeapDesc {
        heap_type: u32,
        num_descriptors: u32,
        flags: u32,
        node_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12HeapProperties {
        heap_type: u32,
        cpu_page_property: u32,
        memory_pool_preference: u32,
        creation_node_mask: u32,
        visible_node_mask: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12ResourceDesc {
        dimension: u32,
        alignment: u64,
        width: u64,
        height: u32,
        depth_or_array_size: u16,
        mip_levels: u16,
        format: u32,
        sample_desc: DxgiSampleDesc,
        layout: u32,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12Range {
        begin: usize,
        end: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12ResourceTransitionBarrier {
        resource: *mut c_void,
        subresource: u32,
        state_before: u32,
        state_after: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12ResourceBarrier {
        barrier_type: u32,
        flags: u32,
        transition: D3d12ResourceTransitionBarrier,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3d12SubresourceFootprint {
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3d12PlacedSubresourceFootprint {
        offset: u64,
        footprint: D3d12SubresourceFootprint,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union D3d12TextureCopyLocationUnion {
        placed_footprint: D3d12PlacedSubresourceFootprint,
        subresource_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12TextureCopyLocation {
        resource: *mut c_void,
        copy_type: u32,
        u: D3d12TextureCopyLocationUnion,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct D3d12CpuDescriptorHandle {
        ptr: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct D3d12Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    // Compile-time ABI layout proofs against MinGW-w64 d3d12.h / dxgi1_4.h (x86_64).
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(size_of::<DxgiAdapterDesc1>() == 312);
        assert!(offset_of!(DxgiAdapterDesc1, dedicated_video_memory) == 272);
        assert!(offset_of!(DxgiAdapterDesc1, flags) == 304);
        assert!(size_of::<DxgiSwapChainDesc1>() == 48);
        assert!(offset_of!(DxgiSwapChainDesc1, swap_effect) == 36);
        assert!(offset_of!(DxgiSwapChainDesc1, flags) == 44);
        assert!(size_of::<D3d12CommandQueueDesc>() == 16);
        assert!(size_of::<D3d12DescriptorHeapDesc>() == 16);
        assert!(size_of::<D3d12HeapProperties>() == 20);
        assert!(size_of::<D3d12ResourceDesc>() == 56);
        assert!(offset_of!(D3d12ResourceDesc, width) == 16);
        assert!(offset_of!(D3d12ResourceDesc, height) == 24);
        assert!(offset_of!(D3d12ResourceDesc, format) == 32);
        assert!(offset_of!(D3d12ResourceDesc, layout) == 44);
        assert!(offset_of!(D3d12ResourceDesc, flags) == 48);
        assert!(size_of::<D3d12Range>() == 16);
        assert!(size_of::<D3d12ResourceTransitionBarrier>() == 24);
        assert!(size_of::<D3d12ResourceBarrier>() == 32);
        assert!(offset_of!(D3d12ResourceBarrier, transition) == 8);
        assert!(size_of::<D3d12SubresourceFootprint>() == 20);
        assert!(size_of::<D3d12PlacedSubresourceFootprint>() == 32);
        assert!(size_of::<D3d12TextureCopyLocation>() == 48);
        assert!(offset_of!(D3d12TextureCopyLocation, copy_type) == 8);
        assert!(offset_of!(D3d12TextureCopyLocation, u) == 16);
        assert!(size_of::<D3d12CpuDescriptorHandle>() == 8);
        assert!(size_of::<D3d12Rect>() == 16);
    };

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
        fn GetModuleFileNameA(h_module: Hmodule, lp_filename: *mut c_char, n_size: u32) -> u32;
        fn CreateEventW(
            lp_event_attributes: *mut c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    type FnCreateDxgiFactory1 =
        unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;
    type FnCreateDxgiFactory2 = unsafe extern "system" fn(
        flags: u32,
        riid: *const Guid,
        pp_factory: *mut *mut c_void,
    ) -> Hresult;
    type FnD3d12CreateDevice = unsafe extern "system" fn(
        p_adapter: *mut c_void,
        minimum_feature_level: u32,
        riid: *const Guid,
        pp_device: *mut *mut c_void,
    ) -> Hresult;

    /// Process-lifetime handles to `dxgi.dll` and `d3d12.dll`.
    /// Never `FreeLibrary`ed so VKD3D-Proton / DXVK background worker threads stay safe across tests.
    struct Dx12Libs {
        create_dxgi_factory1: Option<FnCreateDxgiFactory1>,
        create_dxgi_factory2: Option<FnCreateDxgiFactory2>,
        d3d12_create_device: FnD3d12CreateDevice,
        dxgi_path: String,
        d3d12_path: String,
    }

    // SAFETY: Function pointers and immutable path Strings from loaded OS DLLs are thread-safe.
    unsafe impl Send for Dx12Libs {}
    // SAFETY: Function pointers and immutable path Strings from loaded OS DLLs are thread-safe.
    unsafe impl Sync for Dx12Libs {}

    static DX12_LIBS: OnceLock<Result<Dx12Libs, String>> = OnceLock::new();

    fn module_path(hmod: Hmodule) -> String {
        let mut buf = [0u8; 512];
        // SAFETY: `hmod` is a valid loaded HMODULE and `buf` is a valid writable byte buffer.
        let len = unsafe {
            GetModuleFileNameA(hmod, buf.as_mut_ptr().cast::<c_char>(), buf.len() as u32)
        };
        if len == 0 {
            return "<unknown>".to_string();
        }
        let n = (len as usize).min(buf.len());
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    fn load_dx12_libs() -> Result<&'static Dx12Libs, String> {
        let res = DX12_LIBS.get_or_init(|| {
            // SAFETY: NUL-terminated ASCII DLL name passed to Win32 LoadLibraryA.
            let h_dxgi = unsafe { LoadLibraryA(c"dxgi.dll".as_ptr()) };
            if h_dxgi.is_null() {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(format!("dxgi.dll not available (GetLastError={err})"));
            }
            let dxgi_path = module_path(h_dxgi);

            // SAFETY: `h_dxgi` is non-null; NUL-terminated ASCII symbol names.
            let p_factory1 = unsafe { GetProcAddress(h_dxgi, c"CreateDXGIFactory1".as_ptr()) };
            // SAFETY: `h_dxgi` is non-null; NUL-terminated ASCII symbol names.
            let p_factory2 = unsafe { GetProcAddress(h_dxgi, c"CreateDXGIFactory2".as_ptr()) };
            if p_factory1.is_null() && p_factory2.is_null() {
                return Err(format!(
                    "dxgi.dll ({dxgi_path}) exports neither CreateDXGIFactory2 nor CreateDXGIFactory1"
                ));
            }
            // SAFETY: `p_factory1` / `p_factory2` are verified non-null Win32 exports matching the signatures.
            let create_dxgi_factory1 = if p_factory1.is_null() {
                None
            } else {
                Some(unsafe { transmute_copy::<*const c_void, FnCreateDxgiFactory1>(&p_factory1) })
            };
            // SAFETY: `p_factory2` is a verified non-null Win32 export matching FnCreateDxgiFactory2.
            let create_dxgi_factory2 = if p_factory2.is_null() {
                None
            } else {
                Some(unsafe { transmute_copy::<*const c_void, FnCreateDxgiFactory2>(&p_factory2) })
            };

            // SAFETY: NUL-terminated ASCII DLL name passed to Win32 LoadLibraryA.
            let h_d3d12 = unsafe { LoadLibraryA(c"d3d12.dll".as_ptr()) };
            if h_d3d12.is_null() {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "d3d12.dll not available (GetLastError={err}); stage vkd3d-proton d3d12.dll + d3d12core.dll"
                ));
            }
            let d3d12_path = module_path(h_d3d12);

            // SAFETY: `h_d3d12` is non-null; NUL-terminated ASCII export name.
            let p_create_dev = unsafe { GetProcAddress(h_d3d12, c"D3D12CreateDevice".as_ptr()) };
            if p_create_dev.is_null() {
                return Err(format!(
                    "d3d12.dll ({d3d12_path}) does not export D3D12CreateDevice"
                ));
            }
            // SAFETY: `p_create_dev` is the verified D3D12CreateDevice export.
            let d3d12_create_device =
                unsafe { transmute_copy::<*const c_void, FnD3d12CreateDevice>(&p_create_dev) };

            Ok(Dx12Libs {
                create_dxgi_factory1,
                create_dxgi_factory2,
                d3d12_create_device,
                dxgi_path,
                d3d12_path,
            })
        });
        match res {
            Ok(libs) => Ok(libs),
            Err(e) => Err(e.clone()),
        }
    }

    // Zero-sized COM interface marker tags.
    struct TagDxgiFactory;
    struct TagDxgiAdapter1;
    struct TagDxgiSwapChain1;
    struct TagDxgiSwapChain3;
    struct TagD3d12Device;
    struct TagD3d12CommandQueue;
    struct TagD3d12CommandAllocator;
    struct TagD3d12GraphicsCommandList;
    struct TagD3d12Fence;
    struct TagD3d12DescriptorHeap;
    struct TagD3d12Resource;

    /// Minimal RAII COM smart pointer that calls `IUnknown::Release` (vtable slot 2) on drop.
    struct ComPtr<T> {
        ptr: NonNull<c_void>,
        _marker: PhantomData<T>,
    }

    impl<T> ComPtr<T> {
        /// # Safety
        /// `raw` must be a valid COM interface pointer whose reference count is owned by the caller.
        unsafe fn from_raw(raw: *mut c_void) -> Option<Self> {
            NonNull::new(raw).map(|ptr| Self {
                ptr,
                _marker: PhantomData,
            })
        }

        #[inline]
        fn as_ptr(&self) -> *mut c_void {
            self.ptr.as_ptr()
        }

        /// Fetch the function pointer at COM vtable `slot`.
        ///
        /// # Safety
        /// `slot` must be a valid slot index for interface `T` and `F` must match its exact ABI.
        #[inline]
        unsafe fn vtbl_fn<F: Copy>(&self, slot: usize) -> F {
            // SAFETY: Caller guarantees `self.ptr` points to a valid COM object whose first
            // pointer-sized field is its vtable pointer, and `slot` is in bounds for `T`.
            unsafe {
                let vtbl = *(self.ptr.as_ptr() as *const *const *const c_void);
                let fptr = *vtbl.add(slot);
                transmute_copy::<*const c_void, F>(&fptr)
            }
        }

        fn query_interface<U>(&self, iid: &Guid) -> Result<ComPtr<U>, Hresult> {
            type FnQi = unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: Slot 0 is `IUnknown::QueryInterface` on every COM interface.
            let hr = unsafe {
                let f: FnQi = self.vtbl_fn(0);
                f(self.as_ptr(), iid, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: `QueryInterface` succeeded with S_OK and returned an AddRef'd interface pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4003u32 as i32)
        }
    }

    impl<T> Drop for ComPtr<T> {
        fn drop(&mut self) {
            type FnRelease = unsafe extern "system" fn(*mut c_void) -> u32;
            // SAFETY: Slot 2 is `IUnknown::Release` on every COM interface and we own 1 ref.
            unsafe {
                let f: FnRelease = self.vtbl_fn(2);
                let _ = f(self.as_ptr());
            }
        }
    }

    /// RAII wrapper for a Win32 auto-reset event handle used with `ID3D12Fence::SetEventOnCompletion`.
    struct Win32Event(Handle);

    impl Win32Event {
        fn new() -> Result<Self, String> {
            // SAFETY: Null security attributes, auto-reset (0), non-signaled (0), unnamed (null).
            let h = unsafe { CreateEventW(ptr::null_mut(), 0, 0, ptr::null()) };
            if h.is_null() {
                // SAFETY: GetLastError has no preconditions.
                let err = unsafe { GetLastError() };
                return Err(format!("CreateEventW failed (GetLastError={err})"));
            }
            Ok(Self(h))
        }

        fn handle(&self) -> Handle {
            self.0
        }
    }

    impl Drop for Win32Event {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a valid Win32 event handle owned by this wrapper.
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    // ---- Typed COM method wrappers (every slot verified against MinGW-w64 d3d12.h / dxgi1_4.h) ----

    impl ComPtr<TagDxgiFactory> {
        fn make_window_association(&self, hwnd: Hwnd, flags: u32) -> Hresult {
            type FnMwa = unsafe extern "system" fn(*mut c_void, Hwnd, u32) -> Hresult;
            // SAFETY: IDXGIFactory::MakeWindowAssociation is slot 8 on IDXGIFactory1/2/4.
            unsafe {
                let f: FnMwa = self.vtbl_fn(8);
                f(self.as_ptr(), hwnd, flags)
            }
        }

        fn enum_adapters1(&self, index: u32) -> Result<ComPtr<TagDxgiAdapter1>, Hresult> {
            type FnEnum =
                unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: IDXGIFactory1::EnumAdapters1 is slot 12 on IDXGIFactory1/2/4.
            let hr = unsafe {
                let f: FnEnum = self.vtbl_fn(12);
                f(self.as_ptr(), index, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd IDXGIAdapter1 pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(DXGI_ERROR_NOT_FOUND)
        }

        fn create_swap_chain_for_hwnd(
            &self,
            queue: &ComPtr<TagD3d12CommandQueue>,
            hwnd: Hwnd,
            desc: &DxgiSwapChainDesc1,
        ) -> Result<ComPtr<TagDxgiSwapChain1>, Hresult> {
            type FnCreateSc = unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                Hwnd,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut c_void,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: IDXGIFactory2::CreateSwapChainForHwnd is slot 15 on IDXGIFactory2/4.
            let hr = unsafe {
                let f: FnCreateSc = self.vtbl_fn(15);
                f(
                    self.as_ptr(),
                    queue.as_ptr(),
                    hwnd,
                    desc,
                    ptr::null(),
                    ptr::null_mut(),
                    &mut out,
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd IDXGISwapChain1 pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }
    }

    impl ComPtr<TagDxgiAdapter1> {
        fn get_desc1(&self) -> Result<DxgiAdapterDesc1, Hresult> {
            type FnGetDesc1 =
                unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult;
            let mut desc = DxgiAdapterDesc1::default();
            // SAFETY: IDXGIAdapter1::GetDesc1 is slot 10.
            let hr = unsafe {
                let f: FnGetDesc1 = self.vtbl_fn(10);
                f(self.as_ptr(), &mut desc)
            };
            if hr < 0 {
                return Err(hr);
            }
            Ok(desc)
        }
    }

    impl ComPtr<TagDxgiSwapChain3> {
        fn present(&self, sync_interval: u32, flags: u32) -> Hresult {
            type FnPresent = unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult;
            // SAFETY: IDXGISwapChain::Present is slot 8.
            unsafe {
                let f: FnPresent = self.vtbl_fn(8);
                f(self.as_ptr(), sync_interval, flags)
            }
        }

        fn get_buffer(&self, index: u32) -> Result<ComPtr<TagD3d12Resource>, Hresult> {
            type FnGetBuf = unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: IDXGISwapChain::GetBuffer is slot 9.
            let hr = unsafe {
                let f: FnGetBuf = self.vtbl_fn(9);
                f(self.as_ptr(), index, &IID_ID3D12RESOURCE, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Resource pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn resize_buffers(
            &self,
            buffer_count: u32,
            width: u32,
            height: u32,
            format: u32,
            flags: u32,
        ) -> Hresult {
            type FnResize =
                unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> Hresult;
            // SAFETY: IDXGISwapChain::ResizeBuffers is slot 13.
            unsafe {
                let f: FnResize = self.vtbl_fn(13);
                f(self.as_ptr(), buffer_count, width, height, format, flags)
            }
        }

        fn get_current_back_buffer_index(&self) -> u32 {
            type FnIdx = unsafe extern "system" fn(*mut c_void) -> u32;
            // SAFETY: IDXGISwapChain3::GetCurrentBackBufferIndex is slot 36.
            unsafe {
                let f: FnIdx = self.vtbl_fn(36);
                f(self.as_ptr())
            }
        }
    }

    impl ComPtr<TagD3d12Device> {
        fn create_command_queue(
            &self,
            desc: &D3d12CommandQueueDesc,
        ) -> Result<ComPtr<TagD3d12CommandQueue>, Hresult> {
            type FnCreateQueue = unsafe extern "system" fn(
                *mut c_void,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateCommandQueue is slot 8.
            let hr = unsafe {
                let f: FnCreateQueue = self.vtbl_fn(8);
                f(self.as_ptr(), desc, &IID_ID3D12COMMANDQUEUE, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12CommandQueue pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn create_command_allocator(
            &self,
            list_type: u32,
        ) -> Result<ComPtr<TagD3d12CommandAllocator>, Hresult> {
            type FnCreateAlloc = unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateCommandAllocator is slot 9.
            let hr = unsafe {
                let f: FnCreateAlloc = self.vtbl_fn(9);
                f(
                    self.as_ptr(),
                    list_type,
                    &IID_ID3D12COMMANDALLOCATOR,
                    &mut out,
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12CommandAllocator pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn create_command_list(
            &self,
            node_mask: u32,
            list_type: u32,
            allocator: &ComPtr<TagD3d12CommandAllocator>,
        ) -> Result<ComPtr<TagD3d12GraphicsCommandList>, Hresult> {
            type FnCreateList = unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut c_void,
                *mut c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateCommandList is slot 12.
            let hr = unsafe {
                let f: FnCreateList = self.vtbl_fn(12);
                f(
                    self.as_ptr(),
                    node_mask,
                    list_type,
                    allocator.as_ptr(),
                    ptr::null_mut(),
                    &IID_ID3D12GRAPHICSCOMMANDLIST,
                    &mut out,
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12GraphicsCommandList pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn create_descriptor_heap(
            &self,
            desc: &D3d12DescriptorHeapDesc,
        ) -> Result<ComPtr<TagD3d12DescriptorHeap>, Hresult> {
            type FnCreateHeap = unsafe extern "system" fn(
                *mut c_void,
                *const D3d12DescriptorHeapDesc,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateDescriptorHeap is slot 14.
            let hr = unsafe {
                let f: FnCreateHeap = self.vtbl_fn(14);
                f(self.as_ptr(), desc, &IID_ID3D12DESCRIPTORHEAP, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12DescriptorHeap pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn get_descriptor_handle_increment_size(&self, heap_type: u32) -> u32 {
            type FnInc = unsafe extern "system" fn(*mut c_void, u32) -> u32;
            // SAFETY: ID3D12Device::GetDescriptorHandleIncrementSize is slot 15.
            unsafe {
                let f: FnInc = self.vtbl_fn(15);
                f(self.as_ptr(), heap_type)
            }
        }

        fn create_render_target_view(
            &self,
            resource: &ComPtr<TagD3d12Resource>,
            dest_descriptor: D3d12CpuDescriptorHandle,
        ) {
            type FnCreateRtv = unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                D3d12CpuDescriptorHandle,
            );
            // SAFETY: ID3D12Device::CreateRenderTargetView is slot 20; null desc uses resource format.
            unsafe {
                let f: FnCreateRtv = self.vtbl_fn(20);
                f(self.as_ptr(), resource.as_ptr(), ptr::null(), dest_descriptor);
            }
        }

        fn create_committed_resource(
            &self,
            heap_props: &D3d12HeapProperties,
            heap_flags: u32,
            desc: &D3d12ResourceDesc,
            initial_state: u32,
        ) -> Result<ComPtr<TagD3d12Resource>, Hresult> {
            type FnCreateRes = unsafe extern "system" fn(
                *mut c_void,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateCommittedResource is slot 27.
            let hr = unsafe {
                let f: FnCreateRes = self.vtbl_fn(27);
                f(
                    self.as_ptr(),
                    heap_props,
                    heap_flags,
                    desc,
                    initial_state,
                    ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut out,
                )
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Resource pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn create_fence(&self, initial_value: u64, flags: u32) -> Result<ComPtr<TagD3d12Fence>, Hresult> {
            type FnCreateFence = unsafe extern "system" fn(
                *mut c_void,
                u64,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult;
            let mut out: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Device::CreateFence is slot 36.
            let hr = unsafe {
                let f: FnCreateFence = self.vtbl_fn(36);
                f(self.as_ptr(), initial_value, flags, &IID_ID3D12FENCE, &mut out)
            };
            if hr < 0 {
                return Err(hr);
            }
            // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Fence pointer.
            unsafe { ComPtr::from_raw(out) }.ok_or(0x8000_4005u32 as i32)
        }

        fn get_device_removed_reason(&self) -> Hresult {
            type FnReason = unsafe extern "system" fn(*mut c_void) -> Hresult;
            // SAFETY: ID3D12Device::GetDeviceRemovedReason is slot 37.
            unsafe {
                let f: FnReason = self.vtbl_fn(37);
                f(self.as_ptr())
            }
        }

        fn get_copyable_footprints(
            &self,
            desc: &D3d12ResourceDesc,
        ) -> (D3d12PlacedSubresourceFootprint, u32, u64, u64) {
            type FnFootprints = unsafe extern "system" fn(
                *mut c_void,
                *const D3d12ResourceDesc,
                u32,
                u32,
                u64,
                *mut D3d12PlacedSubresourceFootprint,
                *mut u32,
                *mut u64,
                *mut u64,
            );
            let mut layout = D3d12PlacedSubresourceFootprint::default();
            let mut num_rows = 0u32;
            let mut row_size = 0u64;
            let mut total_bytes = 0u64;
            // SAFETY: ID3D12Device::GetCopyableFootprints is slot 38; all out pointers are valid.
            unsafe {
                let f: FnFootprints = self.vtbl_fn(38);
                f(
                    self.as_ptr(),
                    desc,
                    0,
                    1,
                    0,
                    &mut layout,
                    &mut num_rows,
                    &mut row_size,
                    &mut total_bytes,
                );
            }
            (layout, num_rows, row_size, total_bytes)
        }
    }

    impl ComPtr<TagD3d12CommandQueue> {
        fn execute_command_list(&self, cmd_list: &ComPtr<TagD3d12GraphicsCommandList>) {
            type FnExec = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
            let list_ptr = cmd_list.as_ptr();
            // SAFETY: ID3D12CommandQueue::ExecuteCommandLists is slot 10; array length is 1.
            unsafe {
                let f: FnExec = self.vtbl_fn(10);
                f(self.as_ptr(), 1, &list_ptr);
            }
        }

        fn signal(&self, fence: &ComPtr<TagD3d12Fence>, value: u64) -> Hresult {
            type FnSignal = unsafe extern "system" fn(*mut c_void, *mut c_void, u64) -> Hresult;
            // SAFETY: ID3D12CommandQueue::Signal is slot 14.
            unsafe {
                let f: FnSignal = self.vtbl_fn(14);
                f(self.as_ptr(), fence.as_ptr(), value)
            }
        }
    }

    impl ComPtr<TagD3d12CommandAllocator> {
        fn reset(&self) -> Hresult {
            type FnReset = unsafe extern "system" fn(*mut c_void) -> Hresult;
            // SAFETY: ID3D12CommandAllocator::Reset is slot 8.
            unsafe {
                let f: FnReset = self.vtbl_fn(8);
                f(self.as_ptr())
            }
        }
    }

    impl ComPtr<TagD3d12GraphicsCommandList> {
        fn close(&self) -> Hresult {
            type FnClose = unsafe extern "system" fn(*mut c_void) -> Hresult;
            // SAFETY: ID3D12GraphicsCommandList::Close is slot 9.
            unsafe {
                let f: FnClose = self.vtbl_fn(9);
                f(self.as_ptr())
            }
        }

        fn reset(&self, allocator: &ComPtr<TagD3d12CommandAllocator>) -> Hresult {
            type FnReset =
                unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> Hresult;
            // SAFETY: ID3D12GraphicsCommandList::Reset is slot 10; null PSO is allowed.
            unsafe {
                let f: FnReset = self.vtbl_fn(10);
                f(self.as_ptr(), allocator.as_ptr(), ptr::null_mut())
            }
        }

        fn copy_buffer_region(
            &self,
            dst: &ComPtr<TagD3d12Resource>,
            dst_offset: u64,
            src: &ComPtr<TagD3d12Resource>,
            src_offset: u64,
            num_bytes: u64,
        ) {
            type FnCopyBuf =
                unsafe extern "system" fn(*mut c_void, *mut c_void, u64, *mut c_void, u64, u64);
            // SAFETY: ID3D12GraphicsCommandList::CopyBufferRegion is slot 15.
            unsafe {
                let f: FnCopyBuf = self.vtbl_fn(15);
                f(
                    self.as_ptr(),
                    dst.as_ptr(),
                    dst_offset,
                    src.as_ptr(),
                    src_offset,
                    num_bytes,
                );
            }
        }

        fn copy_texture_region(
            &self,
            dst: &D3d12TextureCopyLocation,
            src: &D3d12TextureCopyLocation,
        ) {
            type FnCopyTex = unsafe extern "system" fn(
                *mut c_void,
                *const D3d12TextureCopyLocation,
                u32,
                u32,
                u32,
                *const D3d12TextureCopyLocation,
                *const c_void,
            );
            // SAFETY: ID3D12GraphicsCommandList::CopyTextureRegion is slot 16.
            unsafe {
                let f: FnCopyTex = self.vtbl_fn(16);
                f(self.as_ptr(), dst, 0, 0, 0, src, ptr::null());
            }
        }

        fn resource_barrier_transition(
            &self,
            resource: &ComPtr<TagD3d12Resource>,
            state_before: u32,
            state_after: u32,
        ) {
            type FnBarrier =
                unsafe extern "system" fn(*mut c_void, u32, *const D3d12ResourceBarrier);
            let barrier = D3d12ResourceBarrier {
                barrier_type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                transition: D3d12ResourceTransitionBarrier {
                    resource: resource.as_ptr(),
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before,
                    state_after,
                },
            };
            // SAFETY: ID3D12GraphicsCommandList::ResourceBarrier is slot 26.
            unsafe {
                let f: FnBarrier = self.vtbl_fn(26);
                f(self.as_ptr(), 1, &barrier);
            }
        }

        fn clear_render_target_view(
            &self,
            rtv: D3d12CpuDescriptorHandle,
            color: &[f32; 4],
            rect: Option<&D3d12Rect>,
        ) {
            type FnClearRtv = unsafe extern "system" fn(
                *mut c_void,
                D3d12CpuDescriptorHandle,
                *const [f32; 4],
                u32,
                *const D3d12Rect,
            );
            let (count, ptr_rect) = match rect {
                Some(r) => (1u32, r as *const D3d12Rect),
                None => (0u32, ptr::null()),
            };
            // SAFETY: ID3D12GraphicsCommandList::ClearRenderTargetView is slot 48.
            unsafe {
                let f: FnClearRtv = self.vtbl_fn(48);
                f(self.as_ptr(), rtv, color, count, ptr_rect);
            }
        }
    }

    impl ComPtr<TagD3d12Fence> {
        fn get_completed_value(&self) -> u64 {
            type FnVal = unsafe extern "system" fn(*mut c_void) -> u64;
            // SAFETY: ID3D12Fence::GetCompletedValue is slot 8.
            unsafe {
                let f: FnVal = self.vtbl_fn(8);
                f(self.as_ptr())
            }
        }

        fn set_event_on_completion(&self, value: u64, event: &Win32Event) -> Hresult {
            type FnSetEv = unsafe extern "system" fn(*mut c_void, u64, Handle) -> Hresult;
            // SAFETY: ID3D12Fence::SetEventOnCompletion is slot 9.
            unsafe {
                let f: FnSetEv = self.vtbl_fn(9);
                f(self.as_ptr(), value, event.handle())
            }
        }
    }

    impl ComPtr<TagD3d12DescriptorHeap> {
        fn get_cpu_descriptor_handle_for_heap_start(&self) -> D3d12CpuDescriptorHandle {
            // CRITICAL x64 MSVC/MinGW COM ABI: returns D3D12_CPU_DESCRIPTOR_HANDLE via hidden out-ptr (RDX).
            type FnStart = unsafe extern "system" fn(
                *mut c_void,
                *mut D3d12CpuDescriptorHandle,
            ) -> *mut D3d12CpuDescriptorHandle;
            let mut out = D3d12CpuDescriptorHandle::default();
            // SAFETY: ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart is slot 9.
            unsafe {
                let f: FnStart = self.vtbl_fn(9);
                let _ = f(self.as_ptr(), &mut out);
            }
            out
        }
    }

    impl ComPtr<TagD3d12Resource> {
        fn map(&self, read_range: Option<&D3d12Range>) -> Result<*mut u8, Hresult> {
            type FnMap = unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const D3d12Range,
                *mut *mut c_void,
            ) -> Hresult;
            let range_ptr = read_range.map_or(ptr::null(), |r| r as *const D3d12Range);
            let mut data: *mut c_void = ptr::null_mut();
            // SAFETY: ID3D12Resource::Map is slot 8.
            let hr = unsafe {
                let f: FnMap = self.vtbl_fn(8);
                f(self.as_ptr(), 0, range_ptr, &mut data)
            };
            if hr < 0 {
                return Err(hr);
            }
            if data.is_null() {
                return Err(0x8000_4005u32 as i32);
            }
            Ok(data as *mut u8)
        }

        fn unmap(&self, written_range: Option<&D3d12Range>) {
            type FnUnmap = unsafe extern "system" fn(*mut c_void, u32, *const D3d12Range);
            let range_ptr = written_range.map_or(ptr::null(), |r| r as *const D3d12Range);
            // SAFETY: ID3D12Resource::Unmap is slot 9.
            unsafe {
                let f: FnUnmap = self.vtbl_fn(9);
                f(self.as_ptr(), 0, range_ptr);
            }
        }
    }

    // ---- Shared device bootstrap & fence wait helper ----

    struct Dx12Base {
        // Ordered child-first so Rust's top-to-bottom drop order releases children before parents.
        fence_event: Win32Event,
        fence: ComPtr<TagD3d12Fence>,
        cmd_list: ComPtr<TagD3d12GraphicsCommandList>,
        cmd_alloc: ComPtr<TagD3d12CommandAllocator>,
        cmd_queue: ComPtr<TagD3d12CommandQueue>,
        device: ComPtr<TagD3d12Device>,
        _adapter: ComPtr<TagDxgiAdapter1>,
        factory: ComPtr<TagDxgiFactory>,
        has_factory2: bool,
        adapter_name: String,
        vram_mb: f64,
        is_software_adapter: bool,
        feature_level_name: &'static str,
        d3d12_path: String,
        dxgi_path: String,
    }

    fn decode_utf16_z(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len]).trim().to_string()
    }

    fn create_dxgi_factory(libs: &Dx12Libs) -> Result<(ComPtr<TagDxgiFactory>, bool), String> {
        if let Some(f2) = libs.create_dxgi_factory2 {
            for iid in [&IID_IDXGIFACTORY4, &IID_IDXGIFACTORY2] {
                let mut raw: *mut c_void = ptr::null_mut();
                // SAFETY: Valid CreateDXGIFactory2 export with flags=0 and valid out-pointer.
                let hr = unsafe { f2(0, iid, &mut raw) };
                if hr >= 0 {
                    // SAFETY: S_OK guarantees a valid AddRef'd IDXGIFactory2/4 pointer.
                    if let Some(p) = unsafe { ComPtr::from_raw(raw) } {
                        return Ok((p, true));
                    }
                }
            }
        }

        if let Some(f1) = libs.create_dxgi_factory1 {
            for (iid, has_f2) in [
                (&IID_IDXGIFACTORY4, true),
                (&IID_IDXGIFACTORY2, true),
                (&IID_IDXGIFACTORY1, false),
            ] {
                let mut raw: *mut c_void = ptr::null_mut();
                // SAFETY: Valid CreateDXGIFactory1 export and valid out-pointer.
                let hr = unsafe { f1(iid, &mut raw) };
                if hr >= 0 {
                    // SAFETY: S_OK guarantees a valid AddRef'd IDXGIFactory pointer.
                    if let Some(p) = unsafe { ComPtr::from_raw(raw) } {
                        return Ok((p, has_f2));
                    }
                }
            }
        }

        Err("CreateDXGIFactory2 / CreateDXGIFactory1 failed for all factory IIDs".to_string())
    }

    enum BootstrapError {
        Skip(String),
        Fail(String),
    }

    fn bootstrap_dx12(wd: &WatchdogHandle) -> Result<Dx12Base, BootstrapError> {
        wd.beat("load_dlls", 0);
        let libs = load_dx12_libs().map_err(BootstrapError::Skip)?;

        wd.beat("create_dxgi_factory", 0);
        let (factory, has_factory2) = create_dxgi_factory(libs).map_err(BootstrapError::Fail)?;

        wd.beat("enum_adapters", 0);
        let mut chosen: Option<(ComPtr<TagDxgiAdapter1>, String, f64, bool)> = None;
        let mut fallback_sw: Option<(ComPtr<TagDxgiAdapter1>, String, f64, bool)> = None;

        for idx in 0..16u32 {
            match factory.enum_adapters1(idx) {
                Ok(adapter) => {
                    let desc = adapter.get_desc1().map_err(|hr| {
                        BootstrapError::Fail(format!(
                            "IDXGIAdapter1::GetDesc1({idx}) failed: {}",
                            format_hresult(hr)
                        ))
                    })?;
                    let name = decode_utf16_z(&desc.description);
                    let vram_mb = (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0);
                    let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                    if !is_sw && chosen.is_none() {
                        chosen = Some((adapter, name, vram_mb, false));
                        break;
                    } else if is_sw && fallback_sw.is_none() {
                        fallback_sw = Some((adapter, name, vram_mb, true));
                    }
                }
                Err(hr) if hr == DXGI_ERROR_NOT_FOUND => break,
                Err(hr) => {
                    return Err(BootstrapError::Fail(format!(
                        "EnumAdapters1({idx}) failed: {}",
                        format_hresult(hr)
                    )));
                }
            }
        }

        let (adapter, adapter_name, vram_mb, is_software_adapter) = chosen
            .or(fallback_sw)
            .ok_or_else(|| BootstrapError::Fail("DXGI EnumAdapters1 found 0 adapters".to_string()))?;

        wd.beat("create_device", 0);
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let mut fl_name = "12_0";
        // SAFETY: Valid D3D12CreateDevice export and valid IDXGIAdapter1 pointer.
        let mut hr = unsafe {
            (libs.d3d12_create_device)(
                adapter.as_ptr(),
                D3D_FEATURE_LEVEL_12_0,
                &IID_ID3D12DEVICE,
                &mut dev_raw,
            )
        };
        if hr < 0 {
            dev_raw = ptr::null_mut();
            fl_name = "11_0";
            // SAFETY: Fallback to D3D_FEATURE_LEVEL_11_0 with valid adapter pointer.
            hr = unsafe {
                (libs.d3d12_create_device)(
                    adapter.as_ptr(),
                    D3D_FEATURE_LEVEL_11_0,
                    &IID_ID3D12DEVICE,
                    &mut dev_raw,
                )
            };
        }
        if hr < 0 {
            return Err(BootstrapError::Fail(format!(
                "D3D12CreateDevice failed on '{}' (d3d12={}, dxgi={}): {}",
                adapter_name,
                libs.d3d12_path,
                libs.dxgi_path,
                format_hresult(hr)
            )));
        }
        // SAFETY: S_OK guarantees a valid AddRef'd ID3D12Device pointer.
        let device = unsafe { ComPtr::<TagD3d12Device>::from_raw(dev_raw) }.ok_or_else(|| {
            BootstrapError::Fail("D3D12CreateDevice returned S_OK with null device".to_string())
        })?;

        wd.beat("create_queue", 0);
        let qdesc = D3d12CommandQueueDesc {
            queue_type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
            flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            node_mask: 0,
        };
        let cmd_queue = device.create_command_queue(&qdesc).map_err(|hr| {
            BootstrapError::Fail(format!(
                "CreateCommandQueue(DIRECT) failed: {}",
                format_hresult(hr)
            ))
        })?;

        wd.beat("create_allocator", 0);
        let cmd_alloc = device
            .create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(|hr| {
                BootstrapError::Fail(format!(
                    "CreateCommandAllocator(DIRECT) failed: {}",
                    format_hresult(hr)
                ))
            })?;

        wd.beat("create_command_list", 0);
        let cmd_list = device
            .create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &cmd_alloc)
            .map_err(|hr| {
                BootstrapError::Fail(format!(
                    "CreateCommandList(DIRECT) failed: {}",
                    format_hresult(hr)
                ))
            })?;
        // Command lists start in the recording state; close immediately so callers can cleanly Reset.
        let close_hr = cmd_list.close();
        if close_hr < 0 {
            return Err(BootstrapError::Fail(format!(
                "Initial CommandList::Close failed: {}",
                format_hresult(close_hr)
            )));
        }

        wd.beat("create_fence", 0);
        let fence = device
            .create_fence(0, D3D12_FENCE_FLAG_NONE)
            .map_err(|hr| {
                BootstrapError::Fail(format!("CreateFence failed: {}", format_hresult(hr)))
            })?;
        let fence_event = Win32Event::new().map_err(BootstrapError::Fail)?;

        Ok(Dx12Base {
            fence_event,
            fence,
            cmd_list,
            cmd_alloc,
            cmd_queue,
            device,
            _adapter: adapter,
            factory,
            has_factory2,
            adapter_name,
            vram_mb,
            is_software_adapter,
            feature_level_name: fl_name,
            d3d12_path: libs.d3d12_path.clone(),
            dxgi_path: libs.dxgi_path.clone(),
        })
    }

    impl Dx12Base {
        fn wait_fence(
            &self,
            target_value: u64,
            timeout_ms: u32,
            stage: &str,
            frame: u64,
            wd: &WatchdogHandle,
        ) -> Result<(), String> {
            wd.beat(stage, frame);
            if self.fence.get_completed_value() >= target_value {
                return Ok(());
            }
            let hr = self
                .fence
                .set_event_on_completion(target_value, &self.fence_event);
            if hr < 0 {
                return Err(format!(
                    "ID3D12Fence::SetEventOnCompletion({target_value}) failed: {}",
                    format_hresult(hr)
                ));
            }
            // SAFETY: `self.fence_event.handle()` is a valid Win32 event handle; bounded timeout prevents deadlock.
            let wait_rc = unsafe { WaitForSingleObject(self.fence_event.handle(), timeout_ms) };
            match wait_rc {
                WAIT_OBJECT_0 => Ok(()),
                WAIT_TIMEOUT => {
                    let completed = self.fence.get_completed_value();
                    let removed = self.device.get_device_removed_reason();
                    Err(format!(
                        "D3D12 fence timeout after {timeout_ms}ms at stage={stage} frame={frame} \
                         (completed={completed}, target={target_value}, removed_reason={})",
                        format_hresult(removed)
                    ))
                }
                other => {
                    // SAFETY: GetLastError has no preconditions.
                    let err = unsafe { GetLastError() };
                    Err(format!(
                        "WaitForSingleObject returned 0x{other:08X} (GetLastError={err})"
                    ))
                }
            }
        }
    }

    fn buffer_desc(size_bytes: u64) -> D3d12ResourceDesc {
        D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            alignment: 0,
            width: size_bytes,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_UNKNOWN,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            flags: D3D12_RESOURCE_FLAG_NONE,
        }
    }

    fn heap_props(heap_type: u32) -> D3d12HeapProperties {
        D3d12HeapProperties {
            heap_type,
            cpu_page_property: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
            memory_pool_preference: D3D12_MEMORY_POOL_UNKNOWN,
            creation_node_mask: 1,
            visible_node_mask: 1,
        }
    }

    fn map_bootstrap_err(err: BootstrapError) -> CaseOutcome {
        match err {
            BootstrapError::Skip(reason) => CaseOutcome::Skip(reason),
            BootstrapError::Fail(error) => CaseOutcome::Fail {
                error,
                metrics: TestMetrics::default(),
            },
        }
    }

    fn fence_timeout_ms(wd: &WatchdogHandle) -> u32 {
        // Leave headroom below the suite watchdog so we return a clean diagnostic error instead of aborting.
        let half = wd.timeout_ms().saturating_mul(3) / 4;
        half.clamp(3_000, 15_000) as u32
    }

    // ---- Test 1: dx12_device_and_queues ----

    pub fn test_device_and_queues(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        let base = match bootstrap_dx12(wd) {
            Ok(b) => b,
            Err(e) => return map_bootstrap_err(e),
        };

        wd.beat("verify_device_ready", 0);
        let removed = base.device.get_device_removed_reason();
        if removed < 0 {
            return CaseOutcome::Fail {
                error: format!(
                    "D3D12 device already removed after creation: {}",
                    format_hresult(removed)
                ),
                metrics: TestMetrics {
                    vram_mb: Some(base.vram_mb),
                    notes: format!("adapter={} d3d12={}", base.adapter_name, base.d3d12_path),
                    ..TestMetrics::default()
                },
            };
        }

        // Quick null-op fence signal round-trip proves command queue + fence signaling works.
        let sig_hr = base.cmd_queue.signal(&base.fence, 1);
        if sig_hr < 0 {
            return CaseOutcome::Fail {
                error: format!("CommandQueue::Signal(1) failed: {}", format_hresult(sig_hr)),
                metrics: TestMetrics {
                    vram_mb: Some(base.vram_mb),
                    ..TestMetrics::default()
                },
            };
        }
        if let Err(e) = base.wait_fence(1, fence_timeout_ms(wd), "wait_init_fence", 0, wd) {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics {
                    vram_mb: Some(base.vram_mb),
                    ..TestMetrics::default()
                },
            };
        }

        let sw_tag = if base.is_software_adapter {
            " [SOFTWARE/WARP]"
        } else {
            ""
        };
        CaseOutcome::Pass(TestMetrics {
            vram_mb: Some(base.vram_mb),
            notes: format!(
                "adapter='{}'{sw_tag} fl={} d3d12={} dxgi={}",
                base.adapter_name, base.feature_level_name, base.d3d12_path, base.dxgi_path
            ),
            ..TestMetrics::default()
        })
    }

    // ---- Test 2: dx12_upload_readback_and_fence ----

    pub fn test_upload_readback_and_fence(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        const BUF_SIZE: usize = 4 * 1024 * 1024; // 4 MiB

        let base = match bootstrap_dx12(wd) {
            Ok(b) => b,
            Err(e) => return map_bootstrap_err(e),
        };

        let fail = |error: String| CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(base.vram_mb),
                notes: format!("adapter='{}'", base.adapter_name),
                ..TestMetrics::default()
            },
        };

        let desc = buffer_desc(BUF_SIZE as u64);

        wd.beat("create_upload_buf", 0);
        let upload_buf = match base.device.create_committed_resource(
            &heap_props(D3D12_HEAP_TYPE_UPLOAD),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        ) {
            Ok(r) => r,
            Err(hr) => {
                return fail(format!(
                    "CreateCommittedResource(UPLOAD 4 MiB) failed: {}",
                    format_hresult(hr)
                ));
            }
        };

        wd.beat("create_default_buf", 0);
        let default_buf = match base.device.create_committed_resource(
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ) {
            Ok(r) => r,
            Err(hr) => {
                return fail(format!(
                    "CreateCommittedResource(DEFAULT 4 MiB) failed: {}",
                    format_hresult(hr)
                ));
            }
        };

        wd.beat("create_readback_buf", 0);
        let readback_buf = match base.device.create_committed_resource(
            &heap_props(D3D12_HEAP_TYPE_READBACK),
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COPY_DEST,
        ) {
            Ok(r) => r,
            Err(hr) => {
                return fail(format!(
                    "CreateCommittedResource(READBACK 4 MiB) failed: {}",
                    format_hresult(hr)
                ));
            }
        };

        wd.beat("fill_upload", 0);
        let zero_range = D3d12Range { begin: 0, end: 0 };
        let expected_crc = {
            let ptr = match upload_buf.map(Some(&zero_range)) {
                Ok(p) => p,
                Err(hr) => return fail(format!("UPLOAD Map failed: {}", format_hresult(hr))),
            };
            // SAFETY: `upload_buf` is a mapped 4 MiB UPLOAD buffer valid until `unmap`.
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr, BUF_SIZE) };
            fill_deterministic_pattern(slice, 0xD312_2026);
            let crc = crc32(slice);
            upload_buf.unmap(None);
            crc
        };

        wd.beat("record_copy", 0);
        let hr = base.cmd_alloc.reset();
        if hr < 0 {
            return fail(format!("CommandAllocator::Reset failed: {}", format_hresult(hr)));
        }
        let hr = base.cmd_list.reset(&base.cmd_alloc);
        if hr < 0 {
            return fail(format!("CommandList::Reset failed: {}", format_hresult(hr)));
        }

        base.cmd_list
            .copy_buffer_region(&default_buf, 0, &upload_buf, 0, BUF_SIZE as u64);
        base.cmd_list.resource_barrier_transition(
            &default_buf,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        base.cmd_list
            .copy_buffer_region(&readback_buf, 0, &default_buf, 0, BUF_SIZE as u64);

        let hr = base.cmd_list.close();
        if hr < 0 {
            return fail(format!("CommandList::Close failed: {}", format_hresult(hr)));
        }

        wd.beat("execute_and_signal", 0);
        base.cmd_queue.execute_command_list(&base.cmd_list);
        let hr = base.cmd_queue.signal(&base.fence, 1);
        if hr < 0 {
            return fail(format!("CommandQueue::Signal failed: {}", format_hresult(hr)));
        }

        if let Err(e) = base.wait_fence(1, fence_timeout_ms(wd), "wait_copy_fence", 0, wd) {
            return fail(e);
        }

        wd.beat("verify_readback_crc", 0);
        let full_range = D3d12Range {
            begin: 0,
            end: BUF_SIZE,
        };
        let actual_crc = {
            let ptr = match readback_buf.map(Some(&full_range)) {
                Ok(p) => p,
                Err(hr) => return fail(format!("READBACK Map failed: {}", format_hresult(hr))),
            };
            // SAFETY: `readback_buf` is a mapped 4 MiB READBACK buffer after GPU fence completion.
            let slice = unsafe { std::slice::from_raw_parts(ptr, BUF_SIZE) };
            let crc = crc32(slice);
            readback_buf.unmap(Some(&zero_range));
            crc
        };

        if actual_crc != expected_crc {
            return CaseOutcome::Fail {
                error: format!(
                    "4 MiB UPLOAD->DEFAULT->READBACK CRC32 mismatch: expected=0x{expected_crc:08X}, actual=0x{actual_crc:08X}"
                ),
                metrics: TestMetrics {
                    crc32: Some(actual_crc),
                    vram_mb: Some(base.vram_mb),
                    notes: format!("expected=0x{expected_crc:08X}"),
                    ..TestMetrics::default()
                },
            };
        }

        CaseOutcome::Pass(TestMetrics {
            crc32: Some(actual_crc),
            vram_mb: Some(base.vram_mb),
            notes: format!(
                "4 MiB UPLOAD->DEFAULT->READBACK exact match crc=0x{actual_crc:08X}"
            ),
            ..TestMetrics::default()
        })
    }

    // ---- Test 3: dx12_graphics_rtt_crc ----

    pub fn test_graphics_rtt_crc(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        let base = match bootstrap_dx12(wd) {
            Ok(b) => b,
            Err(e) => return map_bootstrap_err(e),
        };

        let width = cfg.width.clamp(64, 1920);
        let height = cfg.height.clamp(64, 1080);

        let fail = |error: String| CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                vram_mb: Some(base.vram_mb),
                notes: format!("rtt={width}x{height} adapter='{}'", base.adapter_name),
                ..TestMetrics::default()
            },
        };

        wd.beat("create_rtv_heap", 0);
        let heap_desc = D3d12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: 1,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        };
        let rtv_heap = match base.device.create_descriptor_heap(&heap_desc) {
            Ok(h) => h,
            Err(hr) => {
                return fail(format!(
                    "CreateDescriptorHeap(RTV) failed: {}",
                    format_hresult(hr)
                ));
            }
        };
        let rtv_handle = rtv_heap.get_cpu_descriptor_handle_for_heap_start();

        wd.beat("create_rtt_texture", 0);
        let rt_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: width as u64,
            height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let rt_tex = match base.device.create_committed_resource(
            &heap_props(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            &rt_desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        ) {
            Ok(r) => r,
            Err(hr) => {
                return fail(format!(
                    "CreateCommittedResource(RT Texture2D {width}x{height}) failed: {}",
                    format_hresult(hr)
                ));
            }
        };

        base.device.create_render_target_view(&rt_tex, rtv_handle);

        let (layout, _num_rows, _row_size, total_bytes) =
            base.device.get_copyable_footprints(&rt_desc);
        let readback_size = total_bytes.max(
            (layout.footprint.row_pitch as u64).saturating_mul(height as u64),
        );
        if readback_size == 0 || layout.footprint.row_pitch == 0 {
            return fail(format!(
                "GetCopyableFootprints returned invalid layout (row_pitch={}, total_bytes={total_bytes})",
                layout.footprint.row_pitch
            ));
        }

        wd.beat("create_rtt_readback", 0);
        let readback_buf = match base.device.create_committed_resource(
            &heap_props(D3D12_HEAP_TYPE_READBACK),
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(readback_size),
            D3D12_RESOURCE_STATE_COPY_DEST,
        ) {
            Ok(r) => r,
            Err(hr) => {
                return fail(format!(
                    "CreateCommittedResource(RTT readback {readback_size} bytes) failed: {}",
                    format_hresult(hr)
                ));
            }
        };

        let zero_range = D3d12Range { begin: 0, end: 0 };
        let read_range = D3d12Range {
            begin: 0,
            end: readback_size as usize,
        };
        let mut checks = Vec::with_capacity(2);

        for frame_idx in 1u64..=2 {
            wd.beat("rtt_record", frame_idx);
            let hr = base.cmd_alloc.reset();
            if hr < 0 {
                return fail(format!(
                    "CommandAllocator::Reset(frame {frame_idx}) failed: {}",
                    format_hresult(hr)
                ));
            }
            let hr = base.cmd_list.reset(&base.cmd_alloc);
            if hr < 0 {
                return fail(format!(
                    "CommandList::Reset(frame {frame_idx}) failed: {}",
                    format_hresult(hr)
                ));
            }

            let (bg, bar) = animated_frame_colors(frame_idx * 37);
            let (left, top, right, bottom) = animated_bar_rect(frame_idx * 5, width, height);
            let bar_rect = D3d12Rect {
                left,
                top,
                right,
                bottom,
            };

            base.cmd_list.clear_render_target_view(rtv_handle, &bg, None);
            base.cmd_list
                .clear_render_target_view(rtv_handle, &bar, Some(&bar_rect));

            base.cmd_list.resource_barrier_transition(
                &rt_tex,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );

            let dst_loc = D3d12TextureCopyLocation {
                resource: readback_buf.as_ptr(),
                copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                u: D3d12TextureCopyLocationUnion {
                    placed_footprint: layout,
                },
            };
            let src_loc = D3d12TextureCopyLocation {
                resource: rt_tex.as_ptr(),
                copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                u: D3d12TextureCopyLocationUnion {
                    subresource_index: 0,
                },
            };
            base.cmd_list.copy_texture_region(&dst_loc, &src_loc);

            base.cmd_list.resource_barrier_transition(
                &rt_tex,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );

            let hr = base.cmd_list.close();
            if hr < 0 {
                return fail(format!(
                    "CommandList::Close(frame {frame_idx}) failed: {}",
                    format_hresult(hr)
                ));
            }

            wd.beat("rtt_execute", frame_idx);
            base.cmd_queue.execute_command_list(&base.cmd_list);
            let hr = base.cmd_queue.signal(&base.fence, frame_idx);
            if hr < 0 {
                return fail(format!(
                    "CommandQueue::Signal(frame {frame_idx}) failed: {}",
                    format_hresult(hr)
                ));
            }

            if let Err(e) = base.wait_fence(
                frame_idx,
                fence_timeout_ms(wd),
                "rtt_wait_fence",
                frame_idx,
                wd,
            ) {
                return fail(e);
            }

            wd.beat("rtt_readback_crc", frame_idx);
            let ptr = match readback_buf.map(Some(&read_range)) {
                Ok(p) => p,
                Err(hr) => {
                    return fail(format!(
                        "RTT READBACK Map(frame {frame_idx}) failed: {}",
                        format_hresult(hr)
                    ));
                }
            };
            // SAFETY: `readback_buf` is mapped for `readback_size` bytes after fence wait.
            let slice = unsafe { std::slice::from_raw_parts(ptr, readback_size as usize) };
            let offset = layout.offset as usize;
            let pixel_slice = slice.get(offset..).unwrap_or(slice);
            let check = inspect_rgba_frame(
                pixel_slice,
                width,
                height,
                layout.footprint.row_pitch as usize,
            );
            readback_buf.unmap(Some(&zero_range));
            checks.push(check);
        }

        if let Err(err) = verify_frame_change(&checks[0], &checks[1], true) {
            return CaseOutcome::Fail {
                error: format!("RTT frame verification failed: {err}"),
                metrics: TestMetrics {
                    frames: 2,
                    crc32: Some(checks[1].crc32),
                    unique_frames: if checks[0].crc32 == checks[1].crc32 { 1 } else { 2 },
                    vram_mb: Some(base.vram_mb),
                    notes: format!(
                        "f1=0x{:08X} f2=0x{:08X} ({width}x{height}, pitch={})",
                        checks[0].crc32, checks[1].crc32, layout.footprint.row_pitch
                    ),
                    ..TestMetrics::default()
                },
            };
        }

        CaseOutcome::Pass(TestMetrics {
            frames: 2,
            crc32: Some(checks[1].crc32),
            unique_frames: 2,
            vram_mb: Some(base.vram_mb),
            notes: format!(
                "{width}x{height} BGRA8 pitch={} f1=0x{:08X} f2=0x{:08X}",
                layout.footprint.row_pitch, checks[0].crc32, checks[1].crc32
            ),
            ..TestMetrics::default()
        })
    }

    // ---- Test 4: dx12_swapchain_present_stress ----

    pub fn test_swapchain_present_stress(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        const BUFFER_COUNT: usize = 3;

        let base = match bootstrap_dx12(wd) {
            Ok(b) => b,
            Err(e) => return map_bootstrap_err(e),
        };
        if !base.has_factory2 {
            return CaseOutcome::Fail {
                error: "IDXGIFactory2 (CreateSwapChainForHwnd) unavailable on DXGI factory"
                    .to_string(),
                metrics: TestMetrics {
                    vram_mb: Some(base.vram_mb),
                    ..TestMetrics::default()
                },
            };
        }

        let fail = |error: String, frame_times: &[f64]| {
            let (fps, p50_ms, p99_ms) = compute_frame_stats(frame_times);
            CaseOutcome::Fail {
                error,
                metrics: TestMetrics {
                    frames: frame_times.len() as u64,
                    fps,
                    p50_ms,
                    p99_ms,
                    vram_mb: Some(base.vram_mb),
                    notes: format!("adapter='{}'", base.adapter_name),
                    ..TestMetrics::default()
                },
            }
        };

        wd.beat("create_window", 0);
        let mut win = match TestWindow::new(
            "Helios GPU Suite - DX12",
            cfg.width,
            cfg.height,
            cfg.fullscreen,
        ) {
            Ok(w) => w,
            Err(e) => return fail(format!("TestWindow::new failed: {e}"), &[]),
        };

        let mut cur_w = win.width();
        let mut cur_h = win.height();

        wd.beat("create_swapchain", 0);
        let sc_desc = DxgiSwapChainDesc1 {
            width: cur_w,
            height: cur_h,
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            stereo: 0,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            buffer_count: BUFFER_COUNT as u32,
            scaling: DXGI_SCALING_STRETCH,
            swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
            flags: 0,
        };
        let sc1 = match base
            .factory
            .create_swap_chain_for_hwnd(&base.cmd_queue, win.hwnd(), &sc_desc)
        {
            Ok(sc) => sc,
            Err(hr) => {
                return fail(
                    format!("CreateSwapChainForHwnd({cur_w}x{cur_h}) failed: {}", format_hresult(hr)),
                    &[],
                );
            }
        };
        let _ = base
            .factory
            .make_window_association(win.hwnd(), DXGI_MWA_NO_ALT_ENTER);

        let sc3: ComPtr<TagDxgiSwapChain3> = match sc1.query_interface(&IID_IDXGISWAPCHAIN3) {
            Ok(sc) => sc,
            Err(hr) => {
                return fail(
                    format!("QueryInterface(IDXGISwapChain3) failed: {}", format_hresult(hr)),
                    &[],
                );
            }
        };
        drop(sc1);

        wd.beat("create_swapchain_rtvs", 0);
        let rtv_heap = match base.device.create_descriptor_heap(&D3d12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            num_descriptors: BUFFER_COUNT as u32,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            node_mask: 0,
        }) {
            Ok(h) => h,
            Err(hr) => {
                return fail(
                    format!("CreateDescriptorHeap(RTV x3) failed: {}", format_hresult(hr)),
                    &[],
                );
            }
        };
        let rtv_inc = base
            .device
            .get_descriptor_handle_increment_size(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
            as usize;
        let rtv_base = rtv_heap.get_cpu_descriptor_handle_for_heap_start();

        let rtv_handle = |idx: usize| D3d12CpuDescriptorHandle {
            ptr: rtv_base.ptr + idx * rtv_inc,
        };

        let acquire_backbuffers = |sc: &ComPtr<TagDxgiSwapChain3>| -> Result<Vec<ComPtr<TagD3d12Resource>>, String> {
            let mut bufs = Vec::with_capacity(BUFFER_COUNT);
            for i in 0..BUFFER_COUNT {
                let buf = sc.get_buffer(i as u32).map_err(|hr| {
                    format!("IDXGISwapChain3::GetBuffer({i}) failed: {}", format_hresult(hr))
                })?;
                base.device.create_render_target_view(&buf, rtv_handle(i));
                bufs.push(buf);
            }
            Ok(bufs)
        };

        let mut backbuffers = match acquire_backbuffers(&sc3) {
            Ok(b) => b,
            Err(e) => return fail(e, &[]),
        };

        let mut allocators = Vec::with_capacity(BUFFER_COUNT);
        for i in 0..BUFFER_COUNT {
            match base
                .device
                .create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            {
                Ok(a) => allocators.push(a),
                Err(hr) => {
                    return fail(
                        format!(
                            "CreateCommandAllocator(slot {i}) failed: {}",
                            format_hresult(hr)
                        ),
                        &[],
                    );
                }
            }
        }

        let total_frames = cfg.effective_frames(500) as u64;
        let mut frame_times_ms = Vec::with_capacity(total_frames as usize);
        let mut fence_values = [0u64; BUFFER_COUNT];
        let mut fence_counter = 0u64;
        let timeout_ms = fence_timeout_ms(wd);
        let mut resizes_done = 0u32;

        for frame in 0..total_frames {
            // In --stream-stress mode, exercise mid-run ResizeBuffers (res -> 1280x720 -> res).
            if cfg.stream_stress && total_frames >= 300 {
                let resize_target = if frame == 150 && (cur_w != 1280 || cur_h != 720) {
                    Some((1280u32, 720u32))
                } else if frame == 300 && (cur_w != cfg.width || cur_h != cfg.height) {
                    Some((cfg.width, cfg.height))
                } else {
                    None
                };

                if let Some((new_w, new_h)) = resize_target {
                    wd.beat("resize_drain_gpu", frame);
                    if fence_counter > 0 {
                        if let Err(e) = base.wait_fence(
                            fence_counter,
                            timeout_ms,
                            "resize_wait_fence",
                            frame,
                            wd,
                        ) {
                            return fail(e, &frame_times_ms);
                        }
                    }
                    // All backbuffer COM refs MUST be released before ResizeBuffers.
                    backbuffers.clear();
                    fence_values = [fence_counter; BUFFER_COUNT];
                    let _ = win.resize(new_w, new_h);
                    cur_w = win.width();
                    cur_h = win.height();

                    wd.beat("resize_buffers", frame);
                    let hr = sc3.resize_buffers(
                        BUFFER_COUNT as u32,
                        cur_w,
                        cur_h,
                        DXGI_FORMAT_B8G8R8A8_UNORM,
                        0,
                    );
                    if hr < 0 {
                        return fail(
                            format!(
                                "IDXGISwapChain3::ResizeBuffers({cur_w}x{cur_h}) at frame {frame} failed: {}",
                                format_hresult(hr)
                            ),
                            &frame_times_ms,
                        );
                    }
                    backbuffers = match acquire_backbuffers(&sc3) {
                        Ok(b) => b,
                        Err(e) => return fail(e, &frame_times_ms),
                    };
                    resizes_done += 1;
                }
            }

            let t0 = Instant::now();

            wd.beat("pump_messages", frame);
            let _ = win.pump_messages();

            wd.beat("get_backbuffer_idx", frame);
            let bb_idx = sc3.get_current_back_buffer_index() as usize;
            if bb_idx >= BUFFER_COUNT {
                return fail(
                    format!(
                        "GetCurrentBackBufferIndex returned out-of-range index {bb_idx} (count={BUFFER_COUNT})"
                    ),
                    &frame_times_ms,
                );
            }

            if fence_values[bb_idx] > 0 {
                if let Err(e) = base.wait_fence(
                    fence_values[bb_idx],
                    timeout_ms,
                    "wait_slot_fence",
                    frame,
                    wd,
                ) {
                    return fail(e, &frame_times_ms);
                }
            }

            wd.beat("record", frame);
            let hr = allocators[bb_idx].reset();
            if hr < 0 {
                return fail(
                    format!(
                        "CommandAllocator::Reset(frame {frame}) failed: {}",
                        format_hresult(hr)
                    ),
                    &frame_times_ms,
                );
            }
            let hr = base.cmd_list.reset(&allocators[bb_idx]);
            if hr < 0 {
                return fail(
                    format!(
                        "CommandList::Reset(frame {frame}) failed: {}",
                        format_hresult(hr)
                    ),
                    &frame_times_ms,
                );
            }

            base.cmd_list.resource_barrier_transition(
                &backbuffers[bb_idx],
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );

            let (bg, bar) = animated_frame_colors(frame);
            let (left, top, right, bottom) = animated_bar_rect(frame, cur_w, cur_h);
            let bar_rect = D3d12Rect {
                left,
                top,
                right,
                bottom,
            };
            base.cmd_list
                .clear_render_target_view(rtv_handle(bb_idx), &bg, None);
            base.cmd_list
                .clear_render_target_view(rtv_handle(bb_idx), &bar, Some(&bar_rect));

            base.cmd_list.resource_barrier_transition(
                &backbuffers[bb_idx],
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PRESENT,
            );

            let hr = base.cmd_list.close();
            if hr < 0 {
                return fail(
                    format!(
                        "CommandList::Close(frame {frame}) failed: {}",
                        format_hresult(hr)
                    ),
                    &frame_times_ms,
                );
            }

            wd.beat("execute", frame);
            base.cmd_queue.execute_command_list(&base.cmd_list);

            wd.beat("present", frame);
            let hr = sc3.present(0, 0);
            if hr < 0 {
                let extra = if hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET {
                    format!(
                        ", removed_reason={}",
                        format_hresult(base.device.get_device_removed_reason())
                    )
                } else {
                    String::new()
                };
                return fail(
                    format!(
                        "IDXGISwapChain3::Present(0, 0) failed at frame {frame}: {}{extra}",
                        format_hresult(hr)
                    ),
                    &frame_times_ms,
                );
            }

            wd.beat("signal_fence", frame);
            fence_counter += 1;
            let hr = base.cmd_queue.signal(&base.fence, fence_counter);
            if hr < 0 {
                return fail(
                    format!(
                        "CommandQueue::Signal({fence_counter}) failed at frame {frame}: {}",
                        format_hresult(hr)
                    ),
                    &frame_times_ms,
                );
            }
            fence_values[bb_idx] = fence_counter;

            frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }

        // Drain all in-flight GPU work before releasing swapchain backbuffers and allocators.
        if fence_counter > 0 {
            if let Err(e) = base.wait_fence(
                fence_counter,
                timeout_ms,
                "drain_final_fence",
                total_frames,
                wd,
            ) {
                return fail(e, &frame_times_ms);
            }
        }

        // Release backbuffers explicitly before dropping swapchain.
        drop(backbuffers);
        drop(sc3);

        let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
        CaseOutcome::Pass(TestMetrics {
            frames: total_frames,
            fps,
            p50_ms,
            p99_ms,
            unique_frames: total_frames.min(u32::MAX as u64) as u32,
            vram_mb: Some(base.vram_mb),
            notes: format!(
                "{cur_w}x{cur_h} FLIP_DISCARD x{BUFFER_COUNT} resizes={resizes_done} adapter='{}'",
                base.adapter_name
            ),
            ..TestMetrics::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crc::crc32;

    #[test]
    fn deterministic_pattern_is_reproducible_and_non_zero() {
        let mut a = vec![0u8; 4096];
        let mut b = vec![0u8; 4096];
        fill_deterministic_pattern(&mut a, 0xD312_2026);
        fill_deterministic_pattern(&mut b, 0xD312_2026);
        assert_eq!(a, b);
        assert_ne!(crc32(&a), 0);
        assert_ne!(crc32(&a), crc32(&vec![0u8; 4096]));
    }

    #[test]
    fn animated_colors_and_bars_change_across_frames() {
        let (bg1, bar1) = animated_frame_colors(1);
        let (bg2, bar2) = animated_frame_colors(40);
        assert_ne!(bg1, bg2);
        assert_ne!(bar1, bar2);

        let r1 = animated_bar_rect(0, 1920, 1080);
        let r2 = animated_bar_rect(10, 1920, 1080);
        assert_ne!(r1, r2);
        assert!(r1.0 >= 0 && r1.2 <= 1920 && r1.0 < r1.2);
        assert!(r1.1 >= 0 && r1.3 <= 1080 && r1.1 < r1.3);
    }

    #[test]
    fn hresult_formatting_labels_known_codes() {
        assert!(format_hresult(0).contains("S_OK"));
        assert!(format_hresult(0x887A_0005u32 as i32).contains("DXGI_ERROR_DEVICE_REMOVED"));
        assert_eq!(format_hresult(0x1234_5678), "0x12345678");
    }
}
