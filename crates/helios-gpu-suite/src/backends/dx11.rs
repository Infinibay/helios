//! DirectX 11 GPU test backend (runs through DXVK `d3d11.dll` + `dxgi.dll` on Windows).
//!
//! Uses dynamic `LoadLibraryA` / `GetProcAddress` loading and minimal manual COM vtable FFI
//! verified against MinGW-w64 `d3d11.h`, `dxgi.h`, `d3dcommon.h`, and `d3dcompiler.h` so
//! `x86_64-pc-windows-gnu` cross-compiles cleanly with zero heavy Windows crate bloat.

#[cfg(not(windows))]
use crate::backends::CaseOutcome;
use crate::backends::run_case;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx11";

pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    if let Some(r) = run_case(API, "dx11_device_and_adapter", cfg, wd, test_device_and_adapter) {
        results.push(r);
    }
    if let Some(r) = run_case(API, "dx11_shaders_and_rtt", cfg, wd, test_shaders_and_rtt) {
        results.push(r);
    }
    if let Some(r) = run_case(
        API,
        "dx11_dynamic_buffers_and_compute",
        cfg,
        wd,
        test_dynamic_buffers_and_compute,
    ) {
        results.push(r);
    }
    if let Some(r) = run_case(
        API,
        "dx11_swapchain_present_stress",
        cfg,
        wd,
        test_swapchain_present_stress,
    ) {
        results.push(r);
    }

    results
}

#[cfg(not(windows))]
fn test_device_and_adapter(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 11 tests require Windows".to_string())
}

#[cfg(not(windows))]
fn test_shaders_and_rtt(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 11 tests require Windows".to_string())
}

#[cfg(not(windows))]
fn test_dynamic_buffers_and_compute(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 11 tests require Windows".to_string())
}

#[cfg(not(windows))]
fn test_swapchain_present_stress(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 11 tests require Windows".to_string())
}

#[cfg(windows)]
use win_impl::{
    test_device_and_adapter, test_dynamic_buffers_and_compute, test_shaders_and_rtt,
    test_swapchain_present_stress,
};

#[cfg(windows)]
mod win_impl {
    use crate::backends::CaseOutcome;
    use crate::crc::{crc32, crc32_u32, inspect_rgba_frame, verify_frame_change};
    use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
    use crate::watchdog::WatchdogHandle;
    use crate::win32_window::TestWindow;
    use std::ffi::{c_char, c_void};
    use std::mem::{size_of, transmute_copy, MaybeUninit};
    use std::ptr;
    use std::time::Instant;

    type Hmodule = *mut c_void;
    type Hwnd = *mut c_void;
    type Hresult = i32;

    const S_OK: Hresult = 0;
    const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    const DXGI_MWA_NO_ALT_ENTER: u32 = 2;

    const DXGI_FORMAT_UNKNOWN: u32 = 0;
    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;

    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const DXGI_SWAP_EFFECT_DISCARD: u32 = 0;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

    const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
    const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;

    const D3D_FEATURE_LEVEL_11_1: u32 = 0xB100;
    const D3D_FEATURE_LEVEL_11_0: u32 = 0xB000;
    const D3D_FEATURE_LEVEL_10_1: u32 = 0xA100;
    const D3D_FEATURE_LEVEL_10_0: u32 = 0xA000;

    const D3D11_SDK_VERSION: u32 = 7;

    const D3D11_USAGE_DEFAULT: u32 = 0;
    const D3D11_USAGE_DYNAMIC: u32 = 2;
    const D3D11_USAGE_STAGING: u32 = 3;

    const D3D11_BIND_VERTEX_BUFFER: u32 = 0x1;
    const D3D11_BIND_CONSTANT_BUFFER: u32 = 0x4;
    const D3D11_BIND_RENDER_TARGET: u32 = 0x20;
    const D3D11_BIND_UNORDERED_ACCESS: u32 = 0x80;

    const D3D11_CPU_ACCESS_WRITE: u32 = 0x10000;
    const D3D11_CPU_ACCESS_READ: u32 = 0x20000;

    const D3D11_RESOURCE_MISC_BUFFER_STRUCTURED: u32 = 0x40;

    const D3D11_MAP_READ: u32 = 1;
    const D3D11_MAP_WRITE_DISCARD: u32 = 4;

    const D3D11_UAV_DIMENSION_BUFFER: u32 = 1;
    const D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;

    const D3D11_FILL_SOLID: u32 = 3;
    const D3D11_CULL_NONE: u32 = 1;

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

    const IID_ID3D11TEXTURE2D: Guid = Guid {
        data1: 0x6f15_aaf2,
        data2: 0xd208,
        data3: 0x4e89,
        data4: [0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c],
    };

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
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
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiRational {
        numerator: u32,
        denominator: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiModeDesc {
        width: u32,
        height: u32,
        refresh_rate: DxgiRational,
        format: u32,
        scanline_ordering: u32,
        scaling: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiSampleDesc {
        count: u32,
        quality: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc,
        sample_desc: DxgiSampleDesc,
        buffer_usage: u32,
        buffer_count: u32,
        output_window: Hwnd,
        windowed: i32,
        swap_effect: u32,
        flags: u32,
    }

    #[repr(C)]
    struct D3D11BufferDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
        structure_byte_stride: u32,
    }

    #[repr(C)]
    struct D3D11Texture2DDesc {
        width: u32,
        height: u32,
        mip_levels: u32,
        array_size: u32,
        format: u32,
        sample_desc: DxgiSampleDesc,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3D11SubresourceData {
        p_sys_mem: *const c_void,
        sys_mem_pitch: u32,
        sys_mem_slice_pitch: u32,
    }

    #[repr(C)]
    struct D3D11MappedSubresource {
        p_data: *mut c_void,
        row_pitch: u32,
        depth_pitch: u32,
    }

    #[repr(C)]
    struct D3D11Viewport {
        top_left_x: f32,
        top_left_y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    }

    #[repr(C)]
    struct D3D11BufferUav {
        first_element: u32,
        num_elements: u32,
        flags: u32,
    }

    #[repr(C)]
    struct D3D11UavDesc {
        format: u32,
        view_dimension: u32,
        buffer: D3D11BufferUav,
    }

    #[repr(C)]
    struct D3D11RasterizerDesc {
        fill_mode: u32,
        cull_mode: u32,
        front_counter_clockwise: i32,
        depth_bias: i32,
        depth_bias_clamp: f32,
        slope_scaled_depth_bias: f32,
        depth_clip_enable: i32,
        scissor_enable: i32,
        multisample_enable: i32,
        antialiased_line_enable: i32,
    }

    const _: () = {
        assert!(size_of::<DxgiAdapterDesc1>() == 312);
        assert!(size_of::<DxgiSwapChainDesc>() == 72);
        assert!(size_of::<D3D11BufferDesc>() == 24);
        assert!(size_of::<D3D11Texture2DDesc>() == 44);
        assert!(size_of::<D3D11MappedSubresource>() == 16);
        assert!(size_of::<D3D11Viewport>() == 24);
        assert!(size_of::<D3D11UavDesc>() == 20);
        assert!(size_of::<D3D11RasterizerDesc>() == 40);
    };

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
        fn GetLastError() -> u32;
    }

    type FnCreateDxgiFactory1 =
        unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;

    type FnD3D11CreateDevice = unsafe extern "system" fn(
        p_adapter: *mut c_void,
        driver_type: u32,
        software: Hmodule,
        flags: u32,
        p_feature_levels: *const u32,
        feature_levels: u32,
        sdk_version: u32,
        pp_device: *mut *mut c_void,
        p_feature_level: *mut u32,
        pp_immediate_context: *mut *mut c_void,
    ) -> Hresult;

    type FnD3DCompile = unsafe extern "system" fn(
        p_src_data: *const c_void,
        src_data_size: usize,
        p_source_name: *const c_char,
        p_defines: *const c_void,
        p_include: *const c_void,
        p_entrypoint: *const c_char,
        p_target: *const c_char,
        flags1: u32,
        flags2: u32,
        pp_code: *mut *mut c_void,
        pp_error_msgs: *mut *mut c_void,
    ) -> Hresult;

    /// Minimal RAII COM pointer that calls `IUnknown::Release` (vtable slot 2) on drop.
    struct ComPtr {
        ptr: *mut c_void,
    }

    impl ComPtr {
        fn new(ptr: *mut c_void) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self { ptr })
            }
        }

        #[inline]
        fn as_ptr(&self) -> *mut c_void {
            self.ptr
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `self.ptr` is a valid non-null COM object; slot 2 is `IUnknown::Release`.
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    unsafe { vtbl_fn(self.ptr, 2) };
                // SAFETY: Calling `IUnknown::Release` once on owned COM pointer during Drop.
                unsafe {
                    release(self.ptr);
                }
            }
        }
    }

    /// Load a function pointer from a COM object's vtable at `slot`.
    ///
    /// # Safety
    /// `this` must be a valid non-null COM object pointer and `F` must match the exact
    /// `unsafe extern "system" fn` ABI signature at `slot`.
    #[inline]
    unsafe fn vtbl_fn<F: Copy>(this: *mut c_void, slot: usize) -> F {
        const {
            assert!(size_of::<F>() == size_of::<*const c_void>());
        }
        // SAFETY: First pointer-sized word of any COM object is its vtable pointer.
        let vtbl = unsafe { *(this as *const *const *const c_void) };
        // SAFETY: Caller guarantees `slot` is within the interface vtable bounds.
        let func_ptr = unsafe { *vtbl.add(slot) };
        // SAFETY: Caller guarantees `F` matches the exact function pointer type.
        unsafe { transmute_copy(&func_ptr) }
    }

    /// Load a DLL via `LoadLibraryA`. Note: we intentionally keep DLLs resident for the
    /// lifetime of the test process so DXVK / D3D11 internal threads never race `FreeLibrary`.
    fn load_dll(name_nul: &[u8]) -> Result<Hmodule, String> {
        let label = std::str::from_utf8(&name_nul[..name_nul.len().saturating_sub(1)])
            .unwrap_or("unknown.dll");
        // SAFETY: `name_nul` is a static NUL-terminated ASCII DLL name.
        let h = unsafe { LoadLibraryA(name_nul.as_ptr().cast()) };
        if h.is_null() {
            // SAFETY: `GetLastError` is always safe to call.
            let err = unsafe { GetLastError() };
            return Err(format!("LoadLibraryA({label}) failed (GetLastError={err})"));
        }
        Ok(h)
    }

    /// Resolve a symbol from a loaded DLL via `GetProcAddress`.
    ///
    /// # Safety
    /// `F` must match the exact `unsafe extern "system" fn` signature of `sym_nul`.
    unsafe fn load_proc<F: Copy>(hmod: Hmodule, sym_nul: &[u8]) -> Result<F, String> {
        const {
            assert!(size_of::<F>() == size_of::<*const c_void>());
        }
        let label = std::str::from_utf8(&sym_nul[..sym_nul.len().saturating_sub(1)])
            .unwrap_or("unknown");
        // SAFETY: `hmod` is a valid HMODULE and `sym_nul` is NUL-terminated ASCII.
        let p = unsafe { GetProcAddress(hmod, sym_nul.as_ptr().cast()) };
        if p.is_null() {
            // SAFETY: `GetLastError` is always safe to call.
            let err = unsafe { GetLastError() };
            return Err(format!(
                "GetProcAddress({label}) failed (GetLastError={err})"
            ));
        }
        // SAFETY: Caller guarantees `F` matches the exported symbol's signature.
        Ok(unsafe { transmute_copy(&p) })
    }

    fn fmt_hr(hr: Hresult) -> String {
        format!("0x{:08X}", hr as u32)
    }

    fn feature_level_name(fl: u32) -> &'static str {
        match fl {
            D3D_FEATURE_LEVEL_11_1 => "11_1",
            D3D_FEATURE_LEVEL_11_0 => "11_0",
            D3D_FEATURE_LEVEL_10_1 => "10_1",
            D3D_FEATURE_LEVEL_10_0 => "10_0",
            _ => "other",
        }
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    struct Dx11Libs {
        create_dxgi_factory1: FnCreateDxgiFactory1,
        d3d11_create_device: FnD3D11CreateDevice,
    }

    impl Dx11Libs {
        fn load() -> Result<Self, String> {
            let dxgi = load_dll(b"dxgi.dll\0")?;
            let d3d11 = load_dll(b"d3d11.dll\0")?;
            // SAFETY: Export signatures match MinGW `dxgi.h` and `d3d11.h`.
            let create_dxgi_factory1 = unsafe { load_proc(dxgi, b"CreateDXGIFactory1\0") }?;
            // SAFETY: Export signature matches MinGW `d3d11.h`.
            let d3d11_create_device = unsafe { load_proc(d3d11, b"D3D11CreateDevice\0") }?;
            Ok(Self {
                create_dxgi_factory1,
                d3d11_create_device,
            })
        }
    }

    fn load_d3dcompiler() -> Result<FnD3DCompile, String> {
        let h = load_dll(b"d3dcompiler_47.dll\0")?;
        // SAFETY: Export signature matches MinGW `d3dcompiler.h`.
        unsafe { load_proc(h, b"D3DCompile\0") }
    }

    struct AdapterInfo {
        adapter: ComPtr,
        name: String,
        vendor_id: u32,
        device_id: u32,
        vram_mb: f64,
        adapter_count: usize,
    }

    fn create_factory_and_adapter(libs: &Dx11Libs) -> Result<(ComPtr, AdapterInfo), String> {
        let mut factory_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid GUID and output pointer for `CreateDXGIFactory1`.
        let hr = unsafe { (libs.create_dxgi_factory1)(&IID_IDXGIFACTORY1, &mut factory_raw) };
        if hr < 0 {
            return Err(format!("CreateDXGIFactory1 failed: hr={}", fmt_hr(hr)));
        }
        let factory = ComPtr::new(factory_raw)
            .ok_or_else(|| "CreateDXGIFactory1 returned null factory".to_string())?;

        // IDXGIFactory1::EnumAdapters1 = slot 12
        // SAFETY: `factory` is an `IDXGIFactory1`.
        let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
            unsafe { vtbl_fn(factory.as_ptr(), 12) };

        let mut chosen: Option<AdapterInfo> = None;
        let mut fallback: Option<AdapterInfo> = None;
        let mut count = 0usize;

        for idx in 0..16u32 {
            let mut adapter_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid COM call on `IDXGIFactory1`.
            let hr = unsafe { enum_adapters1(factory.as_ptr(), idx, &mut adapter_raw) };
            if hr == DXGI_ERROR_NOT_FOUND {
                break;
            }
            if hr < 0 {
                return Err(format!("EnumAdapters1({idx}) failed: hr={}", fmt_hr(hr)));
            }
            let Some(adapter) = ComPtr::new(adapter_raw) else {
                break;
            };
            count += 1;

            // IDXGIAdapter1::GetDesc1 = slot 10
            // SAFETY: `adapter` is an `IDXGIAdapter1`.
            let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult =
                unsafe { vtbl_fn(adapter.as_ptr(), 10) };
            let mut desc = MaybeUninit::<DxgiAdapterDesc1>::zeroed();
            // SAFETY: Writing into `MaybeUninit<DxgiAdapterDesc1>`.
            let dhr = unsafe { get_desc1(adapter.as_ptr(), desc.as_mut_ptr()) };
            if dhr < 0 {
                continue;
            }
            // SAFETY: `GetDesc1` succeeded and initialized `desc`.
            let desc = unsafe { desc.assume_init() };
            let name = utf16_z_to_string(&desc.description);
            let vram_mb = (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0);
            let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;

            let info = AdapterInfo {
                adapter,
                name,
                vendor_id: desc.vendor_id,
                device_id: desc.device_id,
                vram_mb,
                adapter_count: 0,
            };

            if !is_sw && chosen.is_none() {
                chosen = Some(info);
            } else if fallback.is_none() {
                fallback = Some(info);
            }
        }

        let mut info = chosen
            .or(fallback)
            .ok_or_else(|| "EnumAdapters1 returned zero DXGI adapters".to_string())?;
        info.adapter_count = count;
        Ok((factory, info))
    }

    fn create_d3d11_device(
        libs: &Dx11Libs,
        adapter: Option<&ComPtr>,
    ) -> Result<(ComPtr, ComPtr, u32), String> {
        let levels_11_1 = [
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];
        let levels_11_0 = [
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        ];

        let (adapter_ptr, driver_type) = match adapter {
            Some(a) => (a.as_ptr(), D3D_DRIVER_TYPE_UNKNOWN),
            None => (ptr::null_mut(), D3D_DRIVER_TYPE_HARDWARE),
        };

        let mut last_hr = S_OK;
        for levels in [&levels_11_1[..], &levels_11_0[..]] {
            let mut dev_raw: *mut c_void = ptr::null_mut();
            let mut ctx_raw: *mut c_void = ptr::null_mut();
            let mut fl: u32 = 0;
            // SAFETY: All pointers and slice lengths are valid for `D3D11CreateDevice`.
            let hr = unsafe {
                (libs.d3d11_create_device)(
                    adapter_ptr,
                    driver_type,
                    ptr::null_mut(),
                    0,
                    levels.as_ptr(),
                    levels.len() as u32,
                    D3D11_SDK_VERSION,
                    &mut dev_raw,
                    &mut fl,
                    &mut ctx_raw,
                )
            };
            if hr >= 0 {
                let dev = ComPtr::new(dev_raw)
                    .ok_or_else(|| "D3D11CreateDevice returned null device".to_string())?;
                let ctx = ComPtr::new(ctx_raw)
                    .ok_or_else(|| "D3D11CreateDevice returned null context".to_string())?;
                return Ok((dev, ctx, fl));
            }
            last_hr = hr;
        }

        Err(format!("D3D11CreateDevice failed: hr={}", fmt_hr(last_hr)))
    }

    fn blob_bytes(blob: &ComPtr) -> &[u8] {
        // ID3D10Blob::GetBufferPointer = slot 3, GetBufferSize = slot 4
        // SAFETY: `blob` is a valid `ID3DBlob`.
        let get_ptr: unsafe extern "system" fn(*mut c_void) -> *const c_void =
            unsafe { vtbl_fn(blob.as_ptr(), 3) };
        // SAFETY: `blob` is a valid `ID3DBlob`.
        let get_size: unsafe extern "system" fn(*mut c_void) -> usize =
            unsafe { vtbl_fn(blob.as_ptr(), 4) };
        // SAFETY: Calling `ID3DBlob` methods on valid owned COM pointer.
        let p = unsafe { get_ptr(blob.as_ptr()) };
        // SAFETY: Calling `ID3DBlob` methods on valid owned COM pointer.
        let sz = unsafe { get_size(blob.as_ptr()) };
        if p.is_null() || sz == 0 {
            &[]
        } else {
            // SAFETY: Blob buffer is valid for `sz` bytes while `blob` is alive.
            unsafe { std::slice::from_raw_parts(p.cast::<u8>(), sz) }
        }
    }

    fn compile_hlsl(
        d3d_compile: FnD3DCompile,
        source: &str,
        entry_nul: &[u8],
        target_nul: &[u8],
    ) -> Result<ComPtr, String> {
        let mut code_raw: *mut c_void = ptr::null_mut();
        let mut err_raw: *mut c_void = ptr::null_mut();
        // SAFETY: `source` slice and NUL-terminated ASCII entry/target names are valid.
        let hr = unsafe {
            d3d_compile(
                source.as_ptr().cast(),
                source.len(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                entry_nul.as_ptr().cast(),
                target_nul.as_ptr().cast(),
                0,
                0,
                &mut code_raw,
                &mut err_raw,
            )
        };
        let err_blob = ComPtr::new(err_raw);
        if hr < 0 {
            let msg = err_blob
                .as_ref()
                .map(|b| String::from_utf8_lossy(blob_bytes(b)).trim().to_string())
                .unwrap_or_default();
            return Err(format!(
                "D3DCompile failed: hr={} {}",
                fmt_hr(hr),
                msg
            ));
        }
        ComPtr::new(code_raw).ok_or_else(|| "D3DCompile returned null bytecode blob".to_string())
    }

    // ---- ID3D11Device thin safe wrappers ----

    fn d3d11_create_buffer(
        dev: &ComPtr,
        desc: &D3D11BufferDesc,
        init: Option<&D3D11SubresourceData>,
    ) -> Result<ComPtr, String> {
        // ID3D11Device::CreateBuffer = slot 3
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11BufferDesc,
            *const D3D11SubresourceData,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 3) };
        let mut out: *mut c_void = ptr::null_mut();
        let init_ptr = init.map_or(ptr::null(), |d| d as *const D3D11SubresourceData);
        // SAFETY: Valid COM call on `ID3D11Device`.
        let hr = unsafe { f(dev.as_ptr(), desc, init_ptr, &mut out) };
        if hr < 0 {
            return Err(format!("CreateBuffer failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateBuffer returned null".to_string())
    }

    fn d3d11_create_texture2d(
        dev: &ComPtr,
        desc: &D3D11Texture2DDesc,
    ) -> Result<ComPtr, String> {
        // ID3D11Device::CreateTexture2D = slot 5
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11Texture2DDesc,
            *const D3D11SubresourceData,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 5) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call on `ID3D11Device`.
        let hr = unsafe { f(dev.as_ptr(), desc, ptr::null(), &mut out) };
        if hr < 0 {
            return Err(format!("CreateTexture2D failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateTexture2D returned null".to_string())
    }

    fn d3d11_create_uav(
        dev: &ComPtr,
        resource: &ComPtr,
        desc: &D3D11UavDesc,
    ) -> Result<ComPtr, String> {
        // ID3D11Device::CreateUnorderedAccessView = slot 8
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const D3D11UavDesc,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 8) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call on `ID3D11Device`.
        let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), desc, &mut out) };
        if hr < 0 {
            return Err(format!(
                "CreateUnorderedAccessView failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out).ok_or_else(|| "CreateUnorderedAccessView returned null".to_string())
    }

    fn d3d11_create_rtv(dev: &ComPtr, resource: &ComPtr) -> Result<ComPtr, String> {
        // ID3D11Device::CreateRenderTargetView = slot 9
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 9) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call on `ID3D11Device` with null RTV desc (default view).
        let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), ptr::null(), &mut out) };
        if hr < 0 {
            return Err(format!("CreateRenderTargetView failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateRenderTargetView returned null".to_string())
    }

    fn d3d11_create_vs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
        // ID3D11Device::CreateVertexShader = slot 12
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 12) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid bytecode slice and COM call on `ID3D11Device`.
        let hr = unsafe {
            f(
                dev.as_ptr(),
                bytecode.as_ptr().cast(),
                bytecode.len(),
                ptr::null_mut(),
                &mut out,
            )
        };
        if hr < 0 {
            return Err(format!("CreateVertexShader failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateVertexShader returned null".to_string())
    }

    fn d3d11_create_ps(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
        // ID3D11Device::CreatePixelShader = slot 15
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 15) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid bytecode slice and COM call on `ID3D11Device`.
        let hr = unsafe {
            f(
                dev.as_ptr(),
                bytecode.as_ptr().cast(),
                bytecode.len(),
                ptr::null_mut(),
                &mut out,
            )
        };
        if hr < 0 {
            return Err(format!("CreatePixelShader failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreatePixelShader returned null".to_string())
    }

    fn d3d11_create_cs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
        // ID3D11Device::CreateComputeShader = slot 18
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut c_void,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 18) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid bytecode slice and COM call on `ID3D11Device`.
        let hr = unsafe {
            f(
                dev.as_ptr(),
                bytecode.as_ptr().cast(),
                bytecode.len(),
                ptr::null_mut(),
                &mut out,
            )
        };
        if hr < 0 {
            return Err(format!("CreateComputeShader failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateComputeShader returned null".to_string())
    }

    fn d3d11_create_rasterizer_cull_none(dev: &ComPtr) -> Result<ComPtr, String> {
        // ID3D11Device::CreateRasterizerState = slot 22
        // SAFETY: `dev` is an `ID3D11Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D11RasterizerDesc,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 22) };
        let desc = D3D11RasterizerDesc {
            fill_mode: D3D11_FILL_SOLID,
            cull_mode: D3D11_CULL_NONE,
            front_counter_clockwise: 0,
            depth_bias: 0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
            depth_clip_enable: 1,
            scissor_enable: 0,
            multisample_enable: 0,
            antialiased_line_enable: 0,
        };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call on `ID3D11Device`.
        let hr = unsafe { f(dev.as_ptr(), &desc, &mut out) };
        if hr < 0 {
            return Err(format!("CreateRasterizerState failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "CreateRasterizerState returned null".to_string())
    }

    // ---- ID3D11DeviceContext thin safe wrappers ----

    fn ctx_vs_set_cb(ctx: &ComPtr, buf: &ComPtr) {
        // slot 7: VSSetConstantBuffers
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
            unsafe { vtbl_fn(ctx.as_ptr(), 7) };
        let arr = [buf.as_ptr()];
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), 0, 1, arr.as_ptr()) };
    }

    fn ctx_ps_set_shader(ctx: &ComPtr, ps: &ComPtr) {
        // slot 9: PSSetShader
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 9) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), ps.as_ptr(), ptr::null(), 0) };
    }

    fn ctx_vs_set_shader(ctx: &ComPtr, vs: &ComPtr) {
        // slot 11: VSSetShader
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 11) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), vs.as_ptr(), ptr::null(), 0) };
    }

    fn ctx_draw(ctx: &ComPtr, vertex_count: u32, start_vertex: u32) {
        // slot 13: Draw
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 13) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), vertex_count, start_vertex) };
    }

    fn ctx_map(
        ctx: &ComPtr,
        res: &ComPtr,
        subresource: u32,
        map_type: u32,
    ) -> Result<D3D11MappedSubresource, String> {
        // slot 14: Map
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            u32,
            u32,
            *mut D3D11MappedSubresource,
        ) -> Hresult = unsafe { vtbl_fn(ctx.as_ptr(), 14) };
        let mut mapped = D3D11MappedSubresource {
            p_data: ptr::null_mut(),
            row_pitch: 0,
            depth_pitch: 0,
        };
        // SAFETY: Valid COM call on `ID3D11DeviceContext`.
        let hr = unsafe { f(ctx.as_ptr(), res.as_ptr(), subresource, map_type, 0, &mut mapped) };
        if hr < 0 {
            return Err(format!("ID3D11DeviceContext::Map failed: hr={}", fmt_hr(hr)));
        }
        if mapped.p_data.is_null() {
            return Err("ID3D11DeviceContext::Map returned null pData".to_string());
        }
        Ok(mapped)
    }

    fn ctx_unmap(ctx: &ComPtr, res: &ComPtr, subresource: u32) {
        // slot 15: Unmap
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 15) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), res.as_ptr(), subresource) };
    }

    fn ctx_ps_set_cb(ctx: &ComPtr, buf: &ComPtr) {
        // slot 16: PSSetConstantBuffers
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
            unsafe { vtbl_fn(ctx.as_ptr(), 16) };
        let arr = [buf.as_ptr()];
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), 0, 1, arr.as_ptr()) };
    }

    fn ctx_ia_set_vb(ctx: &ComPtr, vb: &ComPtr, stride: u32, offset: u32) {
        // slot 18: IASetVertexBuffers
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *const *mut c_void,
            *const u32,
            *const u32,
        ) = unsafe { vtbl_fn(ctx.as_ptr(), 18) };
        let arr = [vb.as_ptr()];
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), 0, 1, arr.as_ptr(), &stride, &offset) };
    }

    fn ctx_ia_set_topology(ctx: &ComPtr, topology: u32) {
        // slot 24: IASetPrimitiveTopology
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32) = unsafe { vtbl_fn(ctx.as_ptr(), 24) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), topology) };
    }

    fn ctx_om_set_rtv(ctx: &ComPtr, rtv: Option<&ComPtr>) {
        // slot 33: OMSetRenderTargets
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
            unsafe { vtbl_fn(ctx.as_ptr(), 33) };
        match rtv {
            Some(v) => {
                let arr = [v.as_ptr()];
                // SAFETY: Valid COM call.
                unsafe { f(ctx.as_ptr(), 1, arr.as_ptr(), ptr::null_mut()) };
            }
            None => {
                // SAFETY: Unbinding all RTVs by passing 0 and null.
                unsafe { f(ctx.as_ptr(), 0, ptr::null(), ptr::null_mut()) };
            }
        }
    }

    fn ctx_dispatch(ctx: &ComPtr, gx: u32, gy: u32, gz: u32) {
        // slot 41: Dispatch
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 41) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), gx, gy, gz) };
    }

    fn ctx_rs_set_state(ctx: &ComPtr, state: &ComPtr) {
        // slot 43: RSSetState
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            unsafe { vtbl_fn(ctx.as_ptr(), 43) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), state.as_ptr()) };
    }

    fn ctx_rs_set_viewport(ctx: &ComPtr, vp: &D3D11Viewport) {
        // slot 44: RSSetViewports
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D11Viewport) =
            unsafe { vtbl_fn(ctx.as_ptr(), 44) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), 1, vp) };
    }

    fn ctx_copy_resource(ctx: &ComPtr, dst: &ComPtr, src: &ComPtr) {
        // slot 47: CopyResource
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
            unsafe { vtbl_fn(ctx.as_ptr(), 47) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), dst.as_ptr(), src.as_ptr()) };
    }

    fn ctx_clear_rtv(ctx: &ComPtr, rtv: &ComPtr, color: &[f32; 4]) {
        // slot 50: ClearRenderTargetView
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 50) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), rtv.as_ptr(), color.as_ptr()) };
    }

    fn ctx_cs_set_uav(ctx: &ComPtr, uav: Option<&ComPtr>) {
        // slot 68: CSSetUnorderedAccessViews
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 68) };
        let ptr_val = uav.map_or(ptr::null_mut(), ComPtr::as_ptr);
        // SAFETY: Valid COM call; `pUAVInitialCounts` is null for non-counter structured UAVs.
        unsafe { f(ctx.as_ptr(), 0, 1, &ptr_val, ptr::null()) };
    }

    fn ctx_cs_set_shader(ctx: &ComPtr, cs: Option<&ComPtr>) {
        // slot 69: CSSetShader
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32) =
            unsafe { vtbl_fn(ctx.as_ptr(), 69) };
        let ptr_val = cs.map_or(ptr::null_mut(), ComPtr::as_ptr);
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr(), ptr_val, ptr::null(), 0) };
    }

    fn ctx_flush(ctx: &ComPtr) {
        // slot 111: Flush
        // SAFETY: `ctx` is an `ID3D11DeviceContext`.
        let f: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(ctx.as_ptr(), 111) };
        // SAFETY: Valid COM call.
        unsafe { f(ctx.as_ptr()) };
    }

    // ---- Shared HLSL sources ----

    const HLSL_TRIANGLE_SM5: &str = r#"
cbuffer FrameCB : register(b0) {
    float4 u_params;
};

struct VSOut {
    float4 pos : SV_Position;
    float3 col : COLOR0;
};

VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float p = u_params.x;
    float shift = u_params.z;
    if (vid == 0) {
        o.pos = float4(-0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(1.0, p, 0.25);
    } else if (vid == 1) {
        o.pos = float4(shift * 0.5, 0.85, 0.0, 1.0);
        o.col = float3(0.25, 1.0, p);
    } else {
        o.pos = float4(0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(p, 0.25, 1.0);
    }
    return o;
}

float4 PSMain(VSOut inp) : SV_Target {
    float g = frac((inp.pos.x + inp.pos.y) * 0.005 + u_params.w);
    return float4(saturate(inp.col * 0.8 + g * 0.2), 1.0);
}
"#;

    const HLSL_COMPUTE_SM5: &str = r#"
RWStructuredBuffer<uint> OutBuf : register(u0);

[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    OutBuf[i] = i * 7u + 13u;
}
"#;

    fn update_frame_cb(ctx: &ComPtr, cb: &ComPtr, params: [f32; 4]) -> Result<(), String> {
        let mapped = ctx_map(ctx, cb, 0, D3D11_MAP_WRITE_DISCARD)?;
        // SAFETY: Constant buffer is 16 bytes (`[f32; 4]`) and mapped for write.
        unsafe {
            ptr::copy_nonoverlapping(
                params.as_ptr().cast::<u8>(),
                mapped.p_data.cast::<u8>(),
                size_of::<[f32; 4]>(),
            );
        }
        ctx_unmap(ctx, cb, 0);
        Ok(())
    }

    // =========================================================================
    // Test 1: dx11_device_and_adapter
    // =========================================================================
    pub fn test_device_and_adapter(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx11Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };

        wd.beat("create_dxgi_factory1_and_enum", 0);
        let (_factory, info) = match create_factory_and_adapter(&libs) {
            Ok(pair) => pair,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        wd.beat("d3d11_create_device", 0);
        let (_dev, _ctx, fl) = match create_d3d11_device(&libs, Some(&info.adapter)) {
            Ok(t) => t,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics {
                        vram_mb: Some(info.vram_mb),
                        notes: info.name,
                        ..Default::default()
                    },
                };
            }
        };

        wd.beat("done", 1);
        CaseOutcome::Pass(TestMetrics {
            vram_mb: Some(info.vram_mb),
            notes: format!(
                "{} (0x{:04X}:0x{:04X}, {:.0} MiB, FL {}, adapters={})",
                info.name,
                info.vendor_id,
                info.device_id,
                info.vram_mb,
                feature_level_name(fl),
                info.adapter_count
            ),
            ..Default::default()
        })
    }

    // =========================================================================
    // Test 2: dx11_shaders_and_rtt
    // =========================================================================
    pub fn test_shaders_and_rtt(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx11Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };
        let d3d_compile = match load_d3dcompiler() {
            Ok(f) => f,
            Err(e) => return CaseOutcome::Skip(e),
        };

        let run = || -> Result<TestMetrics, String> {
            wd.beat("create_device", 0);
            let (_factory, info) = create_factory_and_adapter(&libs)?;
            let (dev, ctx, fl) = create_d3d11_device(&libs, Some(&info.adapter))?;

            wd.beat("compile_vs_ps_sm5", 0);
            let vs_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM5, b"VSMain\0", b"vs_5_0\0")?;
            let ps_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM5, b"PSMain\0", b"ps_5_0\0")?;
            let vs = d3d11_create_vs(&dev, blob_bytes(&vs_blob))?;
            let ps = d3d11_create_ps(&dev, blob_bytes(&ps_blob))?;
            let rs = d3d11_create_rasterizer_cull_none(&dev)?;

            wd.beat("create_rtt_and_staging", 0);
            let w = 512u32;
            let h = 512u32;
            let rtt_desc = D3D11Texture2DDesc {
                width: w,
                height: h,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let staging_desc = D3D11Texture2DDesc {
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                ..rtt_desc
            };
            let rtt = d3d11_create_texture2d(&dev, &rtt_desc)?;
            let rtv = d3d11_create_rtv(&dev, &rtt)?;
            let staging = d3d11_create_texture2d(&dev, &staging_desc)?;

            let cb_desc = D3D11BufferDesc {
                byte_width: 16,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let cb = d3d11_create_buffer(&dev, &cb_desc, None)?;

            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };

            let mut checks = Vec::with_capacity(2);
            let frame_params: [([f32; 4], [f32; 4]); 2] = [
                ([0.08, 0.14, 0.28, 1.0], [0.15, 0.85, -0.10, 0.12]),
                ([0.28, 0.10, 0.18, 1.0], [0.80, 0.20, 0.12, 0.67]),
            ];

            for (idx, (clear_col, params)) in frame_params.iter().enumerate() {
                let fnum = (idx + 1) as u64;
                wd.beat("rtt_draw", fnum);
                update_frame_cb(&ctx, &cb, *params)?;

                ctx_om_set_rtv(&ctx, Some(&rtv));
                ctx_rs_set_viewport(&ctx, &vp);
                ctx_rs_set_state(&ctx, &rs);
                ctx_clear_rtv(&ctx, &rtv, clear_col);
                ctx_ia_set_topology(&ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                ctx_vs_set_shader(&ctx, &vs);
                ctx_ps_set_shader(&ctx, &ps);
                ctx_vs_set_cb(&ctx, &cb);
                ctx_ps_set_cb(&ctx, &cb);
                ctx_draw(&ctx, 3, 0);

                wd.beat("rtt_copy_and_map", fnum);
                ctx_copy_resource(&ctx, &staging, &rtt);
                let mapped = ctx_map(&ctx, &staging, 0, D3D11_MAP_READ)?;
                let pitch = mapped.row_pitch as usize;
                let total_bytes = pitch.saturating_mul(h as usize);
                // SAFETY: Staging texture `h` rows of `row_pitch` bytes are readable while mapped.
                let pixels = unsafe { std::slice::from_raw_parts(mapped.p_data.cast::<u8>(), total_bytes) };
                let check = inspect_rgba_frame(pixels, w, h, pitch);
                ctx_unmap(&ctx, &staging, 0);
                checks.push(check);
            }

            wd.beat("verify_crc", 2);
            verify_frame_change(&checks[0], &checks[1], true)?;

            Ok(TestMetrics {
                frames: 2,
                crc32: Some(checks[1].crc32),
                unique_frames: 2,
                vram_mb: Some(info.vram_mb),
                notes: format!(
                    "RTT {w}x{h} BGRA8 FL {} crc1=0x{:08X} crc2=0x{:08X}",
                    feature_level_name(fl),
                    checks[0].crc32,
                    checks[1].crc32
                ),
                ..Default::default()
            })
        };

        match run() {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }
    }

    // =========================================================================
    // Test 3: dx11_dynamic_buffers_and_compute
    // =========================================================================
    pub fn test_dynamic_buffers_and_compute(
        _cfg: &SuiteConfig,
        wd: &WatchdogHandle,
    ) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx11Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };
        let d3d_compile = match load_d3dcompiler() {
            Ok(f) => f,
            Err(e) => return CaseOutcome::Skip(e),
        };

        let run = || -> Result<TestMetrics, String> {
            wd.beat("create_device", 0);
            let (_factory, info) = create_factory_and_adapter(&libs)?;
            let (dev, ctx, _fl) = create_d3d11_device(&libs, Some(&info.adapter))?;

            // Part A: Dynamic VB (32 KiB) + CB (4 KiB) x 200 iterations = 7.37 MiB (>4 MiB)
            const DYN_ITERS: u32 = 200;
            const VB_BYTES: usize = 32 * 1024;
            const CB_BYTES: usize = 4 * 1024;

            wd.beat("create_dynamic_buffers", 0);
            let vb_desc = D3D11BufferDesc {
                byte_width: VB_BYTES as u32,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_VERTEX_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let cb_desc = D3D11BufferDesc {
                byte_width: CB_BYTES as u32,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let vb_staging_desc = D3D11BufferDesc {
                byte_width: VB_BYTES as u32,
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let dyn_vb = d3d11_create_buffer(&dev, &vb_desc, None)?;
            let dyn_cb = d3d11_create_buffer(&dev, &cb_desc, None)?;
            let vb_staging = d3d11_create_buffer(&dev, &vb_staging_desc, None)?;

            let mut expected_last_vb = vec![0u8; VB_BYTES];
            let mut total_uploaded_bytes: usize = 0;

            for iter in 0..DYN_ITERS {
                wd.beat("dynamic_map_write_discard", iter as u64);

                let m_vb = ctx_map(&ctx, &dyn_vb, 0, D3D11_MAP_WRITE_DISCARD)?;
                // SAFETY: `dyn_vb` has `VB_BYTES` capacity and is mapped for write.
                let dst_vb =
                    unsafe { std::slice::from_raw_parts_mut(m_vb.p_data.cast::<u8>(), VB_BYTES) };
                let seed = iter.wrapping_mul(37).wrapping_add(11);
                for (i, chunk) in dst_vb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = seed.wrapping_add((i as u32).wrapping_mul(0x9E37_79B9));
                    *chunk = v.to_le_bytes();
                }
                if iter + 1 == DYN_ITERS {
                    expected_last_vb.copy_from_slice(dst_vb);
                }
                ctx_unmap(&ctx, &dyn_vb, 0);
                total_uploaded_bytes += VB_BYTES;

                let m_cb = ctx_map(&ctx, &dyn_cb, 0, D3D11_MAP_WRITE_DISCARD)?;
                // SAFETY: `dyn_cb` has `CB_BYTES` capacity and is mapped for write.
                let dst_cb =
                    unsafe { std::slice::from_raw_parts_mut(m_cb.p_data.cast::<u8>(), CB_BYTES) };
                for (i, chunk) in dst_cb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = iter.wrapping_mul(17).wrapping_add(i as u32);
                    *chunk = v.to_le_bytes();
                }
                ctx_unmap(&ctx, &dyn_cb, 0);
                total_uploaded_bytes += CB_BYTES;

                ctx_ia_set_vb(&ctx, &dyn_vb, 16, 0);
                ctx_vs_set_cb(&ctx, &dyn_cb);
                if iter % 25 == 24 {
                    ctx_flush(&ctx);
                }
            }

            wd.beat("verify_dynamic_vb_readback", DYN_ITERS as u64);
            ctx_copy_resource(&ctx, &vb_staging, &dyn_vb);
            let m_read = ctx_map(&ctx, &vb_staging, 0, D3D11_MAP_READ)?;
            // SAFETY: `vb_staging` has `VB_BYTES` capacity and is mapped for read.
            let got_vb =
                unsafe { std::slice::from_raw_parts(m_read.p_data.cast::<u8>(), VB_BYTES) };
            let expected_vb_crc = crc32(&expected_last_vb);
            let actual_vb_crc = crc32(got_vb);
            ctx_unmap(&ctx, &vb_staging, 0);
            if actual_vb_crc != expected_vb_crc {
                return Err(format!(
                    "dynamic VB readback mismatch: expected crc=0x{expected_vb_crc:08X} got=0x{actual_vb_crc:08X}"
                ));
            }

            // Part B: HLSL SM 5.0 Compute Shader `out[i] = i * 7 + 13`
            const NUM_ELEMS: u32 = 65_536;
            const CS_BYTES: u32 = NUM_ELEMS * 4;

            wd.beat("compile_compute_sm5", DYN_ITERS as u64);
            let cs_blob = compile_hlsl(d3d_compile, HLSL_COMPUTE_SM5, b"CSMain\0", b"cs_5_0\0")?;
            let cs = d3d11_create_cs(&dev, blob_bytes(&cs_blob))?;

            wd.beat("create_compute_buffers", DYN_ITERS as u64);
            let uav_buf_desc = D3D11BufferDesc {
                byte_width: CS_BYTES,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                structure_byte_stride: 4,
            };
            let cs_staging_desc = D3D11BufferDesc {
                byte_width: CS_BYTES,
                usage: D3D11_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D11_CPU_ACCESS_READ,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let uav_buf = d3d11_create_buffer(&dev, &uav_buf_desc, None)?;
            let cs_staging = d3d11_create_buffer(&dev, &cs_staging_desc, None)?;

            let uav_desc = D3D11UavDesc {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                buffer: D3D11BufferUav {
                    first_element: 0,
                    num_elements: NUM_ELEMS,
                    flags: 0,
                },
            };
            let uav = d3d11_create_uav(&dev, &uav_buf, &uav_desc)?;

            wd.beat("dispatch_compute", DYN_ITERS as u64);
            ctx_cs_set_shader(&ctx, Some(&cs));
            ctx_cs_set_uav(&ctx, Some(&uav));
            ctx_dispatch(&ctx, NUM_ELEMS / 64, 1, 1);
            ctx_cs_set_uav(&ctx, None);
            ctx_cs_set_shader(&ctx, None);

            wd.beat("compute_copy_and_verify", DYN_ITERS as u64);
            ctx_copy_resource(&ctx, &cs_staging, &uav_buf);
            let m_cs = ctx_map(&ctx, &cs_staging, 0, D3D11_MAP_READ)?;
            // SAFETY: `cs_staging` is `NUM_ELEMS * 4` bytes, 4-byte aligned, mapped for read.
            let out_bytes = unsafe {
                std::slice::from_raw_parts(m_cs.p_data.cast::<u8>(), CS_BYTES as usize)
            };
            let mut out_u32 = Vec::with_capacity(NUM_ELEMS as usize);
            for (idx, chunk) in out_bytes.as_chunks::<4>().0.iter().enumerate() {
                let val = u32::from_le_bytes(*chunk);
                let expected = (idx as u32).wrapping_mul(7).wrapping_add(13);
                if val != expected {
                    ctx_unmap(&ctx, &cs_staging, 0);
                    return Err(format!(
                        "CSMain mismatch at index {idx}: expected {expected}, got {val}"
                    ));
                }
                out_u32.push(val);
            }
            ctx_unmap(&ctx, &cs_staging, 0);

            let cs_crc = crc32_u32(&out_u32);
            let uploaded_mib = (total_uploaded_bytes as f64) / (1024.0 * 1024.0);
            Ok(TestMetrics {
                frames: DYN_ITERS as u64,
                crc32: Some(cs_crc),
                vram_mb: Some(info.vram_mb),
                notes: format!(
                    "MAP_WRITE_DISCARD {DYN_ITERS}x ({uploaded_mib:.2} MiB, VB crc=0x{actual_vb_crc:08X}) + CS5 {NUM_ELEMS} u32 OK"
                ),
                ..Default::default()
            })
        };

        match run() {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }
    }

    // =========================================================================
    // Test 4: dx11_swapchain_present_stress
    // =========================================================================
    pub fn test_swapchain_present_stress(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx11Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };
        let d3d_compile = match load_d3dcompiler() {
            Ok(f) => f,
            Err(e) => return CaseOutcome::Skip(e),
        };

        let run = || -> Result<TestMetrics, String> {
            wd.beat("create_window", 0);
            let mut win = TestWindow::new(
                "Helios GPU Suite - DX11 SwapChain",
                cfg.width,
                cfg.height,
                cfg.fullscreen,
            )?;
            let orig_w = win.width();
            let orig_h = win.height();

            wd.beat("create_device", 0);
            let (factory, info) = create_factory_and_adapter(&libs)?;
            let (dev, ctx, _fl) = create_d3d11_device(&libs, Some(&info.adapter))?;

            // Disable Alt+Enter auto-mode-switch so DXGI does not interfere with window size.
            // IDXGIFactory1::MakeWindowAssociation = slot 8
            // SAFETY: `factory` is an `IDXGIFactory1`.
            let make_assoc: unsafe extern "system" fn(*mut c_void, Hwnd, u32) -> Hresult =
                unsafe { vtbl_fn(factory.as_ptr(), 8) };
            // SAFETY: Valid COM call on `IDXGIFactory1`.
            let _ = unsafe { make_assoc(factory.as_ptr(), win.hwnd(), DXGI_MWA_NO_ALT_ENTER) };

            wd.beat("create_swapchain", 0);
            // IDXGIFactory1::CreateSwapChain = slot 10
            // SAFETY: `factory` is an `IDXGIFactory1`.
            let create_sc: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *mut DxgiSwapChainDesc,
                *mut *mut c_void,
            ) -> Hresult = unsafe { vtbl_fn(factory.as_ptr(), 10) };

            let make_sc_desc = |swap_effect: u32| DxgiSwapChainDesc {
                buffer_desc: DxgiModeDesc {
                    width: orig_w,
                    height: orig_h,
                    refresh_rate: DxgiRational {
                        numerator: 60,
                        denominator: 1,
                    },
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    scanline_ordering: 0,
                    scaling: 0,
                },
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                buffer_count: 3,
                output_window: win.hwnd(),
                windowed: 1,
                swap_effect,
                flags: 0,
            };

            let mut sc_raw: *mut c_void = ptr::null_mut();
            let mut used_effect = "FLIP_DISCARD";
            let mut desc_flip = make_sc_desc(DXGI_SWAP_EFFECT_FLIP_DISCARD);
            // SAFETY: Valid COM call on `IDXGIFactory1::CreateSwapChain`.
            let hr_flip = unsafe {
                create_sc(
                    factory.as_ptr(),
                    dev.as_ptr(),
                    &mut desc_flip,
                    &mut sc_raw,
                )
            };
            if hr_flip < 0 {
                used_effect = "DISCARD";
                let mut desc_disc = make_sc_desc(DXGI_SWAP_EFFECT_DISCARD);
                // SAFETY: Valid fallback call with `DXGI_SWAP_EFFECT_DISCARD`.
                let hr_disc = unsafe {
                    create_sc(
                        factory.as_ptr(),
                        dev.as_ptr(),
                        &mut desc_disc,
                        &mut sc_raw,
                    )
                };
                if hr_disc < 0 {
                    return Err(format!(
                        "CreateSwapChain failed (FLIP_DISCARD={}, DISCARD={})",
                        fmt_hr(hr_flip),
                        fmt_hr(hr_disc)
                    ));
                }
            }
            let swapchain = ComPtr::new(sc_raw)
                .ok_or_else(|| "CreateSwapChain returned null swapchain".to_string())?;

            // IDXGISwapChain::Present = slot 8, GetBuffer = slot 9, ResizeBuffers = slot 13
            // SAFETY: `swapchain` is an `IDXGISwapChain`.
            let sc_present: unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult =
                unsafe { vtbl_fn(swapchain.as_ptr(), 8) };
            // SAFETY: `swapchain` is an `IDXGISwapChain`.
            let sc_get_buffer: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = unsafe { vtbl_fn(swapchain.as_ptr(), 9) };
            // SAFETY: `swapchain` is an `IDXGISwapChain`.
            let sc_resize_buffers: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                u32,
                u32,
                u32,
            ) -> Hresult = unsafe { vtbl_fn(swapchain.as_ptr(), 13) };

            let acquire_rtv = |sc: &ComPtr, dev: &ComPtr| -> Result<ComPtr, String> {
                let mut bb_raw: *mut c_void = ptr::null_mut();
                // SAFETY: Valid COM call on `IDXGISwapChain::GetBuffer`.
                let hr = unsafe { sc_get_buffer(sc.as_ptr(), 0, &IID_ID3D11TEXTURE2D, &mut bb_raw) };
                if hr < 0 {
                    return Err(format!("IDXGISwapChain::GetBuffer failed: hr={}", fmt_hr(hr)));
                }
                let bb = ComPtr::new(bb_raw)
                    .ok_or_else(|| "GetBuffer returned null backbuffer".to_string())?;
                d3d11_create_rtv(dev, &bb)
            };

            wd.beat("compile_pipeline", 0);
            let vs_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM5, b"VSMain\0", b"vs_5_0\0")?;
            let ps_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM5, b"PSMain\0", b"ps_5_0\0")?;
            let vs = d3d11_create_vs(&dev, blob_bytes(&vs_blob))?;
            let ps = d3d11_create_ps(&dev, blob_bytes(&ps_blob))?;
            let rs = d3d11_create_rasterizer_cull_none(&dev)?;
            let cb_desc = D3D11BufferDesc {
                byte_width: 16,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let cb = d3d11_create_buffer(&dev, &cb_desc, None)?;

            let mut rtv = Some(acquire_rtv(&swapchain, &dev)?);
            let mut cur_w = orig_w;
            let mut cur_h = orig_h;

            let total_frames = cfg.effective_frames(1000);
            let resize_down_frame = if cfg.stream_stress && total_frames >= 30 {
                Some(total_frames / 3)
            } else {
                None
            };
            let resize_up_frame = if cfg.stream_stress && total_frames >= 30 {
                Some((total_frames * 2) / 3)
            } else {
                None
            };
            let mut resizes_done = 0u32;

            let (mid_w, mid_h) = if orig_w == 1280 && orig_h == 720 {
                (1920u32, 1080u32)
            } else {
                (1280u32, 720u32)
            };

            let mut frame_times_ms = Vec::with_capacity(total_frames as usize);

            for f in 0..total_frames {
                if wd.is_hung() {
                    break;
                }

                // Mid-run ResizeBuffers in `--stream-stress` mode: orig -> mid -> orig
                let target_resize = if resize_down_frame == Some(f) {
                    Some(("resize_buffers_mid", mid_w, mid_h))
                } else if resize_up_frame == Some(f) {
                    Some(("resize_buffers_restore", orig_w, orig_h))
                } else {
                    None
                };

                if let Some((stage, rw, rh)) = target_resize {
                    wd.beat(stage, f as u64);
                    ctx_om_set_rtv(&ctx, None);
                    drop(rtv.take());
                    ctx_flush(&ctx);
                    win.resize(rw, rh)?;
                    // SAFETY: All backbuffer references were released before `ResizeBuffers`.
                    let hr = unsafe {
                        sc_resize_buffers(
                            swapchain.as_ptr(),
                            3,
                            rw,
                            rh,
                            DXGI_FORMAT_B8G8R8A8_UNORM,
                            0,
                        )
                    };
                    if hr < 0 {
                        return Err(format!(
                            "{stage} failed at frame {f} ({rw}x{rh}): hr={}",
                            fmt_hr(hr)
                        ));
                    }
                    rtv = Some(acquire_rtv(&swapchain, &dev)?);
                    cur_w = rw;
                    cur_h = rh;
                    resizes_done += 1;
                }

                let t0 = Instant::now();
                wd.beat("pump_messages", f as u64);
                win.pump_messages();

                wd.beat("render_draw", f as u64);
                let phase = ((f % 120) as f32) / 120.0;
                let shift = (phase * std::f32::consts::TAU).sin() * 0.14;
                let clear_col = [
                    0.06 + 0.14 * phase,
                    0.08 + 0.14 * (1.0 - phase),
                    0.18 + 0.12 * (phase * 2.0 - 1.0).abs(),
                    1.0,
                ];
                update_frame_cb(&ctx, &cb, [phase, 1.0 - phase, shift, phase])?;

                let vp = D3D11Viewport {
                    top_left_x: 0.0,
                    top_left_y: 0.0,
                    width: cur_w as f32,
                    height: cur_h as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                if let Some(ref cur_rtv) = rtv {
                    ctx_om_set_rtv(&ctx, Some(cur_rtv));
                    ctx_rs_set_viewport(&ctx, &vp);
                    ctx_rs_set_state(&ctx, &rs);
                    ctx_clear_rtv(&ctx, cur_rtv, &clear_col);
                    ctx_ia_set_topology(&ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx_vs_set_shader(&ctx, &vs);
                    ctx_ps_set_shader(&ctx, &ps);
                    ctx_vs_set_cb(&ctx, &cb);
                    ctx_ps_set_cb(&ctx, &cb);
                    ctx_draw(&ctx, 3, 0);
                }

                wd.beat("present", f as u64);
                // SAFETY: Valid COM call on `IDXGISwapChain::Present(0, 0)`.
                let hr = unsafe { sc_present(swapchain.as_ptr(), 0, 0) };
                if hr < 0 {
                    return Err(format!(
                        "IDXGISwapChain::Present(0, 0) failed at stage=present frame={f}: hr={}",
                        fmt_hr(hr)
                    ));
                }

                wd.beat("post_present", f as u64);
                frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            ctx_om_set_rtv(&ctx, None);
            let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
            let done_frames = frame_times_ms.len() as u64;
            let resize_note = if resizes_done > 0 {
                format!(" + {resizes_done} ResizeBuffers ({orig_w}x{orig_h}->{mid_w}x{mid_h}->{orig_w}x{orig_h})")
            } else {
                String::new()
            };

            Ok(TestMetrics {
                frames: done_frames,
                fps,
                p50_ms,
                p99_ms,
                unique_frames: done_frames as u32,
                vram_mb: Some(info.vram_mb),
                notes: format!(
                    "{orig_w}x{orig_h} {used_effect} x3{resize_note} | {}",
                    info.name
                ),
                ..Default::default()
            })
        };

        match run() {
            Ok(m) => CaseOutcome::Pass(m),
            Err(e) => CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            },
        }
    }
}
