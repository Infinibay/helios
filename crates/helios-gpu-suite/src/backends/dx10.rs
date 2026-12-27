//! DirectX 10 GPU test backend (runs through DXVK `d3d10core.dll` + `d3d11.dll` + `dxgi.dll`
//! behind Windows `d3d10.dll`).
//!
//! Uses dynamic `LoadLibraryA` / `GetProcAddress` loading and minimal manual COM vtable FFI
//! verified against MinGW-w64 `d3d10.h`, `d3d10misc.h`, `dxgi.h`, and `d3dcompiler.h`.

#[cfg(not(windows))]
use crate::backends::CaseOutcome;
use crate::backends::run_case;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;

const API: &str = "dx10";

pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut results = Vec::new();

    if let Some(r) = run_case(
        API,
        "dx10_device_and_swapchain",
        cfg,
        wd,
        test_device_and_swapchain,
    ) {
        results.push(r);
    }
    if let Some(r) = run_case(
        API,
        "dx10_shaders_rtt_and_present",
        cfg,
        wd,
        test_shaders_rtt_and_present,
    ) {
        results.push(r);
    }

    results
}

#[cfg(not(windows))]
fn test_device_and_swapchain(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 10 tests require Windows".to_string())
}

#[cfg(not(windows))]
fn test_shaders_rtt_and_present(_cfg: &SuiteConfig, _wd: &WatchdogHandle) -> CaseOutcome {
    CaseOutcome::Skip("DirectX 10 tests require Windows".to_string())
}

#[cfg(windows)]
use win_impl::{test_device_and_swapchain, test_shaders_rtt_and_present};

#[cfg(windows)]
mod win_impl {
    use crate::backends::CaseOutcome;
    use crate::crc::{inspect_rgba_frame, verify_frame_change};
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

    const DXGI_ERROR_NOT_FOUND: Hresult = 0x887A_0002u32 as i32;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;

    const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x20;
    const DXGI_SWAP_EFFECT_DISCARD: u32 = 0;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;

    const D3D10_DRIVER_TYPE_HARDWARE: u32 = 0;
    const D3D10_SDK_VERSION: u32 = 29;

    const D3D10_USAGE_DEFAULT: u32 = 0;
    const D3D10_USAGE_DYNAMIC: u32 = 2;
    const D3D10_USAGE_STAGING: u32 = 3;

    const D3D10_BIND_CONSTANT_BUFFER: u32 = 0x4;
    const D3D10_BIND_RENDER_TARGET: u32 = 0x20;

    const D3D10_CPU_ACCESS_WRITE: u32 = 0x10000;
    const D3D10_CPU_ACCESS_READ: u32 = 0x20000;

    const D3D10_MAP_READ: u32 = 1;
    const D3D10_MAP_WRITE_DISCARD: u32 = 4;

    const D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST: u32 = 4;
    const D3D10_FILL_SOLID: u32 = 3;
    const D3D10_CULL_NONE: u32 = 1;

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

    const IID_ID3D10TEXTURE2D: Guid = Guid {
        data1: 0x9b7e_4c04,
        data2: 0x342c,
        data3: 0x4106,
        data4: [0xa1, 0x9f, 0x4f, 0x27, 0x04, 0xf6, 0x89, 0xf0],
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

    /// Note: `D3D10_BUFFER_DESC` has 5 fields (no `StructureByteStride`).
    #[repr(C)]
    struct D3D10BufferDesc {
        byte_width: u32,
        usage: u32,
        bind_flags: u32,
        cpu_access_flags: u32,
        misc_flags: u32,
    }

    #[repr(C)]
    struct D3D10Texture2DDesc {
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
    struct D3D10SubresourceData {
        p_sys_mem: *const c_void,
        sys_mem_pitch: u32,
        sys_mem_slice_pitch: u32,
    }

    #[repr(C)]
    struct D3D10MappedTexture2D {
        p_data: *mut c_void,
        row_pitch: u32,
    }

    /// Note: `D3D10_VIEWPORT` uses `INT`/`UINT` for coordinates & dimensions (unlike D3D11 floats).
    #[repr(C)]
    struct D3D10Viewport {
        top_left_x: i32,
        top_left_y: i32,
        width: u32,
        height: u32,
        min_depth: f32,
        max_depth: f32,
    }

    #[repr(C)]
    struct D3D10RasterizerDesc {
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
        assert!(size_of::<D3D10BufferDesc>() == 20);
        assert!(size_of::<D3D10Texture2DDesc>() == 44);
        assert!(size_of::<D3D10MappedTexture2D>() == 16);
        assert!(size_of::<D3D10Viewport>() == 24);
        assert!(size_of::<D3D10RasterizerDesc>() == 40);
    };

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> Hmodule;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *const c_void;
        fn GetLastError() -> u32;
    }

    type FnCreateDxgiFactory1 =
        unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut c_void) -> Hresult;

    type FnD3D10CreateDeviceAndSwapChain = unsafe extern "system" fn(
        p_adapter: *mut c_void,
        driver_type: u32,
        software: Hmodule,
        flags: u32,
        sdk_version: u32,
        p_swap_chain_desc: *mut DxgiSwapChainDesc,
        pp_swap_chain: *mut *mut c_void,
        pp_device: *mut *mut c_void,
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
                // SAFETY: Releasing owned COM reference on drop.
                unsafe {
                    release(self.ptr);
                }
            }
        }
    }

    /// # Safety
    /// `this` must be a valid non-null COM object pointer and `F` must match slot `slot`.
    #[inline]
    unsafe fn vtbl_fn<F: Copy>(this: *mut c_void, slot: usize) -> F {
        const {
            assert!(size_of::<F>() == size_of::<*const c_void>());
        }
        // SAFETY: First word of COM object is vtable pointer.
        let vtbl = unsafe { *(this as *const *const *const c_void) };
        // SAFETY: Caller verified `slot` against MinGW `d3d10.h` / `dxgi.h`.
        let func_ptr = unsafe { *vtbl.add(slot) };
        // SAFETY: Caller guarantees `F` matches ABI signature.
        unsafe { transmute_copy(&func_ptr) }
    }

    fn load_dll(name_nul: &[u8]) -> Result<Hmodule, String> {
        let label = std::str::from_utf8(&name_nul[..name_nul.len().saturating_sub(1)])
            .unwrap_or("unknown.dll");
        // SAFETY: `name_nul` is NUL-terminated ASCII.
        let h = unsafe { LoadLibraryA(name_nul.as_ptr().cast()) };
        if h.is_null() {
            // SAFETY: `GetLastError` is always safe.
            let err = unsafe { GetLastError() };
            return Err(format!("LoadLibraryA({label}) failed (GetLastError={err})"));
        }
        Ok(h)
    }

    /// # Safety
    /// `F` must match the exported symbol signature.
    unsafe fn load_proc<F: Copy>(hmod: Hmodule, sym_nul: &[u8]) -> Result<F, String> {
        const {
            assert!(size_of::<F>() == size_of::<*const c_void>());
        }
        let label = std::str::from_utf8(&sym_nul[..sym_nul.len().saturating_sub(1)])
            .unwrap_or("unknown");
        // SAFETY: `hmod` is valid and `sym_nul` is NUL-terminated ASCII.
        let p = unsafe { GetProcAddress(hmod, sym_nul.as_ptr().cast()) };
        if p.is_null() {
            // SAFETY: `GetLastError` is always safe.
            let err = unsafe { GetLastError() };
            return Err(format!(
                "GetProcAddress({label}) failed (GetLastError={err})"
            ));
        }
        // SAFETY: Caller guarantees `F` matches exported signature.
        Ok(unsafe { transmute_copy(&p) })
    }

    fn fmt_hr(hr: Hresult) -> String {
        format!("0x{:08X}", hr as u32)
    }

    fn utf16_z_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    struct Dx10Libs {
        create_dxgi_factory1: FnCreateDxgiFactory1,
        d3d10_create_device_and_swap_chain: FnD3D10CreateDeviceAndSwapChain,
        d3d10core_loaded: bool,
    }

    impl Dx10Libs {
        fn load() -> Result<Self, String> {
            // Preload app-local DXVK modules (`dxgi.dll`, `d3d11.dll`, `d3d10core.dll`)
            // BEFORE loading `d3d10.dll` so Windows `d3d10.dll` binds to DXVK's `d3d10core.dll`.
            let dxgi = load_dll(b"dxgi.dll\0")?;
            let _ = load_dll(b"d3d11.dll\0");
            let d3d10core_loaded = load_dll(b"d3d10core.dll\0").is_ok();
            let d3d10 = load_dll(b"d3d10.dll\0")?;

            // SAFETY: Export signature matches MinGW `dxgi.h`.
            let create_dxgi_factory1 = unsafe { load_proc(dxgi, b"CreateDXGIFactory1\0") }?;
            // SAFETY: Export signature matches MinGW `d3d10misc.h`.
            let d3d10_create_device_and_swap_chain =
                unsafe { load_proc(d3d10, b"D3D10CreateDeviceAndSwapChain\0") }?;
            Ok(Self {
                create_dxgi_factory1,
                d3d10_create_device_and_swap_chain,
                d3d10core_loaded,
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
        vram_mb: f64,
    }

    fn enum_primary_adapter(libs: &Dx10Libs) -> Result<AdapterInfo, String> {
        let mut factory_raw: *mut c_void = ptr::null_mut();
        // SAFETY: Valid GUID and output pointer.
        let hr = unsafe { (libs.create_dxgi_factory1)(&IID_IDXGIFACTORY1, &mut factory_raw) };
        if hr < 0 {
            return Err(format!("CreateDXGIFactory1 failed: hr={}", fmt_hr(hr)));
        }
        let factory = ComPtr::new(factory_raw)
            .ok_or_else(|| "CreateDXGIFactory1 returned null".to_string())?;

        // IDXGIFactory1::EnumAdapters1 = slot 12
        // SAFETY: `factory` is an `IDXGIFactory1`.
        let enum_adapters1: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Hresult =
            unsafe { vtbl_fn(factory.as_ptr(), 12) };

        let mut chosen: Option<AdapterInfo> = None;
        let mut fallback: Option<AdapterInfo> = None;

        for idx in 0..16u32 {
            let mut adapter_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid COM call.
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

            // IDXGIAdapter1::GetDesc1 = slot 10
            // SAFETY: `adapter` is an `IDXGIAdapter1`.
            let get_desc1: unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> Hresult =
                unsafe { vtbl_fn(adapter.as_ptr(), 10) };
            let mut desc = MaybeUninit::<DxgiAdapterDesc1>::zeroed();
            // SAFETY: Valid output buffer for `GetDesc1`.
            if unsafe { get_desc1(adapter.as_ptr(), desc.as_mut_ptr()) } < 0 {
                continue;
            }
            // SAFETY: `GetDesc1` initialized `desc`.
            let desc = unsafe { desc.assume_init() };
            let info = AdapterInfo {
                adapter,
                name: utf16_z_to_string(&desc.description),
                vram_mb: (desc.dedicated_video_memory as f64) / (1024.0 * 1024.0),
            };
            let is_sw = (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            if !is_sw && chosen.is_none() {
                chosen = Some(info);
            } else if fallback.is_none() {
                fallback = Some(info);
            }
        }

        chosen
            .or(fallback)
            .ok_or_else(|| "EnumAdapters1 returned zero DXGI adapters".to_string())
    }

    fn create_dx10_device_and_swapchain(
        libs: &Dx10Libs,
        adapter: &ComPtr,
        hwnd: Hwnd,
        width: u32,
        height: u32,
    ) -> Result<(ComPtr, ComPtr, &'static str), String> {
        let make_desc = |swap_effect: u32| DxgiSwapChainDesc {
            buffer_desc: DxgiModeDesc {
                width,
                height,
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
            output_window: hwnd,
            windowed: 1,
            swap_effect,
            flags: 0,
        };

        let attempts: [(*mut c_void, u32, &'static str); 4] = [
            (adapter.as_ptr(), DXGI_SWAP_EFFECT_FLIP_DISCARD, "FLIP_DISCARD"),
            (adapter.as_ptr(), DXGI_SWAP_EFFECT_DISCARD, "DISCARD"),
            (ptr::null_mut(), DXGI_SWAP_EFFECT_FLIP_DISCARD, "FLIP_DISCARD(default-adapter)"),
            (ptr::null_mut(), DXGI_SWAP_EFFECT_DISCARD, "DISCARD(default-adapter)"),
        ];

        let mut last_hr = 0i32;
        for (adp, effect, label) in attempts {
            let mut desc = make_desc(effect);
            let mut sc_raw: *mut c_void = ptr::null_mut();
            let mut dev_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid arguments for `D3D10CreateDeviceAndSwapChain`.
            let hr = unsafe {
                (libs.d3d10_create_device_and_swap_chain)(
                    adp,
                    D3D10_DRIVER_TYPE_HARDWARE,
                    ptr::null_mut(),
                    0,
                    D3D10_SDK_VERSION,
                    &mut desc,
                    &mut sc_raw,
                    &mut dev_raw,
                )
            };
            if hr >= 0 {
                let sc = ComPtr::new(sc_raw)
                    .ok_or_else(|| "D3D10CreateDeviceAndSwapChain returned null swapchain".to_string())?;
                let dev = ComPtr::new(dev_raw)
                    .ok_or_else(|| "D3D10CreateDeviceAndSwapChain returned null device".to_string())?;
                return Ok((dev, sc, label));
            }
            last_hr = hr;
        }

        Err(format!(
            "D3D10CreateDeviceAndSwapChain failed: hr={}",
            fmt_hr(last_hr)
        ))
    }

    fn blob_bytes(blob: &ComPtr) -> &[u8] {
        // ID3D10Blob: GetBufferPointer = slot 3, GetBufferSize = slot 4
        // SAFETY: `blob` is a valid `ID3D10Blob`.
        let get_ptr: unsafe extern "system" fn(*mut c_void) -> *const c_void =
            unsafe { vtbl_fn(blob.as_ptr(), 3) };
        // SAFETY: `blob` is a valid `ID3D10Blob`.
        let get_size: unsafe extern "system" fn(*mut c_void) -> usize =
            unsafe { vtbl_fn(blob.as_ptr(), 4) };
        // SAFETY: Valid COM calls on owned blob.
        let p = unsafe { get_ptr(blob.as_ptr()) };
        // SAFETY: Valid COM calls on owned blob.
        let sz = unsafe { get_size(blob.as_ptr()) };
        if p.is_null() || sz == 0 {
            &[]
        } else {
            // SAFETY: Buffer is valid for `sz` bytes while `blob` is alive.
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
        // SAFETY: Valid source bytes and NUL-terminated ASCII entry/target strings.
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
            return Err(format!("D3DCompile failed: hr={} {}", fmt_hr(hr), msg));
        }
        ComPtr::new(code_raw).ok_or_else(|| "D3DCompile returned null blob".to_string())
    }

    // ---- ID3D10Device / ID3D10Buffer / ID3D10Texture2D wrappers ----

    fn d3d10_vs_set_cb(dev: &ComPtr, buf: &ComPtr) {
        // ID3D10Device::VSSetConstantBuffers = slot 3
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 3) };
        let arr = [buf.as_ptr()];
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), 0, 1, arr.as_ptr()) };
    }

    fn d3d10_ps_set_shader(dev: &ComPtr, ps: &ComPtr) {
        // ID3D10Device::PSSetShader = slot 5
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 5) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), ps.as_ptr()) };
    }

    fn d3d10_vs_set_shader(dev: &ComPtr, vs: &ComPtr) {
        // ID3D10Device::VSSetShader = slot 7
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 7) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), vs.as_ptr()) };
    }

    fn d3d10_draw(dev: &ComPtr, vertex_count: u32, start_vertex: u32) {
        // ID3D10Device::Draw = slot 9
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32) =
            unsafe { vtbl_fn(dev.as_ptr(), 9) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), vertex_count, start_vertex) };
    }

    fn d3d10_ps_set_cb(dev: &ComPtr, buf: &ComPtr) {
        // ID3D10Device::PSSetConstantBuffers = slot 10
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 10) };
        let arr = [buf.as_ptr()];
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), 0, 1, arr.as_ptr()) };
    }

    fn d3d10_ia_set_topology(dev: &ComPtr, topology: u32) {
        // ID3D10Device::IASetPrimitiveTopology = slot 18
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32) = unsafe { vtbl_fn(dev.as_ptr(), 18) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), topology) };
    }

    fn d3d10_om_set_rtv(dev: &ComPtr, rtv: Option<&ComPtr>) {
        // ID3D10Device::OMSetRenderTargets = slot 24
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void, *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 24) };
        match rtv {
            Some(v) => {
                let arr = [v.as_ptr()];
                // SAFETY: Valid COM call.
                unsafe { f(dev.as_ptr(), 1, arr.as_ptr(), ptr::null_mut()) };
            }
            None => {
                // SAFETY: Valid COM call to unbind RTVs.
                unsafe { f(dev.as_ptr(), 0, ptr::null(), ptr::null_mut()) };
            }
        }
    }

    fn d3d10_rs_set_state(dev: &ComPtr, state: &ComPtr) {
        // ID3D10Device::RSSetState = slot 29
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 29) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), state.as_ptr()) };
    }

    fn d3d10_rs_set_viewport(dev: &ComPtr, vp: &D3D10Viewport) {
        // ID3D10Device::RSSetViewports = slot 30
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, u32, *const D3D10Viewport) =
            unsafe { vtbl_fn(dev.as_ptr(), 30) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), 1, vp) };
    }

    fn d3d10_copy_resource(dev: &ComPtr, dst: &ComPtr, src: &ComPtr) {
        // ID3D10Device::CopyResource = slot 33
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) =
            unsafe { vtbl_fn(dev.as_ptr(), 33) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), dst.as_ptr(), src.as_ptr()) };
    }

    fn d3d10_clear_rtv(dev: &ComPtr, rtv: &ComPtr, color: &[f32; 4]) {
        // ID3D10Device::ClearRenderTargetView = slot 35
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(*mut c_void, *mut c_void, *const f32) =
            unsafe { vtbl_fn(dev.as_ptr(), 35) };
        // SAFETY: Valid COM call.
        unsafe { f(dev.as_ptr(), rtv.as_ptr(), color.as_ptr()) };
    }

    fn d3d10_create_buffer(dev: &ComPtr, desc: &D3D10BufferDesc) -> Result<ComPtr, String> {
        // ID3D10Device::CreateBuffer = slot 71
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D10BufferDesc,
            *const D3D10SubresourceData,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 71) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), desc, ptr::null(), &mut out) };
        if hr < 0 {
            return Err(format!("ID3D10Device::CreateBuffer failed: hr={}", fmt_hr(hr)));
        }
        ComPtr::new(out).ok_or_else(|| "ID3D10Device::CreateBuffer returned null".to_string())
    }

    fn d3d10_create_texture2d(dev: &ComPtr, desc: &D3D10Texture2DDesc) -> Result<ComPtr, String> {
        // ID3D10Device::CreateTexture2D = slot 73
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D10Texture2DDesc,
            *const D3D10SubresourceData,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 73) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), desc, ptr::null(), &mut out) };
        if hr < 0 {
            return Err(format!(
                "ID3D10Device::CreateTexture2D failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out).ok_or_else(|| "ID3D10Device::CreateTexture2D returned null".to_string())
    }

    fn d3d10_create_rtv(dev: &ComPtr, resource: &ComPtr) -> Result<ComPtr, String> {
        // ID3D10Device::CreateRenderTargetView = slot 76
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            *const c_void,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 76) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), resource.as_ptr(), ptr::null(), &mut out) };
        if hr < 0 {
            return Err(format!(
                "ID3D10Device::CreateRenderTargetView failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out)
            .ok_or_else(|| "ID3D10Device::CreateRenderTargetView returned null".to_string())
    }

    fn d3d10_create_vs(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
        // ID3D10Device::CreateVertexShader = slot 79
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 79) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), &mut out) };
        if hr < 0 {
            return Err(format!(
                "ID3D10Device::CreateVertexShader failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out).ok_or_else(|| "ID3D10Device::CreateVertexShader returned null".to_string())
    }

    fn d3d10_create_ps(dev: &ComPtr, bytecode: &[u8]) -> Result<ComPtr, String> {
        // ID3D10Device::CreatePixelShader = slot 82
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            usize,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 82) };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), bytecode.as_ptr().cast(), bytecode.len(), &mut out) };
        if hr < 0 {
            return Err(format!(
                "ID3D10Device::CreatePixelShader failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out).ok_or_else(|| "ID3D10Device::CreatePixelShader returned null".to_string())
    }

    fn d3d10_create_rasterizer_cull_none(dev: &ComPtr) -> Result<ComPtr, String> {
        // ID3D10Device::CreateRasterizerState = slot 85
        // SAFETY: `dev` is an `ID3D10Device`.
        let f: unsafe extern "system" fn(
            *mut c_void,
            *const D3D10RasterizerDesc,
            *mut *mut c_void,
        ) -> Hresult = unsafe { vtbl_fn(dev.as_ptr(), 85) };
        let desc = D3D10RasterizerDesc {
            fill_mode: D3D10_FILL_SOLID,
            cull_mode: D3D10_CULL_NONE,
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
        // SAFETY: Valid COM call.
        let hr = unsafe { f(dev.as_ptr(), &desc, &mut out) };
        if hr < 0 {
            return Err(format!(
                "ID3D10Device::CreateRasterizerState failed: hr={}",
                fmt_hr(hr)
            ));
        }
        ComPtr::new(out)
            .ok_or_else(|| "ID3D10Device::CreateRasterizerState returned null".to_string())
    }

    fn d3d10_buffer_update_cb(cb: &ComPtr, params: [f32; 4]) -> Result<(), String> {
        // ID3D10Buffer::Map = slot 10, Unmap = slot 11
        // SAFETY: `cb` is an `ID3D10Buffer`.
        let map_fn: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> Hresult =
            unsafe { vtbl_fn(cb.as_ptr(), 10) };
        // SAFETY: `cb` is an `ID3D10Buffer`.
        let unmap_fn: unsafe extern "system" fn(*mut c_void) = unsafe { vtbl_fn(cb.as_ptr(), 11) };
        let mut data_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Mapping dynamic constant buffer with `D3D10_MAP_WRITE_DISCARD`.
        let hr = unsafe { map_fn(cb.as_ptr(), D3D10_MAP_WRITE_DISCARD, 0, &mut data_ptr) };
        if hr < 0 || data_ptr.is_null() {
            return Err(format!("ID3D10Buffer::Map failed: hr={}", fmt_hr(hr)));
        }
        // SAFETY: Constant buffer is 16 bytes (`[f32; 4]`) and mapped for write.
        unsafe {
            ptr::copy_nonoverlapping(
                params.as_ptr().cast::<u8>(),
                data_ptr.cast::<u8>(),
                size_of::<[f32; 4]>(),
            );
            unmap_fn(cb.as_ptr());
        }
        Ok(())
    }

    fn d3d10_tex2d_map_read(tex: &ComPtr) -> Result<D3D10MappedTexture2D, String> {
        // ID3D10Texture2D::Map = slot 10
        // SAFETY: `tex` is an `ID3D10Texture2D`.
        let map_fn: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            *mut D3D10MappedTexture2D,
        ) -> Hresult = unsafe { vtbl_fn(tex.as_ptr(), 10) };
        let mut mapped = D3D10MappedTexture2D {
            p_data: ptr::null_mut(),
            row_pitch: 0,
        };
        // SAFETY: Mapping staging texture for CPU read.
        let hr = unsafe { map_fn(tex.as_ptr(), 0, D3D10_MAP_READ, 0, &mut mapped) };
        if hr < 0 || mapped.p_data.is_null() {
            return Err(format!("ID3D10Texture2D::Map failed: hr={}", fmt_hr(hr)));
        }
        Ok(mapped)
    }

    fn d3d10_tex2d_unmap(tex: &ComPtr) {
        // ID3D10Texture2D::Unmap = slot 11
        // SAFETY: `tex` is an `ID3D10Texture2D`.
        let unmap_fn: unsafe extern "system" fn(*mut c_void, u32) =
            unsafe { vtbl_fn(tex.as_ptr(), 11) };
        // SAFETY: Unmapping previously mapped subresource 0.
        unsafe { unmap_fn(tex.as_ptr(), 0) };
    }

    const HLSL_TRIANGLE_SM4: &str = r#"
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
        o.col = float3(1.0, p, 0.2);
    } else if (vid == 1) {
        o.pos = float4(shift * 0.5, 0.85, 0.0, 1.0);
        o.col = float3(0.2, 1.0, p);
    } else {
        o.pos = float4(0.85 + shift, -0.85, 0.0, 1.0);
        o.col = float3(p, 0.2, 1.0);
    }
    return o;
}

float4 PSMain(VSOut inp) : SV_Target {
    float g = frac((inp.pos.x + inp.pos.y) * 0.005 + u_params.w);
    return float4(saturate(inp.col * 0.8 + g * 0.2), 1.0);
}
"#;

    // =========================================================================
    // Test 1: dx10_device_and_swapchain
    // =========================================================================
    pub fn test_device_and_swapchain(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx10Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };

        let run = || -> Result<TestMetrics, String> {
            wd.beat("enum_adapter", 0);
            let info = enum_primary_adapter(&libs)?;

            wd.beat("create_window", 0);
            let win = TestWindow::new(
                "Helios GPU Suite - DX10 Init",
                cfg.width.min(640),
                cfg.height.min(360),
                false,
            )?;

            wd.beat("d3d10_create_device_and_swapchain", 0);
            let (dev, swapchain, effect) = create_dx10_device_and_swapchain(
                &libs,
                &info.adapter,
                win.hwnd(),
                win.width(),
                win.height(),
            )?;

            // Verify we can fetch backbuffer 0 as ID3D10Texture2D and create an RTV.
            wd.beat("verify_backbuffer_rtv", 0);
            // IDXGISwapChain::GetBuffer = slot 9
            // SAFETY: `swapchain` is an `IDXGISwapChain`.
            let sc_get_buffer: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> Hresult = unsafe { vtbl_fn(swapchain.as_ptr(), 9) };
            let mut bb_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid COM call on `IDXGISwapChain::GetBuffer`.
            let hr =
                unsafe { sc_get_buffer(swapchain.as_ptr(), 0, &IID_ID3D10TEXTURE2D, &mut bb_raw) };
            if hr < 0 {
                return Err(format!("IDXGISwapChain::GetBuffer failed: hr={}", fmt_hr(hr)));
            }
            let bb = ComPtr::new(bb_raw)
                .ok_or_else(|| "GetBuffer returned null ID3D10Texture2D".to_string())?;
            let _rtv = d3d10_create_rtv(&dev, &bb)?;

            Ok(TestMetrics {
                vram_mb: Some(info.vram_mb),
                notes: format!(
                    "{} ({:.0} MiB, {effect}, d3d10core={})",
                    info.name, info.vram_mb, libs.d3d10core_loaded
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
    // Test 2: dx10_shaders_rtt_and_present
    // =========================================================================
    pub fn test_shaders_rtt_and_present(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
        wd.beat("load_dlls", 0);
        let libs = match Dx10Libs::load() {
            Ok(l) => l,
            Err(e) => return CaseOutcome::Skip(e),
        };
        let d3d_compile = match load_d3dcompiler() {
            Ok(f) => f,
            Err(e) => return CaseOutcome::Skip(e),
        };

        let run = || -> Result<TestMetrics, String> {
            wd.beat("enum_adapter", 0);
            let info = enum_primary_adapter(&libs)?;

            wd.beat("create_window", 0);
            let mut win = TestWindow::new(
                "Helios GPU Suite - DX10 Render",
                cfg.width,
                cfg.height,
                cfg.fullscreen,
            )?;

            wd.beat("d3d10_create_device_and_swapchain", 0);
            let (dev, swapchain, effect) = create_dx10_device_and_swapchain(
                &libs,
                &info.adapter,
                win.hwnd(),
                win.width(),
                win.height(),
            )?;

            wd.beat("compile_vs_ps_sm4", 0);
            let vs_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM4, b"VSMain\0", b"vs_4_0\0")?;
            let ps_blob = compile_hlsl(d3d_compile, HLSL_TRIANGLE_SM4, b"PSMain\0", b"ps_4_0\0")?;
            let vs = d3d10_create_vs(&dev, blob_bytes(&vs_blob))?;
            let ps = d3d10_create_ps(&dev, blob_bytes(&ps_blob))?;
            let rs = d3d10_create_rasterizer_cull_none(&dev)?;

            let cb_desc = D3D10BufferDesc {
                byte_width: 16,
                usage: D3D10_USAGE_DYNAMIC,
                bind_flags: D3D10_BIND_CONSTANT_BUFFER,
                cpu_access_flags: D3D10_CPU_ACCESS_WRITE,
                misc_flags: 0,
            };
            let cb = d3d10_create_buffer(&dev, &cb_desc)?;

            // Part A: Offscreen RTT 512x512 -> Staging Map CRC32 verification (frame 1 != frame 2)
            wd.beat("create_rtt_and_staging", 0);
            let rtt_w = 512u32;
            let rtt_h = 512u32;
            let rtt_desc = D3D10Texture2DDesc {
                width: rtt_w,
                height: rtt_h,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D10_USAGE_DEFAULT,
                bind_flags: D3D10_BIND_RENDER_TARGET,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let staging_desc = D3D10Texture2DDesc {
                usage: D3D10_USAGE_STAGING,
                bind_flags: 0,
                cpu_access_flags: D3D10_CPU_ACCESS_READ,
                ..rtt_desc
            };
            let rtt = d3d10_create_texture2d(&dev, &rtt_desc)?;
            let rtt_rtv = d3d10_create_rtv(&dev, &rtt)?;
            let staging = d3d10_create_texture2d(&dev, &staging_desc)?;

            let rtt_vp = D3D10Viewport {
                top_left_x: 0,
                top_left_y: 0,
                width: rtt_w,
                height: rtt_h,
                min_depth: 0.0,
                max_depth: 1.0,
            };

            let mut rtt_checks = Vec::with_capacity(2);
            let rtt_frames: [([f32; 4], [f32; 4]); 2] = [
                ([0.10, 0.16, 0.24, 1.0], [0.20, 0.80, -0.10, 0.15]),
                ([0.26, 0.12, 0.16, 1.0], [0.85, 0.15, 0.12, 0.72]),
            ];

            for (idx, (clear_col, params)) in rtt_frames.iter().enumerate() {
                let fnum = (idx + 1) as u64;
                wd.beat("rtt_draw", fnum);
                d3d10_buffer_update_cb(&cb, *params)?;
                d3d10_om_set_rtv(&dev, Some(&rtt_rtv));
                d3d10_rs_set_viewport(&dev, &rtt_vp);
                d3d10_rs_set_state(&dev, &rs);
                d3d10_clear_rtv(&dev, &rtt_rtv, clear_col);
                d3d10_ia_set_topology(&dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                d3d10_vs_set_shader(&dev, &vs);
                d3d10_ps_set_shader(&dev, &ps);
                d3d10_vs_set_cb(&dev, &cb);
                d3d10_ps_set_cb(&dev, &cb);
                d3d10_draw(&dev, 3, 0);

                wd.beat("rtt_copy_and_map", fnum);
                d3d10_copy_resource(&dev, &staging, &rtt);
                let mapped = d3d10_tex2d_map_read(&staging)?;
                let pitch = mapped.row_pitch as usize;
                let total_bytes = pitch.saturating_mul(rtt_h as usize);
                // SAFETY: Staging texture `rtt_h` rows of `row_pitch` bytes are readable while mapped.
                let pixels = unsafe {
                    std::slice::from_raw_parts(mapped.p_data.cast::<u8>(), total_bytes)
                };
                let check = inspect_rgba_frame(pixels, rtt_w, rtt_h, pitch);
                d3d10_tex2d_unmap(&staging);
                rtt_checks.push(check);
            }

            wd.beat("verify_rtt_crc", 2);
            verify_frame_change(&rtt_checks[0], &rtt_checks[1], true)?;

            // Part B: Swapchain Present(0, 0) loop for `cfg.frames` frames
            // IDXGISwapChain::Present = slot 8, GetBuffer = slot 9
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

            let mut bb_raw: *mut c_void = ptr::null_mut();
            // SAFETY: Valid COM call on `IDXGISwapChain::GetBuffer`.
            let hr =
                unsafe { sc_get_buffer(swapchain.as_ptr(), 0, &IID_ID3D10TEXTURE2D, &mut bb_raw) };
            if hr < 0 {
                return Err(format!("IDXGISwapChain::GetBuffer failed: hr={}", fmt_hr(hr)));
            }
            let bb = ComPtr::new(bb_raw)
                .ok_or_else(|| "GetBuffer returned null ID3D10Texture2D".to_string())?;
            let sc_rtv = d3d10_create_rtv(&dev, &bb)?;

            let sc_vp = D3D10Viewport {
                top_left_x: 0,
                top_left_y: 0,
                width: win.width(),
                height: win.height(),
                min_depth: 0.0,
                max_depth: 1.0,
            };

            let total_frames = cfg.effective_frames(500);
            let mut frame_times_ms = Vec::with_capacity(total_frames as usize);

            for f in 0..total_frames {
                if wd.is_hung() {
                    break;
                }
                let t0 = Instant::now();
                wd.beat("pump_messages", f as u64);
                win.pump_messages();

                wd.beat("render_draw", f as u64);
                let phase = ((f % 120) as f32) / 120.0;
                let shift = (phase * std::f32::consts::TAU).sin() * 0.14;
                let clear_col = [
                    0.08 + 0.12 * (1.0 - phase),
                    0.12 + 0.14 * phase,
                    0.20 + 0.10 * phase,
                    1.0,
                ];
                d3d10_buffer_update_cb(&cb, [phase, 1.0 - phase, shift, phase])?;
                d3d10_om_set_rtv(&dev, Some(&sc_rtv));
                d3d10_rs_set_viewport(&dev, &sc_vp);
                d3d10_rs_set_state(&dev, &rs);
                d3d10_clear_rtv(&dev, &sc_rtv, &clear_col);
                d3d10_ia_set_topology(&dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                d3d10_vs_set_shader(&dev, &vs);
                d3d10_ps_set_shader(&dev, &ps);
                d3d10_vs_set_cb(&dev, &cb);
                d3d10_ps_set_cb(&dev, &cb);
                d3d10_draw(&dev, 3, 0);

                wd.beat("present", f as u64);
                // SAFETY: Valid COM call on `IDXGISwapChain::Present(0, 0)`.
                let hr = unsafe { sc_present(swapchain.as_ptr(), 0, 0) };
                if hr < 0 {
                    return Err(format!(
                        "DX10 Present(0, 0) failed at stage=present frame={f}: hr={}",
                        fmt_hr(hr)
                    ));
                }

                wd.beat("post_present", f as u64);
                frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }

            d3d10_om_set_rtv(&dev, None);
            let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
            let done_frames = frame_times_ms.len() as u64;

            Ok(TestMetrics {
                frames: done_frames,
                fps,
                p50_ms,
                p99_ms,
                crc32: Some(rtt_checks[1].crc32),
                unique_frames: 2,
                vram_mb: Some(info.vram_mb),
                notes: format!(
                    "SM4 RTT crc1=0x{:08X} crc2=0x{:08X} + {}x{} {effect}",
                    rtt_checks[0].crc32,
                    rtt_checks[1].crc32,
                    win.width(),
                    win.height()
                ),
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
