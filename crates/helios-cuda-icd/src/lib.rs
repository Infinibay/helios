//! Cross-OS Guest CUDA Driver API Shim (`libhelios_cuda_icd.so` / `libcuda.so.1` on Linux,
//! `helios_cuda_icd.dll` / `nvcuda.dll` on Windows) for Helios (Specs 02 & 05).
//!
//! Shares the exact `helios-vk-icd::transport::TransportClient` (`helios-guest-agent` SHM broker,
//! `AF_VSOCK`, or TCP/TLS 1.3) and dispatches `OP_CUDA_*` (`0x0A01..=0x0A28`) directly to
//! `helios-host`'s unified `CudaSessionDispatcher` + shared `HeliosVramLedger`.
//!
//! Every `extern "system"` FFI entrypoint is wrapped in [`ffi_guard`] so a Rust panic can never
//! unwind across the C / Win32 `__stdcall` ABI boundary.

#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{
    CudaRpcReq, CudaRpcResp, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_FOUND, CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_NOT_READY,
    CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_NO_DEVICE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use helios_vk_icd::transport::TransportClient;
use parking_lot::Mutex;
use std::alloc::{self, Layout};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub type CuResult = u32;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuDevicePtrV1 = c_uint;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;

/// Advertised CUDA Driver API version (`12060` = CUDA 12.6).
const HELIOS_CUDA_DRIVER_VERSION: c_int = 12060;
/// CUDA Context API version (`3020` = CUDA 3.2+ 64-bit device pointers).
const HELIOS_CUDA_CTX_API_VERSION: c_uint = 3020;

/// CUDA `cuLaunchKernel` `extra` sentinel keys (`cuda.h`).
const CU_LAUNCH_PARAM_END: usize = 0x00;
const CU_LAUNCH_PARAM_BUFFER_POINTER: usize = 0x01;
const CU_LAUNCH_PARAM_BUFFER_SIZE: usize = 0x02;

/// CUDA device attribute constants (`cuda.h`) for `cuDeviceComputeCapability`.
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

/// `CUdriverProcAddressQueryResult` values (`cuda.h`).
const CU_GET_PROC_ADDRESS_SUCCESS: c_int = 0;
const CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND: c_int = 1;

/// Maximum module image size we will read from an unsized guest pointer (256 MiB).
const MAX_MODULE_IMAGE_BYTES: usize = 256 * 1024 * 1024;

/// CUDA fatbin and wrapper magics (little-endian).
const FATBIN_MAGIC_MODERN: u32 = 0xBA55_ED50;
const FATBIN_MAGIC_LEGACY: u32 = 0x1EE5_5A01;
const FATBIN_WRAPPER_MAGIC: u32 = 0x4662_43B1;

#[inline]
fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

#[derive(Default)]
struct ThreadCtxState {
    stack: Vec<u64>,
    explicitly_unbound: bool,
}

struct CudaClientState {
    transport: Arc<TransportClient>,
    initialized: bool,
    /// Tracks `ctx_id -> device_ordinal` for `cuCtxGetDevice` & validation.
    ctx_ordinals: HashMap<u64, i32>,
    /// Tracks `ordinal -> (primary_ctx_id, refcount)` for `cuDevicePrimaryCtxRetain`/`Release`.
    primary_ctxs: HashMap<i32, (u64, u32)>,
    /// Tracks `ordinal -> flags` set via `cuDevicePrimaryCtxSetFlags`.
    primary_ctx_flags: HashMap<i32, u32>,
    /// Last created/bound context as fallback when a thread has never bound/unbound a context.
    default_ctx: u64,
    /// Cached kernel parameter `(offset, size)` metadata keyed by `func_id`.
    func_params: HashMap<u64, Vec<(u32, u32)>>,
    /// Tracks `module_id -> Vec<func_id>` so `cuModuleUnload` evicts cached param metadata.
    module_funcs: HashMap<u64, Vec<u64>>,
    /// Tracks guest host-pinned allocations from `cuMemAllocHost` / `cuMemHostAlloc`.
    host_allocs: HashMap<usize, Layout>,
}

static GLOBAL_STATE: OnceLock<Mutex<Option<CudaClientState>>> = OnceLock::new();
/// Single-flight lock preventing TOCTOU races in `cuDevicePrimaryCtxRetain` / `Release` / `Reset`.
static PRIMARY_CTX_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

thread_local! {
    static THREAD_CTX: RefCell<ThreadCtxState> = RefCell::new(ThreadCtxState::default());
}

fn state_lock() -> &'static Mutex<Option<CudaClientState>> {
    GLOBAL_STATE.get_or_init(|| Mutex::new(None))
}

fn primary_ctx_lock() -> &'static Mutex<()> {
    PRIMARY_CTX_LOCK.get_or_init(|| Mutex::new(()))
}

/// Injects an explicit [`TransportClient`] (used by unit and integration tests).
pub fn init_with_transport(transport: Arc<TransportClient>) -> CuResult {
    let mut guard = state_lock().lock();
    *guard = Some(CudaClientState {
        transport,
        initialized: true,
        ctx_ordinals: HashMap::new(),
        primary_ctxs: HashMap::new(),
        primary_ctx_flags: HashMap::new(),
        default_ctx: 0,
        func_params: HashMap::new(),
        module_funcs: HashMap::new(),
        host_allocs: HashMap::new(),
    });
    drop(guard);
    match rpc_call(&CudaRpcReq::Init { flags: 0 }) {
        Ok(CudaRpcResp::Status { cu_result }) => cu_result,
        Ok(_) => CUDA_SUCCESS,
        Err(rc) => rc,
    }
}

/// Clears global state and thread-local context stack (for deterministic tests).
pub fn reset_client_state() {
    let old_allocs = {
        let mut guard = state_lock().lock();
        let allocs = guard
            .as_mut()
            .map(|st| std::mem::take(&mut st.host_allocs))
            .unwrap_or_default();
        *guard = None;
        allocs
    };
    for (addr, layout) in old_allocs {
        // SAFETY: Each `(addr, layout)` came from `alloc::alloc` in `alloc_host_pinned`.
        unsafe {
            alloc::dealloc(addr as *mut u8, layout);
        }
    }
    THREAD_CTX.with(|s| {
        let mut st = s.borrow_mut();
        st.stack.clear();
        st.explicitly_unbound = false;
    });
}

fn ensure_connected_and_init(flags: u32) -> CuResult {
    if flags != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    {
        let mut guard = state_lock().lock();
        if guard.is_none() {
            let Ok(transport) = TransportClient::connect_auto() else {
                return CUDA_ERROR_NO_DEVICE;
            };
            *guard = Some(CudaClientState {
                transport: Arc::new(transport),
                initialized: false,
                ctx_ordinals: HashMap::new(),
                primary_ctxs: HashMap::new(),
                primary_ctx_flags: HashMap::new(),
                default_ctx: 0,
                func_params: HashMap::new(),
                module_funcs: HashMap::new(),
                host_allocs: HashMap::new(),
            });
        }
    }
    match rpc_call(&CudaRpcReq::Init { flags }) {
        Ok(CudaRpcResp::Status { cu_result }) => {
            if cu_result == CUDA_SUCCESS {
                if let Some(ref mut st) = *state_lock().lock() {
                    st.initialized = true;
                }
            }
            cu_result
        }
        Ok(_) => CUDA_ERROR_INVALID_VALUE,
        Err(rc) => rc,
    }
}

fn active_transport() -> Result<Arc<TransportClient>, CuResult> {
    let guard = state_lock().lock();
    let Some(ref st) = *guard else {
        return Err(CUDA_ERROR_NOT_INITIALIZED);
    };
    Ok(Arc::clone(&st.transport))
}

fn max_transfer_chunk(transport: &TransportClient) -> usize {
    // Leave 64 bytes of headroom for `CudaRpcReq::Memcpy*` framing inside the SHM bulk arena.
    transport.max_transfer_chunk_bytes().saturating_sub(64).max(4096)
}

fn current_ctx_id() -> Result<u64, CuResult> {
    let (from_tls, unbound) = THREAD_CTX.with(|s| {
        let st = s.borrow();
        (st.stack.last().copied(), st.explicitly_unbound)
    });
    if let Some(id) = from_tls {
        if id != 0 {
            return Ok(id);
        }
    }
    if unbound {
        return Err(CUDA_ERROR_INVALID_HANDLE);
    }
    let guard = state_lock().lock();
    let Some(ref st) = *guard else {
        return Err(CUDA_ERROR_NOT_INITIALIZED);
    };
    if st.default_ctx != 0 {
        Ok(st.default_ctx)
    } else {
        Err(CUDA_ERROR_INVALID_HANDLE)
    }
}

fn rpc_call(req: &CudaRpcReq) -> Result<CudaRpcResp, CuResult> {
    let transport = active_transport()?;
    let mut w = BinWriter::with_capacity(64);
    req.encode(&mut w).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let (_, resp_bytes) = transport
        .call_sync_on_queue(0, req.opcode(), 0, 0, w.as_slice())
        .map_err(|_| CUDA_ERROR_NO_DEVICE)?;
    let mut r = BinReader::new(&resp_bytes);
    CudaRpcResp::decode(&mut r).map_err(|_| CUDA_ERROR_INVALID_VALUE)
}

fn rpc_call_with_timeout(
    req: &CudaRpcReq,
    timeout: Option<Duration>,
) -> Result<CudaRpcResp, CuResult> {
    let transport = active_transport()?;
    let mut w = BinWriter::with_capacity(64);
    req.encode(&mut w).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let (_, resp_bytes) = transport
        .call_sync_on_queue_with_timeout(0, req.opcode(), 0, 0, w.as_slice(), timeout)
        .map_err(|_| CUDA_ERROR_NO_DEVICE)?;
    let mut r = BinReader::new(&resp_bytes);
    CudaRpcResp::decode(&mut r).map_err(|_| CUDA_ERROR_INVALID_VALUE)
}

#[inline]
fn handle_from_id(id: u64) -> *mut c_void {
    id as usize as *mut c_void
}

#[inline]
fn id_from_handle(ptr: *mut c_void) -> u64 {
    ptr as usize as u64
}

// ---------------------------------------------------------------------------
// Module Binary Length Parsing (ELF64 cubin, CUDA Fatbin, PTX)
// ---------------------------------------------------------------------------

/// Computes the exact byte length of a little-endian ELF64 cubin from its in-memory pointer.
///
/// # Safety
/// `ptr` must point to a valid ELF64 cubin image whose headers and section/program tables
/// reside within readable memory.
pub(crate) unsafe fn parse_elf64_cubin_len_from_ptr(ptr: *const u8) -> Option<usize> {
    // SAFETY: Caller supplies a valid ELF64 cubin beginning with at least the 64-byte header.
    let ehdr = unsafe { std::slice::from_raw_parts(ptr, 64) };
    if &ehdr[0..4] != b"\x7fELF" || ehdr[4] != 2 || ehdr[5] != 1 {
        return None;
    }
    let e_phoff = u64::from_le_bytes(ehdr[32..40].try_into().ok()?);
    let e_shoff = u64::from_le_bytes(ehdr[40..48].try_into().ok()?);
    let e_phentsize = u16::from_le_bytes(ehdr[54..56].try_into().ok()?) as u64;
    let e_phnum = u16::from_le_bytes(ehdr[56..58].try_into().ok()?) as u64;
    let e_shentsize = u16::from_le_bytes(ehdr[58..60].try_into().ok()?) as u64;
    let e_shnum = u16::from_le_bytes(ehdr[60..62].try_into().ok()?) as u64;

    let mut max_end: u64 = 64;
    if e_phoff > 0 && e_phnum > 0 && e_phentsize >= 56 && e_phnum <= 4096 {
        let ph_table_end = e_phoff.checked_add(e_phnum.checked_mul(e_phentsize)?)?;
        if ph_table_end > MAX_MODULE_IMAGE_BYTES as u64 {
            return None;
        }
        max_end = max_end.max(ph_table_end);
        for i in 0..e_phnum {
            let off = e_phoff.checked_add(i.checked_mul(e_phentsize)?)? as usize;
            // SAFETY: Valid ELF program header table entry inside the cubin image.
            let ph = unsafe { std::slice::from_raw_parts(ptr.add(off), 56) };
            let p_offset = u64::from_le_bytes(ph[8..16].try_into().ok()?);
            let p_filesz = u64::from_le_bytes(ph[32..40].try_into().ok()?);
            let seg_end = p_offset.checked_add(p_filesz)?;
            if seg_end <= MAX_MODULE_IMAGE_BYTES as u64 {
                max_end = max_end.max(seg_end);
            }
        }
    }
    if e_shoff > 0 && e_shnum > 0 && e_shentsize >= 64 && e_shnum <= 65_535 {
        let sh_table_end = e_shoff.checked_add(e_shnum.checked_mul(e_shentsize)?)?;
        if sh_table_end > MAX_MODULE_IMAGE_BYTES as u64 {
            return None;
        }
        max_end = max_end.max(sh_table_end);
        for i in 0..e_shnum {
            let off = e_shoff.checked_add(i.checked_mul(e_shentsize)?)? as usize;
            // SAFETY: Valid ELF section header table entry inside the cubin image.
            let sh = unsafe { std::slice::from_raw_parts(ptr.add(off), 64) };
            let sh_type = u32::from_le_bytes(sh[4..8].try_into().ok()?);
            let sh_offset = u64::from_le_bytes(sh[24..32].try_into().ok()?);
            let sh_size = u64::from_le_bytes(sh[32..40].try_into().ok()?);
            // Skip `SHT_NOBITS` (8), which occupies no bytes in the file image.
            if sh_type != 8 {
                let sec_end = sh_offset.checked_add(sh_size)?;
                if sec_end <= MAX_MODULE_IMAGE_BYTES as u64 {
                    max_end = max_end.max(sec_end);
                }
            }
        }
    }
    usize::try_from(max_end)
        .ok()
        .filter(|len| (64..=MAX_MODULE_IMAGE_BYTES).contains(len))
}

/// Computes the exact byte length of a raw CUDA fatbin (`0xBA55ED50` / `0x1EE55A01`) from its
/// 16-byte header (`headerSize` at `+6`, `fatSize` at `+8`).
pub(crate) fn parse_fatbin_header_len(header: &[u8]) -> Option<usize> {
    if header.len() < 16 {
        return None;
    }
    let magic = u32::from_le_bytes(header[0..4].try_into().ok()?);
    if magic != FATBIN_MAGIC_MODERN && magic != FATBIN_MAGIC_LEGACY {
        return None;
    }
    let header_size = u16::from_le_bytes(header[6..8].try_into().ok()?) as u64;
    let fat_size = u64::from_le_bytes(header[8..16].try_into().ok()?);
    if header_size < 16 {
        return None;
    }
    let total = header_size.checked_add(fat_size)?;
    usize::try_from(total)
        .ok()
        .filter(|len| (16..=MAX_MODULE_IMAGE_BYTES).contains(len))
}

/// Extracts a complete module payload (ELF64 cubin, CUDA fatbin / wrapper, or NUL-terminated PTX)
/// from an unsized guest pointer.
///
/// # Safety
/// `image` must point to a valid cubin, fatbin, fatbin wrapper, or NUL-terminated PTX string.
unsafe fn extract_module_image(image: *const c_void, depth: u8) -> Result<Vec<u8>, CuResult> {
    if image.is_null() || depth > 2 {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    let base = image.cast::<u8>();
    // SAFETY: Any valid cubin/fatbin/PTX buffer has at least 4 readable magic bytes.
    let magic_bytes = unsafe { std::slice::from_raw_parts(base, 4) };
    let magic = u32::from_le_bytes([
        magic_bytes[0],
        magic_bytes[1],
        magic_bytes[2],
        magic_bytes[3],
    ]);

    if magic_bytes == b"\x7fELF" {
        // SAFETY: ELF64 cubin header verified by magic.
        let len = unsafe { parse_elf64_cubin_len_from_ptr(base) }
            .ok_or(CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `len` bounded by parsed ELF64 headers and `MAX_MODULE_IMAGE_BYTES`.
        return Ok(unsafe { std::slice::from_raw_parts(base, len) }.to_vec());
    }

    if magic == FATBIN_WRAPPER_MAGIC {
        // `__fatBinC_Wrapper_t`: `{ u32 magic; u32 version; const void* data; void* filename_or_fatbins; }`.
        // SAFETY: Wrapper struct has `data` pointer at byte offset 8.
        let data_ptr = unsafe { std::ptr::read_unaligned(base.add(8).cast::<*const c_void>()) };
        return unsafe { extract_module_image(data_ptr, depth + 1) };
    }

    if magic == FATBIN_MAGIC_MODERN || magic == FATBIN_MAGIC_LEGACY {
        // SAFETY: Fatbin header is at least 16 bytes.
        let hdr = unsafe { std::slice::from_raw_parts(base, 16) };
        let len = parse_fatbin_header_len(hdr).ok_or(CUDA_ERROR_INVALID_VALUE)?;
        // SAFETY: `len` = `headerSize + fatSize` bounded by `MAX_MODULE_IMAGE_BYTES`.
        return Ok(unsafe { std::slice::from_raw_parts(base, len) }.to_vec());
    }

    // Fallback: NUL-terminated PTX source string.
    // SAFETY: Caller supplies a NUL-terminated PTX C-string.
    let cstr = unsafe { CStr::from_ptr(image.cast::<c_char>()) };
    let bytes = cstr.to_bytes_with_nul();
    if bytes.len() > MAX_MODULE_IMAGE_BYTES {
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    Ok(bytes.to_vec())
}

// ---------------------------------------------------------------------------
// Initialization, Driver Version & Error Strings
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn cuInit(flags: c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || ensure_connected_and_init(flags))
}

#[no_mangle]
pub unsafe extern "system" fn cuDriverGetVersion(driver_version: *mut c_int) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if driver_version.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // SAFETY: `driver_version` checked non-null above.
        unsafe {
            *driver_version = HELIOS_CUDA_DRIVER_VERSION;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuGetErrorName(error: CuResult, p_str: *mut *const c_char) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if p_str.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let s = match error {
            CUDA_SUCCESS => c"CUDA_SUCCESS",
            CUDA_ERROR_INVALID_VALUE => c"CUDA_ERROR_INVALID_VALUE",
            CUDA_ERROR_OUT_OF_MEMORY => c"CUDA_ERROR_OUT_OF_MEMORY",
            CUDA_ERROR_NOT_INITIALIZED => c"CUDA_ERROR_NOT_INITIALIZED",
            CUDA_ERROR_NO_DEVICE => c"CUDA_ERROR_NO_DEVICE",
            CUDA_ERROR_INVALID_HANDLE => c"CUDA_ERROR_INVALID_HANDLE",
            CUDA_ERROR_NOT_FOUND => c"CUDA_ERROR_NOT_FOUND",
            CUDA_ERROR_NOT_READY => c"CUDA_ERROR_NOT_READY",
            CUDA_ERROR_NOT_SUPPORTED => c"CUDA_ERROR_NOT_SUPPORTED",
            _ => c"CUDA_ERROR_UNKNOWN",
        };
        // SAFETY: `p_str` checked non-null above; `s` has `'static` lifetime.
        unsafe {
            *p_str = s.as_ptr();
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuGetErrorString(
    error: CuResult,
    p_str: *mut *const c_char,
) -> CuResult {
    // SAFETY: Identical static NUL-terminated error strings.
    unsafe { cuGetErrorName(error, p_str) }
}

// ---------------------------------------------------------------------------
// Device Enumeration & Properties
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetCount(count: *mut c_int) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if count.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetCount) {
            Ok(CudaRpcResp::I32 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `count` checked non-null above.
                    unsafe {
                        *count = value;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGet(device: *mut CuDevice, ordinal: c_int) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if device.is_null() || ordinal < 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack variable.
        let rc = unsafe { cuDeviceGetCount(&mut count) };
        if rc != CUDA_SUCCESS {
            return rc;
        }
        if ordinal >= count {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // SAFETY: `device` checked non-null above.
        unsafe {
            *device = ordinal;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetName(
    name: *mut c_char,
    len: c_int,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if name.is_null() || len <= 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetName { ordinal: dev }) {
            Ok(CudaRpcResp::Name {
                cu_result,
                name: dev_name,
            }) => {
                if cu_result == CUDA_SUCCESS {
                    let bytes = dev_name.as_bytes();
                    let copy_len = bytes.len().min((len as usize).saturating_sub(1));
                    // SAFETY: Caller supplies writable buffer `name` of at least `len` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr().cast::<c_char>(),
                            name,
                            copy_len,
                        );
                        *name.add(copy_len) = 0;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetUuid(uuid: *mut [u8; 16], dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if uuid.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetUuid { ordinal: dev }) {
            Ok(CudaRpcResp::Data { cu_result, data }) => {
                if cu_result == CUDA_SUCCESS {
                    if data.len() < 16 {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    let mut out = [0u8; 16];
                    out.copy_from_slice(&data[..16]);
                    // SAFETY: `uuid` checked non-null above.
                    unsafe {
                        *uuid = out;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetUuid_v2(uuid: *mut [u8; 16], dev: CuDevice) -> CuResult {
    // SAFETY: Identical 16-byte `CUuuid` layout.
    unsafe { cuDeviceGetUuid(uuid, dev) }
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetPCIBusId(
    pci_bus_id: *mut c_char,
    len: c_int,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if pci_bus_id.is_null() || len <= 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetPciBusId { ordinal: dev }) {
            Ok(CudaRpcResp::Name {
                cu_result,
                name: bus_id,
            }) => {
                if cu_result == CUDA_SUCCESS {
                    let bytes = bus_id.as_bytes();
                    let copy_len = bytes.len().min((len as usize).saturating_sub(1));
                    // SAFETY: Caller supplies writable buffer `pci_bus_id` of at least `len` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr().cast::<c_char>(),
                            pci_bus_id,
                            copy_len,
                        );
                        *pci_bus_id.add(copy_len) = 0;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceComputeCapability(
    major: *mut c_int,
    minor: *mut c_int,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if major.is_null() || minor.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let mut maj: c_int = 0;
        let mut min: c_int = 0;
        // SAFETY: Valid stack pointers passed to `cuDeviceGetAttribute`.
        let rc1 = unsafe {
            cuDeviceGetAttribute(&mut maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev)
        };
        if rc1 != CUDA_SUCCESS {
            return rc1;
        }
        let rc2 = unsafe {
            cuDeviceGetAttribute(&mut min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev)
        };
        if rc2 != CUDA_SUCCESS {
            return rc2;
        }
        // SAFETY: Both pointers checked non-null above.
        unsafe {
            *major = maj;
            *minor = min;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if bytes.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceTotalMem { ordinal: dev }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `bytes` checked non-null above.
                    unsafe {
                        *bytes = value.min(usize::MAX as u64) as usize;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceTotalMem(bytes: *mut c_uint, dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if bytes.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let mut v2_bytes: usize = 0;
        // SAFETY: Valid stack pointer.
        let rc = unsafe { cuDeviceTotalMem_v2(&mut v2_bytes, dev) };
        if rc == CUDA_SUCCESS {
            // SAFETY: `bytes` checked non-null above.
            unsafe {
                *bytes = v2_bytes.min(c_uint::MAX as usize) as c_uint;
            }
        }
        rc
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetAttribute(
    pi: *mut c_int,
    attrib: c_int,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if pi.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceGetAttribute {
            ordinal: dev,
            attribute: attrib,
        }) {
            Ok(CudaRpcResp::I32 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `pi` checked non-null above.
                    unsafe {
                        *pi = value;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

// ---------------------------------------------------------------------------
// Context Lifecycle & Primary Contexts
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn cuCtxCreate_v2(
    pctx: *mut CuContext,
    flags: c_uint,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::CtxCreate {
            ordinal: dev,
            flags,
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    if let Some(ref mut st) = *state_lock().lock() {
                        st.ctx_ordinals.insert(value, dev);
                        st.default_ctx = value;
                    }
                    THREAD_CTX.with(|s| {
                        let mut tls = s.borrow_mut();
                        tls.stack.push(value);
                        tls.explicitly_unbound = false;
                    });
                    // SAFETY: `pctx` checked non-null above.
                    unsafe {
                        *pctx = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxCreate(
    pctx: *mut CuContext,
    flags: c_uint,
    dev: CuDevice,
) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuCtxCreate_v2(pctx, flags, dev) }
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxDestroy_v2(ctx: CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let ctx_id = id_from_handle(ctx);
        if ctx_id == 0 {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        let rc = match rpc_call(&CudaRpcReq::CtxDestroy { ctx_id }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        };
        if let Some(ref mut st) = *state_lock().lock() {
            st.ctx_ordinals.remove(&ctx_id);
            if st.default_ctx == ctx_id {
                st.default_ctx = st.ctx_ordinals.keys().next().copied().unwrap_or(0);
            }
        }
        THREAD_CTX.with(|s| s.borrow_mut().stack.retain(|&id| id != ctx_id));
        rc
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxDestroy(ctx: CuContext) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuCtxDestroy_v2(ctx) }
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxSetCurrent(ctx: CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let ctx_id = id_from_handle(ctx);
        THREAD_CTX.with(|s| {
            let mut tls = s.borrow_mut();
            if ctx_id == 0 {
                tls.stack.pop();
                tls.explicitly_unbound = tls.stack.is_empty();
            } else {
                tls.explicitly_unbound = false;
                if let Some(top) = tls.stack.last_mut() {
                    *top = ctx_id;
                } else {
                    tls.stack.push(ctx_id);
                }
            }
        });
        if ctx_id != 0 {
            if let Some(ref mut st) = *state_lock().lock() {
                st.default_ctx = ctx_id;
            }
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxGetCurrent(pctx: *mut CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // Per CUDA spec, `cuCtxGetCurrent` reports ONLY the calling thread's current context
        // (returning NULL when unbound via `cuCtxSetCurrent(NULL)` or on a thread with no context).
        let id = THREAD_CTX.with(|s| s.borrow().stack.last().copied().unwrap_or(0));
        // SAFETY: `pctx` checked non-null above.
        unsafe {
            *pctx = handle_from_id(id);
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxPushCurrent_v2(ctx: CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let ctx_id = id_from_handle(ctx);
        if ctx_id == 0 {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        THREAD_CTX.with(|s| {
            let mut tls = s.borrow_mut();
            tls.stack.push(ctx_id);
            tls.explicitly_unbound = false;
        });
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxPushCurrent(ctx: CuContext) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuCtxPushCurrent_v2(ctx) }
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxPopCurrent_v2(pctx: *mut CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let popped = THREAD_CTX.with(|s| {
            let mut tls = s.borrow_mut();
            let v = tls.stack.pop().unwrap_or(0);
            if tls.stack.is_empty() {
                tls.explicitly_unbound = true;
            }
            v
        });
        if !pctx.is_null() {
            // SAFETY: `pctx` checked non-null above.
            unsafe {
                *pctx = handle_from_id(popped);
            }
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxPopCurrent(pctx: *mut CuContext) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuCtxPopCurrent_v2(pctx) }
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxGetDevice(device: *mut CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        if device.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        let guard = state_lock().lock();
        let ord = guard
            .as_ref()
            .and_then(|st| st.ctx_ordinals.get(&ctx_id).copied())
            .unwrap_or(0);
        // SAFETY: `device` checked non-null above.
        unsafe {
            *device = ord;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxGetApiVersion(
    ctx: CuContext,
    version: *mut c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if version.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let ctx_id = id_from_handle(ctx);
        if ctx_id == 0 && current_ctx_id().is_err() {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        // SAFETY: `version` checked non-null above.
        unsafe {
            *version = HELIOS_CUDA_CTX_API_VERSION;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxGetLimit(pvalue: *mut usize, limit: c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if pvalue.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::CtxGetLimit { ctx_id, limit }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `pvalue` checked non-null above.
                    unsafe {
                        *pvalue = value.min(usize::MAX as u64) as usize;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxSetLimit(limit: c_uint, value: usize) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::CtxSetLimit {
            ctx_id,
            limit,
            value: value as u64,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxGetStreamPriorityRange(
    least_priority: *mut c_int,
    greatest_priority: *mut c_int,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::CtxGetStreamPriorityRange { ctx_id }) {
            Ok(CudaRpcResp::I32Pair { cu_result, a, b }) => {
                if cu_result == CUDA_SUCCESS {
                    if !least_priority.is_null() {
                        // SAFETY: `least_priority` checked non-null above.
                        unsafe {
                            *least_priority = a;
                        }
                    }
                    if !greatest_priority.is_null() {
                        // SAFETY: `greatest_priority` checked non-null above.
                        unsafe {
                            *greatest_priority = b;
                        }
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxSynchronize() -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // Long-running GPU kernels may exceed 10s; wait with heartbeat monitoring instead of a
        // hardcoded 10s RPC timeout.
        match rpc_call_with_timeout(&CudaRpcReq::CtxSynchronize { ctx_id }, None) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxRetain(
    pctx: *mut CuContext,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // Single-flight lock eliminates TOCTOU duplicate context creation under concurrent calls.
        let _sf = primary_ctx_lock().lock();
        let flags = {
            let mut guard = state_lock().lock();
            let Some(ref mut st) = *guard else {
                return CUDA_ERROR_NOT_INITIALIZED;
            };
            if let Some((ctx_id, refcnt)) = st.primary_ctxs.get_mut(&dev) {
                *refcnt = refcnt.saturating_add(1);
                let cid = *ctx_id;
                // SAFETY: `pctx` checked non-null above.
                unsafe {
                    *pctx = handle_from_id(cid);
                }
                return CUDA_SUCCESS;
            }
            st.primary_ctx_flags.get(&dev).copied().unwrap_or(0)
        };
        match rpc_call(&CudaRpcReq::CtxCreate {
            ordinal: dev,
            flags,
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    if let Some(ref mut st) = *state_lock().lock() {
                        st.ctx_ordinals.insert(value, dev);
                        st.primary_ctxs.insert(dev, (value, 1));
                        if st.default_ctx == 0 {
                            st.default_ctx = value;
                        }
                    }
                    // SAFETY: `pctx` checked non-null above.
                    unsafe {
                        *pctx = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxRelease_v2(dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let _sf = primary_ctx_lock().lock();
        let destroy_id = {
            let mut guard = state_lock().lock();
            let Some(ref mut st) = *guard else {
                return CUDA_ERROR_NOT_INITIALIZED;
            };
            if let Some((ctx_id, refcnt)) = st.primary_ctxs.get_mut(&dev) {
                *refcnt = refcnt.saturating_sub(1);
                if *refcnt == 0 {
                    let cid = *ctx_id;
                    st.primary_ctxs.remove(&dev);
                    Some(cid)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(cid) = destroy_id {
            // SAFETY: Valid internal context handle created in `cuDevicePrimaryCtxRetain`.
            return unsafe { cuCtxDestroy_v2(handle_from_id(cid)) };
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxRelease(dev: CuDevice) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuDevicePrimaryCtxRelease_v2(dev) }
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxGetState(
    dev: CuDevice,
    flags: *mut c_uint,
    active: *mut c_int,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if flags.is_null() || active.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let guard = state_lock().lock();
        let Some(ref st) = *guard else {
            return CUDA_ERROR_NOT_INITIALIZED;
        };
        let fl = st.primary_ctx_flags.get(&dev).copied().unwrap_or(0);
        let is_active = i32::from(st.primary_ctxs.contains_key(&dev));
        // SAFETY: Both pointers checked non-null above.
        unsafe {
            *flags = fl;
            *active = is_active;
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxSetFlags_v2(
    dev: CuDevice,
    flags: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let _sf = primary_ctx_lock().lock();
        let mut guard = state_lock().lock();
        let Some(ref mut st) = *guard else {
            return CUDA_ERROR_NOT_INITIALIZED;
        };
        st.primary_ctx_flags.insert(dev, flags);
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxSetFlags(dev: CuDevice, flags: c_uint) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuDevicePrimaryCtxSetFlags_v2(dev, flags) }
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxReset_v2(dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let _sf = primary_ctx_lock().lock();
        let destroy_id = {
            let mut guard = state_lock().lock();
            let Some(ref mut st) = *guard else {
                return CUDA_ERROR_NOT_INITIALIZED;
            };
            st.primary_ctx_flags.remove(&dev);
            st.primary_ctxs.remove(&dev).map(|(cid, _)| cid)
        };
        if let Some(cid) = destroy_id {
            // SAFETY: Valid internal context handle created in `cuDevicePrimaryCtxRetain`.
            return unsafe { cuCtxDestroy_v2(handle_from_id(cid)) };
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuDevicePrimaryCtxReset(dev: CuDevice) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuDevicePrimaryCtxReset_v2(dev) }
}

// ---------------------------------------------------------------------------
// Device & Host Memory Allocation, Transfers & MemInfo
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn cuMemAlloc_v2(dptr: *mut CuDevicePtr, byte_size: usize) -> CuResult {
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || {
        if dptr.is_null() || byte_size == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemAlloc {
            ctx_id,
            byte_size: byte_size as u64,
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `dptr` checked non-null above.
                    unsafe {
                        *dptr = value;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemAlloc(
    dptr: *mut CuDevicePtrV1,
    byte_size: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || {
        if dptr.is_null() || byte_size == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let mut ptr64: CuDevicePtr = 0;
        // SAFETY: Valid stack pointer.
        let rc = unsafe { cuMemAlloc_v2(&mut ptr64, byte_size as usize) };
        if rc == CUDA_SUCCESS {
            // SAFETY: `dptr` checked non-null above.
            unsafe {
                *dptr = ptr64 as CuDevicePtrV1;
            }
        }
        rc
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemFree_v2(dptr: CuDevicePtr) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        if dptr == 0 {
            return CUDA_SUCCESS;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemFree { ctx_id, dptr }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemFree(dptr: CuDevicePtrV1) -> CuResult {
    // SAFETY: Widens 32-bit v1 device pointer to 64-bit.
    unsafe { cuMemFree_v2(dptr as CuDevicePtr) }
}

fn alloc_host_pinned(pp: *mut *mut c_void, byte_size: usize) -> CuResult {
    if pp.is_null() {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let alloc_len = byte_size.max(1);
    let Ok(layout) = Layout::from_size_align(alloc_len, 64) else {
        return CUDA_ERROR_OUT_OF_MEMORY;
    };
    // SAFETY: `layout` has non-zero size and power-of-two alignment 64.
    let ptr = unsafe { alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if let Some(ref mut st) = *state_lock().lock() {
        st.host_allocs.insert(ptr as usize, layout);
    } else {
        // SAFETY: `ptr` was just allocated with `layout`.
        unsafe {
            alloc::dealloc(ptr, layout);
        }
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    // SAFETY: `pp` checked non-null above.
    unsafe {
        *pp = ptr.cast::<c_void>();
    }
    CUDA_SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemAllocHost_v2(
    pp: *mut *mut c_void,
    byte_size: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || alloc_host_pinned(pp, byte_size))
}

#[no_mangle]
pub unsafe extern "system" fn cuMemAllocHost(
    pp: *mut *mut c_void,
    byte_size: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || {
        alloc_host_pinned(pp, byte_size as usize)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemHostAlloc(
    pp: *mut *mut c_void,
    byte_size: usize,
    _flags: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || alloc_host_pinned(pp, byte_size))
}

#[no_mangle]
pub unsafe extern "system" fn cuMemFreeHost(p: *mut c_void) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if p.is_null() {
            return CUDA_SUCCESS;
        }
        let layout = {
            let mut guard = state_lock().lock();
            let Some(ref mut st) = *guard else {
                return CUDA_ERROR_NOT_INITIALIZED;
            };
            st.host_allocs.remove(&(p as usize))
        };
        let Some(layout) = layout else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        // SAFETY: `p` and `layout` came directly from `alloc_host_pinned`.
        unsafe {
            alloc::dealloc(p.cast::<u8>(), layout);
        }
        CUDA_SUCCESS
    })
}

fn memcpy_htod_impl(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
    stream_id: Option<u64>,
) -> CuResult {
    if byte_count == 0 {
        return CUDA_SUCCESS;
    }
    if dst_device == 0 || src_host.is_null() {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let Ok(ctx_id) = current_ctx_id() else {
        return CUDA_ERROR_INVALID_HANDLE;
    };
    let Ok(transport) = active_transport() else {
        return CUDA_ERROR_NOT_INITIALIZED;
    };
    let max_chunk = max_transfer_chunk(&transport);
    // SAFETY: Caller supplies readable `src_host` of `byte_count` bytes.
    let full = unsafe { std::slice::from_raw_parts(src_host.cast::<u8>(), byte_count) };
    let mut offset = 0usize;
    while offset < byte_count {
        let chunk = (byte_count - offset).min(max_chunk);
        let data = full[offset..offset + chunk].to_vec();
        let req = match stream_id {
            Some(sid) => CudaRpcReq::MemcpyHtoDAsync {
                ctx_id,
                dst_dptr: dst_device.wrapping_add(offset as u64),
                stream_id: sid,
                data,
            },
            None => CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_dptr: dst_device.wrapping_add(offset as u64),
                data,
            },
        };
        match rpc_call(&req) {
            Ok(CudaRpcResp::Status { cu_result }) if cu_result == CUDA_SUCCESS => {}
            Ok(CudaRpcResp::Status { cu_result }) => return cu_result,
            Ok(_) => return CUDA_ERROR_INVALID_VALUE,
            Err(rc) => return rc,
        }
        offset += chunk;
    }
    CUDA_SUCCESS
}

fn memcpy_dtoh_impl(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
    stream_id: Option<u64>,
) -> CuResult {
    if byte_count == 0 {
        return CUDA_SUCCESS;
    }
    if dst_host.is_null() || src_device == 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let Ok(ctx_id) = current_ctx_id() else {
        return CUDA_ERROR_INVALID_HANDLE;
    };
    let Ok(transport) = active_transport() else {
        return CUDA_ERROR_NOT_INITIALIZED;
    };
    let max_chunk = max_transfer_chunk(&transport);
    // SAFETY: Caller supplies writable `dst_host` of `byte_count` bytes.
    let full = unsafe { std::slice::from_raw_parts_mut(dst_host.cast::<u8>(), byte_count) };
    let mut offset = 0usize;
    while offset < byte_count {
        let chunk = (byte_count - offset).min(max_chunk);
        let req = match stream_id {
            Some(sid) => CudaRpcReq::MemcpyDtoHAsync {
                ctx_id,
                src_dptr: src_device.wrapping_add(offset as u64),
                stream_id: sid,
                byte_size: chunk as u64,
            },
            None => CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_dptr: src_device.wrapping_add(offset as u64),
                byte_size: chunk as u64,
            },
        };
        match rpc_call(&req) {
            Ok(CudaRpcResp::Data { cu_result, data }) => {
                if cu_result != CUDA_SUCCESS {
                    return cu_result;
                }
                if data.len() != chunk {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                full[offset..offset + chunk].copy_from_slice(&data);
            }
            Ok(CudaRpcResp::Status { cu_result }) => return cu_result,
            Ok(_) => return CUDA_ERROR_INVALID_VALUE,
            Err(rc) => return rc,
        }
        offset += chunk;
    }
    CUDA_SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyHtoD_v2(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_htod_impl(dst_device, src_host, byte_count, None)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyHtoD(
    dst_device: CuDevicePtrV1,
    src_host: *const c_void,
    byte_count: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_htod_impl(dst_device as CuDevicePtr, src_host, byte_count as usize, None)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyHtoDAsync_v2(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_htod_impl(
            dst_device,
            src_host,
            byte_count,
            Some(id_from_handle(h_stream)),
        )
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyHtoDAsync(
    dst_device: CuDevicePtrV1,
    src_host: *const c_void,
    byte_count: c_uint,
    h_stream: CuStream,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_htod_impl(
            dst_device as CuDevicePtr,
            src_host,
            byte_count as usize,
            Some(id_from_handle(h_stream)),
        )
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoH_v2(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_dtoh_impl(dst_host, src_device, byte_count, None)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoH(
    dst_host: *mut c_void,
    src_device: CuDevicePtrV1,
    byte_count: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_dtoh_impl(dst_host, src_device as CuDevicePtr, byte_count as usize, None)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoHAsync_v2(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_dtoh_impl(
            dst_host,
            src_device,
            byte_count,
            Some(id_from_handle(h_stream)),
        )
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoHAsync(
    dst_host: *mut c_void,
    src_device: CuDevicePtrV1,
    byte_count: c_uint,
    h_stream: CuStream,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        memcpy_dtoh_impl(
            dst_host,
            src_device as CuDevicePtr,
            byte_count as usize,
            Some(id_from_handle(h_stream)),
        )
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoD_v2(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemcpyDtoD {
            ctx_id,
            dst_dptr: dst_device,
            src_dptr: src_device,
            byte_size: byte_count as u64,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoD(
    dst_device: CuDevicePtrV1,
    src_device: CuDevicePtrV1,
    byte_count: c_uint,
) -> CuResult {
    // SAFETY: Widens 32-bit v1 args.
    unsafe { cuMemcpyDtoD_v2(dst_device as CuDevicePtr, src_device as CuDevicePtr, byte_count as usize) }
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoDAsync_v2(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
    h_stream: CuStream,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemcpyDtoDAsync {
            ctx_id,
            dst_dptr: dst_device,
            src_dptr: src_device,
            stream_id: id_from_handle(h_stream),
            byte_size: byte_count as u64,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoDAsync(
    dst_device: CuDevicePtrV1,
    src_device: CuDevicePtrV1,
    byte_count: c_uint,
    h_stream: CuStream,
) -> CuResult {
    // SAFETY: Widens 32-bit v1 args.
    unsafe {
        cuMemcpyDtoDAsync_v2(
            dst_device as CuDevicePtr,
            src_device as CuDevicePtr,
            byte_count as usize,
            h_stream,
        )
    }
}

#[no_mangle]
pub unsafe extern "system" fn cuMemsetD8_v2(
    dst_device: CuDevicePtr,
    uc: u8,
    n: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemsetD8 {
            ctx_id,
            dst_dptr: dst_device,
            value: uc,
            count: n as u64,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemsetD8(
    dst_device: CuDevicePtrV1,
    uc: u8,
    n: c_uint,
) -> CuResult {
    // SAFETY: Widens 32-bit v1 args.
    unsafe { cuMemsetD8_v2(dst_device as CuDevicePtr, uc, n as usize) }
}

#[no_mangle]
pub unsafe extern "system" fn cuMemsetD32_v2(
    dst_device: CuDevicePtr,
    ui: c_uint,
    n: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemsetD32 {
            ctx_id,
            dst_dptr: dst_device,
            value: ui,
            count: n as u64,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemsetD32(
    dst_device: CuDevicePtrV1,
    ui: c_uint,
    n: c_uint,
) -> CuResult {
    // SAFETY: Widens 32-bit v1 args.
    unsafe { cuMemsetD32_v2(dst_device as CuDevicePtr, ui, n as usize) }
}

#[no_mangle]
pub unsafe extern "system" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::MemGetInfo { ctx_id }) {
            Ok(CudaRpcResp::MemInfo {
                cu_result,
                free_bytes,
                total_bytes,
            }) => {
                if cu_result == CUDA_SUCCESS {
                    if !free.is_null() {
                        // SAFETY: `free` checked non-null above.
                        unsafe {
                            *free = free_bytes.min(usize::MAX as u64) as usize;
                        }
                    }
                    if !total.is_null() {
                        // SAFETY: `total` checked non-null above.
                        unsafe {
                            *total = total_bytes.min(usize::MAX as u64) as usize;
                        }
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemGetInfo(free: *mut c_uint, total: *mut c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let mut f: usize = 0;
        let mut t: usize = 0;
        // SAFETY: Valid stack pointers.
        let rc = unsafe { cuMemGetInfo_v2(&mut f, &mut t) };
        if rc == CUDA_SUCCESS {
            if !free.is_null() {
                // SAFETY: `free` checked non-null above.
                unsafe {
                    *free = f.min(c_uint::MAX as usize) as c_uint;
                }
            }
            if !total.is_null() {
                // SAFETY: `total` checked non-null above.
                unsafe {
                    *total = t.min(c_uint::MAX as usize) as c_uint;
                }
            }
        }
        rc
    })
}

// ---------------------------------------------------------------------------
// Modules, Kernels, Streams & Events
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "system" fn cuModuleLoadData(
    module: *mut CuModule,
    image: *const c_void,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if module.is_null() || image.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // SAFETY: Caller supplies a valid ELF64 cubin, CUDA fatbin, fatbin wrapper, or PTX C-string.
        let bytes = match unsafe { extract_module_image(image, 0) } {
            Ok(b) => b,
            Err(rc) => return rc,
        };
        match rpc_call(&CudaRpcReq::ModuleLoadData {
            ctx_id,
            image: bytes,
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `module` checked non-null above.
                    unsafe {
                        *module = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleLoadDataEx(
    module: *mut CuModule,
    image: *const c_void,
    _num_options: c_uint,
    _options: *mut c_int,
    _option_values: *mut *mut c_void,
) -> CuResult {
    // SAFETY: Delegates directly to `cuModuleLoadData` (JIT options optional).
    unsafe { cuModuleLoadData(module, image) }
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleLoadFatBinary(
    module: *mut CuModule,
    fat_cubin: *const c_void,
) -> CuResult {
    // SAFETY: `extract_module_image` parses both `__fatBinC_Wrapper_t` and raw fatbin headers.
    unsafe { cuModuleLoadData(module, fat_cubin) }
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleUnload(hmod: CuModule) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        let mod_id = id_from_handle(hmod);
        let rc = match rpc_call(&CudaRpcReq::ModuleUnload {
            ctx_id,
            module_id: mod_id,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        };
        if let Some(ref mut st) = *state_lock().lock() {
            if let Some(fids) = st.module_funcs.remove(&mod_id) {
                for fid in fids {
                    st.func_params.remove(&fid);
                }
            }
        }
        rc
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleGetFunction(
    hfunc: *mut CuFunction,
    hmod: CuModule,
    name: *const c_char,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if hfunc.is_null() || name.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // SAFETY: `name` is a NUL-terminated C string per CUDA spec.
        let Ok(fn_name) = unsafe { CStr::from_ptr(name) }.to_str() else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        let mod_id = id_from_handle(hmod);
        match rpc_call(&CudaRpcReq::ModuleGetFunction {
            ctx_id,
            module_id: mod_id,
            name: fn_name.to_owned(),
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // Query parameter byte offsets/sizes (`cuFuncGetParamInfo` on host) so
                    // `cuLaunchKernel` copies exact parameter widths without over-reading!
                    if let Ok(CudaRpcResp::ParamInfo {
                        cu_result: CUDA_SUCCESS,
                        offsets,
                        sizes,
                    }) = rpc_call(&CudaRpcReq::FuncGetParamInfo {
                        ctx_id,
                        func_id: value,
                    }) {
                        let layout: Vec<(u32, u32)> =
                            offsets.into_iter().zip(sizes).collect();
                        if let Some(ref mut st) = *state_lock().lock() {
                            st.func_params.insert(value, layout);
                            st.module_funcs.entry(mod_id).or_default().push(value);
                        }
                    }
                    // SAFETY: `hfunc` checked non-null above.
                    unsafe {
                        *hfunc = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

/// Parses `cuLaunchKernel`'s `extra` array (`CU_LAUNCH_PARAM_BUFFER_POINTER` /
/// `CU_LAUNCH_PARAM_BUFFER_SIZE` / `CU_LAUNCH_PARAM_END`) into an owned byte buffer.
///
/// # Safety
/// `extra` must be null or a valid `CU_LAUNCH_PARAM_END`-terminated key/value pointer array.
unsafe fn parse_launch_extra(extra: *mut *mut c_void) -> Result<Vec<u8>, CuResult> {
    if extra.is_null() {
        return Ok(Vec::new());
    }
    let mut buf_ptr: *const u8 = std::ptr::null();
    let mut buf_size: Option<usize> = None;
    let mut idx = 0usize;
    while idx < 32 {
        // SAFETY: Caller provides valid `CU_LAUNCH_PARAM_END`-terminated `extra` array.
        let key = unsafe { *extra.add(idx) } as usize;
        if key == CU_LAUNCH_PARAM_END {
            break;
        }
        let val = unsafe { *extra.add(idx + 1) };
        match key {
            CU_LAUNCH_PARAM_BUFFER_POINTER => {
                buf_ptr = val.cast::<u8>();
            }
            CU_LAUNCH_PARAM_BUFFER_SIZE => {
                if val.is_null() {
                    return Err(CUDA_ERROR_INVALID_VALUE);
                }
                // SAFETY: `CU_LAUNCH_PARAM_BUFFER_SIZE` value is `*mut usize`.
                buf_size = Some(unsafe { *val.cast::<usize>() });
            }
            _ => return Err(CUDA_ERROR_INVALID_VALUE),
        }
        idx += 2;
    }
    match (buf_ptr.is_null(), buf_size) {
        (false, Some(sz)) => {
            if sz > 65_536 {
                return Err(CUDA_ERROR_INVALID_VALUE);
            }
            // SAFETY: Caller supplies `sz` readable bytes at `buf_ptr`.
            Ok(unsafe { std::slice::from_raw_parts(buf_ptr, sz) }.to_vec())
        }
        (true, None) => Ok(Vec::new()),
        _ => Err(CUDA_ERROR_INVALID_VALUE),
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn cuLaunchKernel(
    f: CuFunction,
    grid_dim_x: c_uint,
    grid_dim_y: c_uint,
    grid_dim_z: c_uint,
    block_dim_x: c_uint,
    block_dim_y: c_uint,
    block_dim_z: c_uint,
    shared_mem_bytes: c_uint,
    h_stream: CuStream,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        let func_id = id_from_handle(f);
        // SAFETY: `extra` is null or a valid `CU_LAUNCH_PARAM_END`-terminated array.
        let extra_buffer = match unsafe { parse_launch_extra(extra) } {
            Ok(b) => b,
            Err(rc) => return rc,
        };
        let mut params = Vec::new();
        if extra_buffer.is_empty() && !kernel_params.is_null() {
            let cached_layout = state_lock()
                .lock()
                .as_ref()
                .and_then(|st| st.func_params.get(&func_id).cloned());
            if let Some(layout) = cached_layout {
                for (i, &(_off, sz)) in layout.iter().enumerate() {
                    // SAFETY: Caller provides `layout.len()` valid argument pointers.
                    let arg_ptr = unsafe { *kernel_params.add(i) };
                    if arg_ptr.is_null() {
                        return CUDA_ERROR_INVALID_VALUE;
                    }
                    let byte_len = (sz as usize).min(4096);
                    // SAFETY: Each parameter slot points to `byte_len` bytes per host `cuFuncGetParamInfo`.
                    let bytes = unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), byte_len) };
                    params.push(bytes.to_vec());
                }
            } else {
                // Fallback when host CUDA driver lacks `cuFuncGetParamInfo` (< CUDA 12.3):
                // pack each non-null pointer entry as an 8-byte value up to 64 args.
                for i in 0..64usize {
                    // SAFETY: Caller provides valid `kernel_params` array.
                    let arg_ptr = unsafe { *kernel_params.add(i) };
                    if arg_ptr.is_null() {
                        break;
                    }
                    // SAFETY: Fallback 8-byte scalar/pointer copy.
                    let bytes = unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), 8) };
                    params.push(bytes.to_vec());
                }
            }
        }
        match rpc_call(&CudaRpcReq::LaunchKernel {
            ctx_id,
            func_id,
            grid_dim: [grid_dim_x, grid_dim_y, grid_dim_z],
            block_dim: [block_dim_x, block_dim_y, block_dim_z],
            shared_mem_bytes,
            stream_id: id_from_handle(h_stream),
            params,
            extra_buffer,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamCreate(ph_stream: *mut CuStream, flags: c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if ph_stream.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::StreamCreate { ctx_id, flags }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `ph_stream` checked non-null above.
                    unsafe {
                        *ph_stream = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamDestroy_v2(h_stream: CuStream) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::StreamDestroy {
            ctx_id,
            stream_id: id_from_handle(h_stream),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamDestroy(h_stream: CuStream) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuStreamDestroy_v2(h_stream) }
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamSynchronize(h_stream: CuStream) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call_with_timeout(
            &CudaRpcReq::StreamSynchronize {
                ctx_id,
                stream_id: id_from_handle(h_stream),
            },
            None,
        ) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamWaitEvent(
    h_stream: CuStream,
    h_event: CuEvent,
    flags: c_uint,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::StreamWaitEvent {
            ctx_id,
            stream_id: id_from_handle(h_stream),
            event_id: id_from_handle(h_event),
            flags,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuStreamQuery(h_stream: CuStream) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::StreamQuery {
            ctx_id,
            stream_id: id_from_handle(h_stream),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventCreate(ph_event: *mut CuEvent, flags: c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if ph_event.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventCreate { ctx_id, flags }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `ph_event` checked non-null above.
                    unsafe {
                        *ph_event = handle_from_id(value);
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventDestroy_v2(h_event: CuEvent) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventDestroy {
            ctx_id,
            event_id: id_from_handle(h_event),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventDestroy(h_event: CuEvent) -> CuResult {
    // SAFETY: Identical signature between v1 and v2.
    unsafe { cuEventDestroy_v2(h_event) }
}

#[no_mangle]
pub unsafe extern "system" fn cuEventRecord(h_event: CuEvent, h_stream: CuStream) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventRecord {
            ctx_id,
            event_id: id_from_handle(h_event),
            stream_id: id_from_handle(h_stream),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventSynchronize(h_event: CuEvent) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call_with_timeout(
            &CudaRpcReq::EventSynchronize {
                ctx_id,
                event_id: id_from_handle(h_event),
            },
            None,
        ) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventQuery(h_event: CuEvent) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventQuery {
            ctx_id,
            event_id: id_from_handle(h_event),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuEventElapsedTime(
    p_milliseconds: *mut f32,
    h_start: CuEvent,
    h_end: CuEvent,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if p_milliseconds.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventElapsedTime {
            ctx_id,
            start_event_id: id_from_handle(h_start),
            end_event_id: id_from_handle(h_end),
        }) {
            Ok(CudaRpcResp::F32 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `p_milliseconds` checked non-null above.
                    unsafe {
                        *p_milliseconds = value;
                    }
                }
                cu_result
            }
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_ERROR_INVALID_VALUE,
            Err(rc) => rc,
        }
    })
}

// ---------------------------------------------------------------------------
// Dynamic Entry-Point Discovery (`cuGetProcAddress` / `cuGetProcAddress_v2`)
// ---------------------------------------------------------------------------

fn resolve_cuda_symbol(name: &str, cuda_version: c_int) -> *mut c_void {
    let use_v2 = cuda_version == 0 || cuda_version >= 3020;
    match name {
        "cuInit" => cuInit as *mut c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *mut c_void,
        "cuGetErrorName" => cuGetErrorName as *mut c_void,
        "cuGetErrorString" => cuGetErrorString as *mut c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *mut c_void,
        "cuDeviceGet" => cuDeviceGet as *mut c_void,
        "cuDeviceGetName" => cuDeviceGetName as *mut c_void,
        "cuDeviceGetUuid" => cuDeviceGetUuid as *mut c_void,
        "cuDeviceGetUuid_v2" => cuDeviceGetUuid_v2 as *mut c_void,
        "cuDeviceGetPCIBusId" => cuDeviceGetPCIBusId as *mut c_void,
        "cuDeviceComputeCapability" => cuDeviceComputeCapability as *mut c_void,
        "cuDeviceTotalMem_v2" => cuDeviceTotalMem_v2 as *mut c_void,
        "cuDeviceTotalMem" => {
            if use_v2 {
                cuDeviceTotalMem_v2 as *mut c_void
            } else {
                cuDeviceTotalMem as *mut c_void
            }
        }
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *mut c_void,
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *mut c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *mut c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *mut c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *mut c_void,
        "cuCtxPushCurrent" | "cuCtxPushCurrent_v2" => cuCtxPushCurrent_v2 as *mut c_void,
        "cuCtxPopCurrent" | "cuCtxPopCurrent_v2" => cuCtxPopCurrent_v2 as *mut c_void,
        "cuCtxGetDevice" => cuCtxGetDevice as *mut c_void,
        "cuCtxGetApiVersion" => cuCtxGetApiVersion as *mut c_void,
        "cuCtxGetLimit" => cuCtxGetLimit as *mut c_void,
        "cuCtxSetLimit" => cuCtxSetLimit as *mut c_void,
        "cuCtxGetStreamPriorityRange" => cuCtxGetStreamPriorityRange as *mut c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *mut c_void,
        "cuDevicePrimaryCtxRetain" => cuDevicePrimaryCtxRetain as *mut c_void,
        "cuDevicePrimaryCtxRelease" | "cuDevicePrimaryCtxRelease_v2" => {
            cuDevicePrimaryCtxRelease_v2 as *mut c_void
        }
        "cuDevicePrimaryCtxGetState" => cuDevicePrimaryCtxGetState as *mut c_void,
        "cuDevicePrimaryCtxSetFlags" | "cuDevicePrimaryCtxSetFlags_v2" => {
            cuDevicePrimaryCtxSetFlags_v2 as *mut c_void
        }
        "cuDevicePrimaryCtxReset" | "cuDevicePrimaryCtxReset_v2" => {
            cuDevicePrimaryCtxReset_v2 as *mut c_void
        }
        "cuMemAlloc_v2" => cuMemAlloc_v2 as *mut c_void,
        "cuMemAlloc" => {
            if use_v2 {
                cuMemAlloc_v2 as *mut c_void
            } else {
                cuMemAlloc as *mut c_void
            }
        }
        "cuMemFree_v2" => cuMemFree_v2 as *mut c_void,
        "cuMemFree" => {
            if use_v2 {
                cuMemFree_v2 as *mut c_void
            } else {
                cuMemFree as *mut c_void
            }
        }
        "cuMemAllocHost_v2" => cuMemAllocHost_v2 as *mut c_void,
        "cuMemAllocHost" => {
            if use_v2 {
                cuMemAllocHost_v2 as *mut c_void
            } else {
                cuMemAllocHost as *mut c_void
            }
        }
        "cuMemHostAlloc" => cuMemHostAlloc as *mut c_void,
        "cuMemFreeHost" => cuMemFreeHost as *mut c_void,
        "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *mut c_void,
        "cuMemcpyHtoD" => {
            if use_v2 {
                cuMemcpyHtoD_v2 as *mut c_void
            } else {
                cuMemcpyHtoD as *mut c_void
            }
        }
        "cuMemcpyHtoDAsync_v2" => cuMemcpyHtoDAsync_v2 as *mut c_void,
        "cuMemcpyHtoDAsync" => {
            if use_v2 {
                cuMemcpyHtoDAsync_v2 as *mut c_void
            } else {
                cuMemcpyHtoDAsync as *mut c_void
            }
        }
        "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *mut c_void,
        "cuMemcpyDtoH" => {
            if use_v2 {
                cuMemcpyDtoH_v2 as *mut c_void
            } else {
                cuMemcpyDtoH as *mut c_void
            }
        }
        "cuMemcpyDtoHAsync_v2" => cuMemcpyDtoHAsync_v2 as *mut c_void,
        "cuMemcpyDtoHAsync" => {
            if use_v2 {
                cuMemcpyDtoHAsync_v2 as *mut c_void
            } else {
                cuMemcpyDtoHAsync as *mut c_void
            }
        }
        "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *mut c_void,
        "cuMemcpyDtoD" => {
            if use_v2 {
                cuMemcpyDtoD_v2 as *mut c_void
            } else {
                cuMemcpyDtoD as *mut c_void
            }
        }
        "cuMemcpyDtoDAsync_v2" => cuMemcpyDtoDAsync_v2 as *mut c_void,
        "cuMemcpyDtoDAsync" => {
            if use_v2 {
                cuMemcpyDtoDAsync_v2 as *mut c_void
            } else {
                cuMemcpyDtoDAsync as *mut c_void
            }
        }
        "cuMemsetD8_v2" => cuMemsetD8_v2 as *mut c_void,
        "cuMemsetD8" => {
            if use_v2 {
                cuMemsetD8_v2 as *mut c_void
            } else {
                cuMemsetD8 as *mut c_void
            }
        }
        "cuMemsetD32_v2" => cuMemsetD32_v2 as *mut c_void,
        "cuMemsetD32" => {
            if use_v2 {
                cuMemsetD32_v2 as *mut c_void
            } else {
                cuMemsetD32 as *mut c_void
            }
        }
        "cuMemGetInfo_v2" => cuMemGetInfo_v2 as *mut c_void,
        "cuMemGetInfo" => {
            if use_v2 {
                cuMemGetInfo_v2 as *mut c_void
            } else {
                cuMemGetInfo as *mut c_void
            }
        }
        "cuModuleLoadData" => cuModuleLoadData as *mut c_void,
        "cuModuleLoadDataEx" => cuModuleLoadDataEx as *mut c_void,
        "cuModuleLoadFatBinary" => cuModuleLoadFatBinary as *mut c_void,
        "cuModuleUnload" => cuModuleUnload as *mut c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *mut c_void,
        "cuLaunchKernel" => cuLaunchKernel as *mut c_void,
        "cuStreamCreate" => cuStreamCreate as *mut c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *mut c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *mut c_void,
        "cuStreamWaitEvent" => cuStreamWaitEvent as *mut c_void,
        "cuStreamQuery" => cuStreamQuery as *mut c_void,
        "cuEventCreate" => cuEventCreate as *mut c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *mut c_void,
        "cuEventRecord" => cuEventRecord as *mut c_void,
        "cuEventSynchronize" => cuEventSynchronize as *mut c_void,
        "cuEventQuery" => cuEventQuery as *mut c_void,
        "cuEventElapsedTime" => cuEventElapsedTime as *mut c_void,
        "cuGetProcAddress" => cuGetProcAddress as *mut c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *mut c_void,
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "system" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    _flags: u64,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if symbol.is_null() || pfn.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // SAFETY: `symbol` is a NUL-terminated C string.
        let Ok(name) = unsafe { CStr::from_ptr(symbol) }.to_str() else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        let ptr = resolve_cuda_symbol(name, cuda_version);
        // SAFETY: `pfn` checked non-null above.
        unsafe {
            *pfn = ptr;
        }
        if ptr.is_null() {
            CUDA_ERROR_NOT_FOUND
        } else {
            CUDA_SUCCESS
        }
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    _flags: u64,
    symbol_status: *mut c_int,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if symbol.is_null() || pfn.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        // SAFETY: `symbol` is a NUL-terminated C string.
        let Ok(name) = unsafe { CStr::from_ptr(symbol) }.to_str() else {
            return CUDA_ERROR_INVALID_VALUE;
        };
        let ptr = resolve_cuda_symbol(name, cuda_version);
        // SAFETY: `pfn` checked non-null above.
        unsafe {
            *pfn = ptr;
        }
        let status = if ptr.is_null() {
            CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND
        } else {
            CU_GET_PROC_ADDRESS_SUCCESS
        };
        if !symbol_status.is_null() {
            // SAFETY: `symbol_status` checked non-null above.
            unsafe {
                *symbol_status = status;
            }
        }
        // Per CUDA 12 spec, `cuGetProcAddress_v2` returns `CUDA_SUCCESS` and reports missing
        // symbols via `*symbol_status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND (1)`.
        CUDA_SUCCESS
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
    };
    use helios_shm::{ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion};
    use std::thread;

    #[test]
    fn elf64_cubin_and_fatbin_length_parsing() {
        // 1. Minimal synthetic ELF64 cubin with 1 section header at offset 128 (64 bytes) and
        //    section data at offset 64..128 -> total length = 192 bytes.
        let mut elf = [0u8; 192];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[40..48].copy_from_slice(&128u64.to_le_bytes()); // e_shoff
        elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        elf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum
        // Section 0: PROGBITS (type 1), offset 64, size 64
        elf[128 + 4..128 + 8].copy_from_slice(&1u32.to_le_bytes());
        elf[128 + 24..128 + 32].copy_from_slice(&64u64.to_le_bytes());
        elf[128 + 32..128 + 40].copy_from_slice(&64u64.to_le_bytes());
        // SAFETY: Valid 192-byte synthetic ELF64 buffer.
        assert_eq!(unsafe { parse_elf64_cubin_len_from_ptr(elf.as_ptr()) }, Some(192));
        let extracted = unsafe { extract_module_image(elf.as_ptr().cast(), 0) }.unwrap();
        assert_eq!(extracted.len(), 192);

        // 2. Modern CUDA fatbin (0xBA55ED50): headerSize = 16, fatSize = 80 -> total 96 bytes.
        let mut fat = [0xAAu8; 96];
        fat[0..4].copy_from_slice(&FATBIN_MAGIC_MODERN.to_le_bytes());
        fat[4..6].copy_from_slice(&1u16.to_le_bytes());
        fat[6..8].copy_from_slice(&16u16.to_le_bytes());
        fat[8..16].copy_from_slice(&80u64.to_le_bytes());
        assert_eq!(parse_fatbin_header_len(&fat), Some(96));
        let extracted_fat = unsafe { extract_module_image(fat.as_ptr().cast(), 0) }.unwrap();
        assert_eq!(extracted_fat.len(), 96);

        // 3. Legacy CUDA fatbin (0x1EE55A01): headerSize = 16, fatSize = 32 -> total 48 bytes.
        let mut legacy = [0xBBu8; 48];
        legacy[0..4].copy_from_slice(&FATBIN_MAGIC_LEGACY.to_le_bytes());
        legacy[6..8].copy_from_slice(&16u16.to_le_bytes());
        legacy[8..16].copy_from_slice(&32u64.to_le_bytes());
        assert_eq!(parse_fatbin_header_len(&legacy), Some(48));
    }

    #[test]
    fn get_proc_address_v1_vs_v2_and_ctx_unbinding() {
        let mut pfn: *mut c_void = std::ptr::null_mut();
        // Existing symbol
        assert_eq!(
            unsafe { cuGetProcAddress(c"cuDeviceGetUuid_v2".as_ptr(), &mut pfn, 12060, 0) },
            CUDA_SUCCESS
        );
        assert!(!pfn.is_null());

        // Missing symbol: v1 returns CUDA_ERROR_NOT_FOUND (500)
        assert_eq!(
            unsafe { cuGetProcAddress(c"cuDefinitelyMissingSymbol".as_ptr(), &mut pfn, 12060, 0) },
            CUDA_ERROR_NOT_FOUND
        );
        assert!(pfn.is_null());

        // Missing symbol: v2 returns CUDA_SUCCESS and sets symbol_status = 1
        let mut status: c_int = -1;
        assert_eq!(
            unsafe {
                cuGetProcAddress_v2(
                    c"cuDefinitelyMissingSymbol".as_ptr(),
                    &mut pfn,
                    12060,
                    0,
                    &mut status,
                )
            },
            CUDA_SUCCESS
        );
        assert!(pfn.is_null());
        assert_eq!(status, CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND);

        // `cuCtxSetCurrent(NULL)` unbinds thread context instead of falling back to `default_ctx`.
        unsafe {
            assert_eq!(cuCtxSetCurrent(handle_from_id(42)), CUDA_SUCCESS);
            let mut cur: CuContext = std::ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
            assert_eq!(id_from_handle(cur), 42);
            assert_eq!(cuCtxSetCurrent(std::ptr::null_mut()), CUDA_SUCCESS);
            assert_eq!(cuCtxGetCurrent(&mut cur), CUDA_SUCCESS);
            assert!(cur.is_null());
        }
    }

    #[test]
    fn cuda_shim_roundtrip_over_shm() {
        let host_region = ShmRegion::create_memfd("helios-cuda-test", 64 * 1024 * 1024).unwrap();
        let guest_region = host_region.clone();
        let mut host =
            ShmHostSession::init(host_region, ShmLayoutConfig::compact_for_testing(1)).unwrap();

        let server = thread::spawn(move || {
            while host.poll_guest_handshake().is_none() {
                thread::sleep(Duration::from_millis(1));
            }
            let mut ch = host.take_queue_channel(0, None).unwrap();
            let mut buf = Vec::new();
            let mut stored: Vec<u8> = Vec::new();
            for _ in 0..8 {
                let hdr = ch
                    .cmd_rx
                    .pop_blocking(&mut buf, Some(Duration::from_secs(2)))
                    .unwrap()
                    .unwrap();
                let body = &buf[helios_shm::HeliosPacketHeader::SIZE..];
                let mut r = BinReader::new(body);
                let req = CudaRpcReq::decode(hdr.opcode, &mut r).unwrap();
                let resp = match req {
                    CudaRpcReq::Init { .. } => CudaRpcResp::Status { cu_result: 0 },
                    CudaRpcReq::DeviceGetCount => CudaRpcResp::I32 {
                        cu_result: 0,
                        value: 1,
                    },
                    CudaRpcReq::DeviceGetName { .. } => CudaRpcResp::Name {
                        cu_result: 0,
                        name: "Infinibay Helios (Mock RTX A5000)".to_owned(),
                    },
                    CudaRpcReq::CtxCreate { .. } => CudaRpcResp::U64 {
                        cu_result: 0,
                        value: 7,
                    },
                    CudaRpcReq::MemAlloc { byte_size, .. } => {
                        stored.resize(byte_size as usize, 0);
                        CudaRpcResp::U64 {
                            cu_result: 0,
                            value: 0x1000_0000,
                        }
                    }
                    CudaRpcReq::MemcpyHtoD { data, .. } => {
                        stored = data;
                        CudaRpcResp::Status { cu_result: 0 }
                    }
                    CudaRpcReq::MemcpyDtoH { .. } => CudaRpcResp::Data {
                        cu_result: 0,
                        data: stored.clone(),
                    },
                    CudaRpcReq::MemFree { .. } => CudaRpcResp::Status { cu_result: 0 },
                    _ => CudaRpcResp::Status { cu_result: 0 },
                };
                let mut w = BinWriter::new();
                resp.encode(&mut w).unwrap();
                ch.comp_tx
                    .push_blocking(hdr.opcode, 0, hdr.seq_id, hdr.context_id, w.as_slice(), None)
                    .unwrap();
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
            }
        });

        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_MULTI_QUEUE | FEAT_TIMELINE_SLOTS,
            1,
            Duration::from_secs(3),
        )
        .unwrap();
        let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
        assert_eq!(init_with_transport(transport), CUDA_SUCCESS);

        unsafe {
            let mut count = 0;
            assert_eq!(cuDeviceGetCount(&mut count), CUDA_SUCCESS);
            assert_eq!(count, 1);

            let mut name_buf = [0 as c_char; 128];
            assert_eq!(cuDeviceGetName(name_buf.as_mut_ptr(), 128, 0), CUDA_SUCCESS);
            let name = CStr::from_ptr(name_buf.as_ptr()).to_str().unwrap();
            assert!(name.contains("Infinibay Helios"));

            let mut ctx: CuContext = std::ptr::null_mut();
            assert_eq!(cuCtxCreate_v2(&mut ctx, 0, 0), CUDA_SUCCESS);
            assert!(!ctx.is_null());

            let mut dptr: CuDevicePtr = 0;
            assert_eq!(cuMemAlloc_v2(&mut dptr, 16), CUDA_SUCCESS);
            assert_eq!(dptr, 0x1000_0000);

            let src = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            assert_eq!(
                cuMemcpyHtoD_v2(dptr, src.as_ptr().cast(), src.len()),
                CUDA_SUCCESS
            );
            let mut dst = [0u8; 16];
            assert_eq!(
                cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), dptr, dst.len()),
                CUDA_SUCCESS
            );
            assert_eq!(dst, src);
            assert_eq!(cuMemFree_v2(dptr), CUDA_SUCCESS);
        }

        server.join().unwrap();
        reset_client_state();
    }
}
