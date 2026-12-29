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
pub(crate) fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

#[derive(Default)]
pub(crate) struct ThreadCtxState {
    pub(crate) stack: Vec<u64>,
    pub(crate) explicitly_unbound: bool,
}

pub(crate) struct CudaClientState {
    pub(crate) transport: Arc<TransportClient>,
    pub(crate) initialized: bool,
    /// Tracks `ctx_id -> device_ordinal` for `cuCtxGetDevice` & validation.
    pub(crate) ctx_ordinals: HashMap<u64, i32>,
    /// Tracks `ordinal -> (primary_ctx_id, refcount)` for `cuDevicePrimaryCtxRetain`/`Release`.
    pub(crate) primary_ctxs: HashMap<i32, (u64, u32)>,
    /// Tracks `ordinal -> flags` set via `cuDevicePrimaryCtxSetFlags`.
    pub(crate) primary_ctx_flags: HashMap<i32, u32>,
    /// Last created/bound context as fallback when a thread has never bound/unbound a context.
    pub(crate) default_ctx: u64,
    /// Cached kernel parameter `(offset, size)` metadata keyed by `func_id`.
    pub(crate) func_params: HashMap<u64, Vec<(u32, u32)>>,
    /// Tracks `module_id -> Vec<func_id>` so `cuModuleUnload` evicts cached param metadata.
    pub(crate) module_funcs: HashMap<u64, Vec<u64>>,
    /// Tracks guest host-pinned allocations from `cuMemAllocHost` / `cuMemHostAlloc`.
    pub(crate) host_allocs: HashMap<usize, Layout>,
}

static GLOBAL_STATE: OnceLock<Mutex<Option<CudaClientState>>> = OnceLock::new();
/// Single-flight lock preventing TOCTOU races in `cuDevicePrimaryCtxRetain` / `Release` / `Reset`.
static PRIMARY_CTX_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

thread_local! {
    static THREAD_CTX: RefCell<ThreadCtxState> = RefCell::new(ThreadCtxState::default());
}

pub(crate) fn state_lock() -> &'static Mutex<Option<CudaClientState>> {
    GLOBAL_STATE.get_or_init(|| Mutex::new(None))
}

pub(crate) fn primary_ctx_lock() -> &'static Mutex<()> {
    PRIMARY_CTX_LOCK.get_or_init(|| Mutex::new(()))
}

fn rpc_call_on_transport(
    transport: &TransportClient,
    req: &CudaRpcReq,
) -> Result<CudaRpcResp, CuResult> {
    let mut w = BinWriter::with_capacity(64);
    req.encode(&mut w).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let (_, resp_bytes) = transport
        .call_sync_on_queue(0, req.opcode(), 0, 0, w.as_slice())
        .map_err(|_| CUDA_ERROR_NO_DEVICE)?;
    let mut r = BinReader::new(&resp_bytes);
    CudaRpcResp::decode(&mut r).map_err(|_| CUDA_ERROR_INVALID_VALUE)
}

/// Injects an explicit [`TransportClient`] (used by unit and integration tests).
pub fn init_with_transport(transport: Arc<TransportClient>) -> CuResult {
    let rc = match rpc_call_on_transport(&transport, &CudaRpcReq::Init { flags: 0 }) {
        Ok(CudaRpcResp::Status { cu_result }) => cu_result,
        Ok(_) => CUDA_ERROR_INVALID_VALUE,
        Err(rc) => rc,
    };
    let mut guard = state_lock().lock();
    if rc == CUDA_SUCCESS {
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
    } else {
        // Release the transport / SHM queue lease on any failed Init (e.g. AMD/Intel hosts).
        *guard = None;
    }
    rc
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

pub(crate) fn ensure_connected_and_init(flags: u32) -> CuResult {
    if flags != 0 {
        return CUDA_ERROR_INVALID_VALUE;
    }
    let transport = {
        let guard = state_lock().lock();
        if let Some(ref st) = *guard {
            Arc::clone(&st.transport)
        } else {
            drop(guard);
            let Ok(transport) = TransportClient::connect_auto() else {
                return CUDA_ERROR_NO_DEVICE;
            };
            Arc::new(transport)
        }
    };
    let rc = match rpc_call_on_transport(&transport, &CudaRpcReq::Init { flags }) {
        Ok(CudaRpcResp::Status { cu_result }) => cu_result,
        Ok(_) => CUDA_ERROR_INVALID_VALUE,
        Err(rc) => rc,
    };
    let mut guard = state_lock().lock();
    if rc == CUDA_SUCCESS {
        if let Some(ref mut st) = *guard {
            st.initialized = true;
        } else {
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
        }
    } else {
        // Clear global state on any non-CUDA_SUCCESS Init so AMD/Intel hosts never retain an
        // idle SHM queue lease from `helios-guest-agent`.
        *guard = None;
    }
    rc
}

pub(crate) fn active_transport() -> Result<Arc<TransportClient>, CuResult> {
    let guard = state_lock().lock();
    let Some(ref st) = *guard else {
        return Err(CUDA_ERROR_NOT_INITIALIZED);
    };
    if !st.initialized {
        return Err(CUDA_ERROR_NOT_INITIALIZED);
    }
    Ok(Arc::clone(&st.transport))
}

pub(crate) fn max_transfer_chunk(transport: &TransportClient) -> usize {
    // Leave 64 bytes of headroom for `CudaRpcReq::Memcpy*` framing inside the SHM bulk arena.
    transport
        .max_transfer_chunk_bytes()
        .saturating_sub(64)
        .max(4096)
}

pub(crate) fn current_ctx_id() -> Result<u64, CuResult> {
    let (initialized, default_ctx) = {
        let guard = state_lock().lock();
        let Some(ref st) = *guard else {
            return Err(CUDA_ERROR_NOT_INITIALIZED);
        };
        (st.initialized, st.default_ctx)
    };
    if !initialized {
        return Err(CUDA_ERROR_NOT_INITIALIZED);
    }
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
    if default_ctx != 0 {
        Ok(default_ctx)
    } else {
        Err(CUDA_ERROR_INVALID_HANDLE)
    }
}

pub(crate) fn rpc_call(req: &CudaRpcReq) -> Result<CudaRpcResp, CuResult> {
    let transport = active_transport()?;
    rpc_call_on_transport(&transport, req)
}

pub(crate) fn rpc_call_with_timeout(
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
pub(crate) fn handle_from_id(id: u64) -> *mut c_void {
    id as usize as *mut c_void
}

#[inline]
pub(crate) fn id_from_handle(ptr: *mut c_void) -> u64 {
    ptr as usize as u64
}

mod context;
mod device;
mod execution;
mod memory;
mod module_parse;
mod proc_addr;
#[cfg(test)]
mod tests;

pub use context::*;
pub use device::*;
pub use execution::*;
pub use memory::*;
pub(crate) use module_parse::*;
pub use proc_addr::*;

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
pub unsafe extern "system" fn cuGetErrorName(
    error: CuResult,
    p_str: *mut *const c_char,
) -> CuResult {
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
