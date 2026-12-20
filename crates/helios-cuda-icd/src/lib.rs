//! Cross-OS Guest CUDA Driver API Shim (`libhelios_cuda_icd.so` / `libcuda.so.1` on Linux,
//! `helios_cuda_icd.dll` / `nvcuda.dll` on Windows) for Helios (Specs 02 & 05).
//!
//! Shares the exact `helios-vk-icd::transport::TransportClient` (`helios-guest-agent` SHM broker,
//! `AF_VSOCK`, or TCP/TLS 1.3) and dispatches `OP_CUDA_*` (`0x0A01..=0x0A1B`) directly to
//! `helios-host`'s unified `CudaSessionDispatcher` + shared `HeliosVramLedger`.
//!
//! Every `extern "C"` / `extern "system"` FFI entrypoint is wrapped in [`ffi_guard`] so a Rust
//! panic can never unwind across the C ABI boundary.

#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{
    CudaRpcReq, CudaRpcResp, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_INITIALIZED, CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_NO_DEVICE, CUDA_SUCCESS,
};
use helios_vk_icd::transport::TransportClient;
use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::{Arc, OnceLock};

pub type CuResult = u32;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;

/// Advertised CUDA Driver API version (`12060` = CUDA 12.6).
const HELIOS_CUDA_DRIVER_VERSION: c_int = 12060;
/// Maximum single HtoD/DtoH RPC chunk (16 MiB) staying comfortably under host limits.
const MAX_TRANSFER_CHUNK: usize = 16 * 1024 * 1024;

#[inline]
fn ffi_guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

struct CudaClientState {
    transport: Arc<TransportClient>,
    initialized: bool,
    /// Tracks `ctx_id -> device_ordinal` for `cuCtxGetDevice` & validation.
    ctx_ordinals: HashMap<u64, i32>,
    /// Tracks `ordinal -> (primary_ctx_id, refcount)` for `cuDevicePrimaryCtxRetain`/`Release`.
    primary_ctxs: HashMap<i32, (u64, u32)>,
    /// Last created/bound context as process-wide fallback when a thread has no pushed context.
    default_ctx: u64,
}

static GLOBAL_STATE: OnceLock<Mutex<Option<CudaClientState>>> = OnceLock::new();

thread_local! {
    static THREAD_CTX_STACK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn state_lock() -> &'static Mutex<Option<CudaClientState>> {
    GLOBAL_STATE.get_or_init(|| Mutex::new(None))
}

/// Injects an explicit [`TransportClient`] (used by unit and integration tests).
pub fn init_with_transport(transport: Arc<TransportClient>) -> CuResult {
    let mut guard = state_lock().lock();
    *guard = Some(CudaClientState {
        transport,
        initialized: true,
        ctx_ordinals: HashMap::new(),
        primary_ctxs: HashMap::new(),
        default_ctx: 0,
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
    *state_lock().lock() = None;
    THREAD_CTX_STACK.with(|s| s.borrow_mut().clear());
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
                default_ctx: 0,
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

fn current_ctx_id() -> Result<u64, CuResult> {
    let from_tls = THREAD_CTX_STACK.with(|s| s.borrow().last().copied());
    if let Some(id) = from_tls {
        if id != 0 {
            return Ok(id);
        }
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
        .call_sync(req.opcode(), 0, 0, w.as_slice())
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
// Initialization, Driver Version & Error Strings
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuInit(flags: c_uint) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || ensure_connected_and_init(flags))
}

#[no_mangle]
pub unsafe extern "C" fn cuDriverGetVersion(driver_version: *mut c_int) -> CuResult {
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
pub unsafe extern "C" fn cuGetErrorName(error: CuResult, p_str: *mut *const c_char) -> CuResult {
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

const CUDA_ERROR_OUT_OF_MEMORY: u32 = helios_proto::cuda::CUDA_ERROR_OUT_OF_MEMORY;

#[no_mangle]
pub unsafe extern "C" fn cuGetErrorString(error: CuResult, p_str: *mut *const c_char) -> CuResult {
    // SAFETY: Identical static NUL-terminated error strings.
    unsafe { cuGetErrorName(error, p_str) }
}

// ---------------------------------------------------------------------------
// Device Enumeration & Properties
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetCount(count: *mut c_int) -> CuResult {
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
pub unsafe extern "C" fn cuDeviceGet(device: *mut CuDevice, ordinal: c_int) -> CuResult {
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
pub unsafe extern "C" fn cuDeviceGetName(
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
pub unsafe extern "C" fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if bytes.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match rpc_call(&CudaRpcReq::DeviceTotalMem { ordinal: dev }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
                    // SAFETY: `bytes` checked non-null above.
                    unsafe {
                        *bytes = value as usize;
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
pub unsafe extern "C" fn cuDeviceTotalMem(bytes: *mut usize, dev: CuDevice) -> CuResult {
    // SAFETY: Delegates directly to `cuDeviceTotalMem_v2`.
    unsafe { cuDeviceTotalMem_v2(bytes, dev) }
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetAttribute(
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
pub unsafe extern "C" fn cuCtxCreate_v2(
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
                    THREAD_CTX_STACK.with(|s| s.borrow_mut().push(value));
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
pub unsafe extern "C" fn cuCtxCreate(
    pctx: *mut CuContext,
    flags: c_uint,
    dev: CuDevice,
) -> CuResult {
    // SAFETY: Delegates directly to `cuCtxCreate_v2`.
    unsafe { cuCtxCreate_v2(pctx, flags, dev) }
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxDestroy_v2(ctx: CuContext) -> CuResult {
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
        THREAD_CTX_STACK.with(|s| s.borrow_mut().retain(|&id| id != ctx_id));
        rc
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxDestroy(ctx: CuContext) -> CuResult {
    // SAFETY: Delegates directly to `cuCtxDestroy_v2`.
    unsafe { cuCtxDestroy_v2(ctx) }
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxSetCurrent(ctx: CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let ctx_id = id_from_handle(ctx);
        THREAD_CTX_STACK.with(|s| {
            let mut stack = s.borrow_mut();
            if ctx_id == 0 {
                stack.pop();
            } else if let Some(top) = stack.last_mut() {
                *top = ctx_id;
            } else {
                stack.push(ctx_id);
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
pub unsafe extern "C" fn cuCtxGetCurrent(pctx: *mut CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let id = current_ctx_id().unwrap_or(0);
        // SAFETY: `pctx` checked non-null above.
        unsafe {
            *pctx = handle_from_id(id);
        }
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxPushCurrent_v2(ctx: CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let ctx_id = id_from_handle(ctx);
        if ctx_id == 0 {
            return CUDA_ERROR_INVALID_HANDLE;
        }
        THREAD_CTX_STACK.with(|s| s.borrow_mut().push(ctx_id));
        CUDA_SUCCESS
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxPopCurrent_v2(pctx: *mut CuContext) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let popped = THREAD_CTX_STACK.with(|s| s.borrow_mut().pop()).unwrap_or(0);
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
pub unsafe extern "C" fn cuCtxGetDevice(device: *mut CuDevice) -> CuResult {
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
pub unsafe extern "C" fn cuCtxSynchronize() -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::CtxSynchronize { ctx_id }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuDevicePrimaryCtxRetain(
    pctx: *mut CuContext,
    dev: CuDevice,
) -> CuResult {
    ffi_guard(CUDA_ERROR_NO_DEVICE, || {
        if pctx.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        {
            let mut guard = state_lock().lock();
            if let Some(ref mut st) = *guard {
                if let Some((ctx_id, refcnt)) = st.primary_ctxs.get_mut(&dev) {
                    *refcnt = refcnt.saturating_add(1);
                    let cid = *ctx_id;
                    // SAFETY: `pctx` checked non-null above.
                    unsafe {
                        *pctx = handle_from_id(cid);
                    }
                    return CUDA_SUCCESS;
                }
            }
        }
        match rpc_call(&CudaRpcReq::CtxCreate {
            ordinal: dev,
            flags: 0,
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
pub unsafe extern "C" fn cuDevicePrimaryCtxRelease_v2(dev: CuDevice) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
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
pub unsafe extern "C" fn cuDevicePrimaryCtxRelease(dev: CuDevice) -> CuResult {
    // SAFETY: Delegates directly to `cuDevicePrimaryCtxRelease_v2`.
    unsafe { cuDevicePrimaryCtxRelease_v2(dev) }
}

// ---------------------------------------------------------------------------
// Device Memory Allocation, Transfers & MemInfo
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc_v2(dptr: *mut CuDevicePtr, byte_size: usize) -> CuResult {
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
pub unsafe extern "C" fn cuMemAlloc(dptr: *mut CuDevicePtr, byte_size: usize) -> CuResult {
    // SAFETY: Delegates directly to `cuMemAlloc_v2`.
    unsafe { cuMemAlloc_v2(dptr, byte_size) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemFree_v2(dptr: CuDevicePtr) -> CuResult {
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
pub unsafe extern "C" fn cuMemFree(dptr: CuDevicePtr) -> CuResult {
    // SAFETY: Delegates directly to `cuMemFree_v2`.
    unsafe { cuMemFree_v2(dptr) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        if dst_device == 0 || src_host.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // SAFETY: Caller supplies readable `src_host` of `byte_count` bytes.
        let full = unsafe { std::slice::from_raw_parts(src_host.cast::<u8>(), byte_count) };
        let mut offset = 0usize;
        while offset < byte_count {
            let chunk = (byte_count - offset).min(MAX_TRANSFER_CHUNK);
            let req = CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_dptr: dst_device.wrapping_add(offset as u64),
                data: full[offset..offset + chunk].to_vec(),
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
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD(
    dst_device: CuDevicePtr,
    src_host: *const c_void,
    byte_count: usize,
) -> CuResult {
    // SAFETY: Delegates directly to `cuMemcpyHtoD_v2`.
    unsafe { cuMemcpyHtoD_v2(dst_device, src_host, byte_count) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        if byte_count == 0 {
            return CUDA_SUCCESS;
        }
        if dst_host.is_null() || src_device == 0 {
            return CUDA_ERROR_INVALID_VALUE;
        }
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // SAFETY: Caller supplies writable `dst_host` of `byte_count` bytes.
        let full = unsafe { std::slice::from_raw_parts_mut(dst_host.cast::<u8>(), byte_count) };
        let mut offset = 0usize;
        while offset < byte_count {
            let chunk = (byte_count - offset).min(MAX_TRANSFER_CHUNK);
            let req = CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_dptr: src_device.wrapping_add(offset as u64),
                byte_size: chunk as u64,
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
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH(
    dst_host: *mut c_void,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    // SAFETY: Delegates directly to `cuMemcpyDtoH_v2`.
    unsafe { cuMemcpyDtoH_v2(dst_host, src_device, byte_count) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoD_v2(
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
pub unsafe extern "C" fn cuMemcpyDtoD(
    dst_device: CuDevicePtr,
    src_device: CuDevicePtr,
    byte_count: usize,
) -> CuResult {
    // SAFETY: Delegates directly to `cuMemcpyDtoD_v2`.
    unsafe { cuMemcpyDtoD_v2(dst_device, src_device, byte_count) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD8_v2(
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
pub unsafe extern "C" fn cuMemsetD8(dst_device: CuDevicePtr, uc: u8, n: usize) -> CuResult {
    // SAFETY: Delegates directly to `cuMemsetD8_v2`.
    unsafe { cuMemsetD8_v2(dst_device, uc, n) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemsetD32_v2(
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
pub unsafe extern "C" fn cuMemsetD32(dst_device: CuDevicePtr, ui: c_uint, n: usize) -> CuResult {
    // SAFETY: Delegates directly to `cuMemsetD32_v2`.
    unsafe { cuMemsetD32_v2(dst_device, ui, n) }
}

#[no_mangle]
pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CuResult {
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
                            *free = free_bytes as usize;
                        }
                    }
                    if !total.is_null() {
                        // SAFETY: `total` checked non-null above.
                        unsafe {
                            *total = total_bytes as usize;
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
pub unsafe extern "C" fn cuMemGetInfo(free: *mut usize, total: *mut usize) -> CuResult {
    // SAFETY: Delegates directly to `cuMemGetInfo_v2`.
    unsafe { cuMemGetInfo_v2(free, total) }
}

// ---------------------------------------------------------------------------
// Modules, Kernels, Streams & Events
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadData(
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
        // PTX images are NUL-terminated ASCII; detect ELF/cubin header (`\x7fELF`) vs PTX string.
        // SAFETY: Caller supplies a valid PTX C-string or cubin buffer.
        let bytes = unsafe {
            let head = std::slice::from_raw_parts(image.cast::<u8>(), 4);
            if head == b"\x7fELF" {
                return CUDA_ERROR_NOT_SUPPORTED;
            }
            let cstr = CStr::from_ptr(image.cast::<c_char>());
            cstr.to_bytes_with_nul().to_vec()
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
pub unsafe extern "C" fn cuModuleUnload(hmod: CuModule) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::ModuleUnload {
            ctx_id,
            module_id: id_from_handle(hmod),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetFunction(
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
        match rpc_call(&CudaRpcReq::ModuleGetFunction {
            ctx_id,
            module_id: id_from_handle(hmod),
            name: fn_name.to_owned(),
        }) {
            Ok(CudaRpcResp::U64 { cu_result, value }) => {
                if cu_result == CUDA_SUCCESS {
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

#[no_mangle]
pub unsafe extern "C" fn cuLaunchKernel(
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
    _extra: *mut *mut c_void,
) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_VALUE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        // Note: Standard `cuLaunchKernel` does not convey parameter byte sizes without PTX
        // metadata; pack each non-null pointer entry as an 8-byte scalar/pointer value when
        // `kernel_params` is NUL-terminated (capped at 64 args).
        let mut params = Vec::new();
        if !kernel_params.is_null() {
            for i in 0..64usize {
                // SAFETY: Caller provides valid `kernel_params` array.
                let arg_ptr = unsafe { *kernel_params.add(i) };
                if arg_ptr.is_null() {
                    break;
                }
                // SAFETY: Each parameter slot points to at least 8 bytes (CUdeviceptr/u64/f64).
                let bytes = unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), 8) };
                params.push(bytes.to_vec());
            }
        }
        match rpc_call(&CudaRpcReq::LaunchKernel {
            ctx_id,
            func_id: id_from_handle(f),
            grid_dim: [grid_dim_x, grid_dim_y, grid_dim_z],
            block_dim: [block_dim_x, block_dim_y, block_dim_z],
            shared_mem_bytes,
            stream_id: id_from_handle(h_stream),
            params,
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuStreamCreate(ph_stream: *mut CuStream, flags: c_uint) -> CuResult {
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
pub unsafe extern "C" fn cuStreamDestroy_v2(h_stream: CuStream) -> CuResult {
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
pub unsafe extern "C" fn cuStreamDestroy(h_stream: CuStream) -> CuResult {
    // SAFETY: Delegates directly to `cuStreamDestroy_v2`.
    unsafe { cuStreamDestroy_v2(h_stream) }
}

#[no_mangle]
pub unsafe extern "C" fn cuStreamSynchronize(h_stream: CuStream) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::StreamSynchronize {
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
pub unsafe extern "C" fn cuEventCreate(ph_event: *mut CuEvent, flags: c_uint) -> CuResult {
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
pub unsafe extern "C" fn cuEventDestroy_v2(h_event: CuEvent) -> CuResult {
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
pub unsafe extern "C" fn cuEventDestroy(h_event: CuEvent) -> CuResult {
    // SAFETY: Delegates directly to `cuEventDestroy_v2`.
    unsafe { cuEventDestroy_v2(h_event) }
}

#[no_mangle]
pub unsafe extern "C" fn cuEventRecord(h_event: CuEvent, h_stream: CuStream) -> CuResult {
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
pub unsafe extern "C" fn cuEventSynchronize(h_event: CuEvent) -> CuResult {
    ffi_guard(CUDA_ERROR_INVALID_HANDLE, || {
        let Ok(ctx_id) = current_ctx_id() else {
            return CUDA_ERROR_INVALID_HANDLE;
        };
        match rpc_call(&CudaRpcReq::EventSynchronize {
            ctx_id,
            event_id: id_from_handle(h_event),
        }) {
            Ok(CudaRpcResp::Status { cu_result }) => cu_result,
            Ok(_) => CUDA_SUCCESS,
            Err(rc) => rc,
        }
    })
}

// ---------------------------------------------------------------------------
// Dynamic Entry-Point Discovery (`cuGetProcAddress` / `cuGetProcAddress_v2`)
// ---------------------------------------------------------------------------

fn resolve_cuda_symbol(name: &str) -> *mut c_void {
    match name {
        "cuInit" => cuInit as *mut c_void,
        "cuDriverGetVersion" => cuDriverGetVersion as *mut c_void,
        "cuGetErrorName" => cuGetErrorName as *mut c_void,
        "cuGetErrorString" => cuGetErrorString as *mut c_void,
        "cuDeviceGetCount" => cuDeviceGetCount as *mut c_void,
        "cuDeviceGet" => cuDeviceGet as *mut c_void,
        "cuDeviceGetName" => cuDeviceGetName as *mut c_void,
        "cuDeviceTotalMem" | "cuDeviceTotalMem_v2" => cuDeviceTotalMem_v2 as *mut c_void,
        "cuDeviceGetAttribute" => cuDeviceGetAttribute as *mut c_void,
        "cuCtxCreate" | "cuCtxCreate_v2" => cuCtxCreate_v2 as *mut c_void,
        "cuCtxDestroy" | "cuCtxDestroy_v2" => cuCtxDestroy_v2 as *mut c_void,
        "cuCtxSetCurrent" => cuCtxSetCurrent as *mut c_void,
        "cuCtxGetCurrent" => cuCtxGetCurrent as *mut c_void,
        "cuCtxPushCurrent" | "cuCtxPushCurrent_v2" => cuCtxPushCurrent_v2 as *mut c_void,
        "cuCtxPopCurrent" | "cuCtxPopCurrent_v2" => cuCtxPopCurrent_v2 as *mut c_void,
        "cuCtxGetDevice" => cuCtxGetDevice as *mut c_void,
        "cuCtxSynchronize" => cuCtxSynchronize as *mut c_void,
        "cuDevicePrimaryCtxRetain" => cuDevicePrimaryCtxRetain as *mut c_void,
        "cuDevicePrimaryCtxRelease" | "cuDevicePrimaryCtxRelease_v2" => {
            cuDevicePrimaryCtxRelease_v2 as *mut c_void
        }
        "cuMemAlloc" | "cuMemAlloc_v2" => cuMemAlloc_v2 as *mut c_void,
        "cuMemFree" | "cuMemFree_v2" => cuMemFree_v2 as *mut c_void,
        "cuMemcpyHtoD" | "cuMemcpyHtoD_v2" => cuMemcpyHtoD_v2 as *mut c_void,
        "cuMemcpyDtoH" | "cuMemcpyDtoH_v2" => cuMemcpyDtoH_v2 as *mut c_void,
        "cuMemcpyDtoD" | "cuMemcpyDtoD_v2" => cuMemcpyDtoD_v2 as *mut c_void,
        "cuMemsetD8" | "cuMemsetD8_v2" => cuMemsetD8_v2 as *mut c_void,
        "cuMemsetD32" | "cuMemsetD32_v2" => cuMemsetD32_v2 as *mut c_void,
        "cuMemGetInfo" | "cuMemGetInfo_v2" => cuMemGetInfo_v2 as *mut c_void,
        "cuModuleLoadData" => cuModuleLoadData as *mut c_void,
        "cuModuleUnload" => cuModuleUnload as *mut c_void,
        "cuModuleGetFunction" => cuModuleGetFunction as *mut c_void,
        "cuLaunchKernel" => cuLaunchKernel as *mut c_void,
        "cuStreamCreate" => cuStreamCreate as *mut c_void,
        "cuStreamDestroy" | "cuStreamDestroy_v2" => cuStreamDestroy_v2 as *mut c_void,
        "cuStreamSynchronize" => cuStreamSynchronize as *mut c_void,
        "cuEventCreate" => cuEventCreate as *mut c_void,
        "cuEventDestroy" | "cuEventDestroy_v2" => cuEventDestroy_v2 as *mut c_void,
        "cuEventRecord" => cuEventRecord as *mut c_void,
        "cuEventSynchronize" => cuEventSynchronize as *mut c_void,
        "cuGetProcAddress" => cuGetProcAddress as *mut c_void,
        "cuGetProcAddress_v2" => cuGetProcAddress_v2 as *mut c_void,
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    _cuda_version: c_int,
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
        let ptr = resolve_cuda_symbol(name);
        // SAFETY: `pfn` checked non-null above.
        unsafe {
            *pfn = ptr;
        }
        if ptr.is_null() {
            CUDA_ERROR_NOT_SUPPORTED
        } else {
            CUDA_SUCCESS
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuGetProcAddress_v2(
    symbol: *const c_char,
    pfn: *mut *mut c_void,
    cuda_version: c_int,
    flags: u64,
    symbol_status: *mut c_int,
) -> CuResult {
    // SAFETY: Delegates directly to `cuGetProcAddress` and writes optional status.
    let rc = unsafe { cuGetProcAddress(symbol, pfn, cuda_version, flags) };
    if !symbol_status.is_null() {
        // SAFETY: `symbol_status` checked non-null above.
        unsafe {
            *symbol_status = if rc == CUDA_SUCCESS { 0 } else { 1 };
        }
    }
    rc
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_shm::layout::{FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS};
    use helios_shm::{ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion};
    use std::thread;
    use std::time::Duration;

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
