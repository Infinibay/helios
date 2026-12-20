//! Unified Host CUDA Driver API Dispatcher (`0x0A01..=0x0A1B`, Specs 02 & 05).
//!
//! Dynamically loads `libcuda.so.1` via `dlopen` on Linux when an NVIDIA driver is present,
//! returning `CUDA_ERROR_NO_DEVICE` gracefully on AMD/Intel/CPU or non-Linux hosts.
//! All `cuMemAlloc` / `cuMemFree` allocations are strictly accounted in the shared
//! `HeliosVramLedger` alongside Vulkan `DEVICE_LOCAL` VRAM and validated for pointer bounds.

use crate::vram_ledger::HeliosVramLedger;
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{
    CudaRpcReq, CudaRpcResp, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NO_DEVICE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use helios_proto::events::VramPressureEvent;
use helios_shm::StatusBlockRef;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::sync::{Arc, OnceLock};

/// Maximum single DTOH/HTOD payload size accepted per RPC (64 MiB).
const MAX_CUDA_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;

type CuResult = u32;
type CuDevice = c_int;
type CuDevicePtr = u64;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;

#[cfg(target_os = "linux")]
#[allow(non_snake_case)]
struct CudaDriverApi {
    _lib: *mut c_void,
    cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    cuCtxCreate: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cuCtxDestroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    cuMemAlloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cuMemcpyHtoD: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cuMemcpyDtoD: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    cuMemsetD8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    cuMemsetD32: unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult,
    cuModuleLoadData: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuLaunchKernel: unsafe extern "C" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    cuStreamDestroy: unsafe extern "C" fn(CuStream) -> CuResult,
    cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
}

#[cfg(target_os = "linux")]
// SAFETY: `CudaDriverApi` holds only immutable function pointers and a process-lifetime `dlopen` handle.
unsafe impl Send for CudaDriverApi {}
#[cfg(target_os = "linux")]
// SAFETY: NVIDIA's `libcuda.so.1` driver entrypoints are thread-safe per CUDA specification.
unsafe impl Sync for CudaDriverApi {}

#[cfg(target_os = "linux")]
fn load_sym<T: Copy>(lib: *mut c_void, primary: &[u8], fallback: Option<&[u8]>) -> Option<T> {
    // SAFETY: `lib` is a valid `dlopen` handle and `primary` is a NUL-terminated static C string.
    let mut ptr = unsafe { libc::dlsym(lib, primary.as_ptr().cast()) };
    if ptr.is_null() {
        if let Some(fb) = fallback {
            // SAFETY: `lib` is valid and `fb` is a NUL-terminated static C string.
            ptr = unsafe { libc::dlsym(lib, fb.as_ptr().cast()) };
        }
    }
    if ptr.is_null() {
        return None;
    }
    debug_assert_eq!(core::mem::size_of::<T>(), core::mem::size_of::<*mut c_void>());
    // SAFETY: `T` is a C function pointer with identical representation to `*mut c_void`, verified non-null above.
    Some(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

#[cfg(target_os = "linux")]
fn cuda_api() -> Option<&'static CudaDriverApi> {
    static API: OnceLock<Option<CudaDriverApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: `dlopen` of standard system library `"libcuda.so.1"` with `RTLD_NOW | RTLD_LOCAL`.
        let lib = unsafe {
            libc::dlopen(
                c"libcuda.so.1".as_ptr(),
                libc::RTLD_NOW | libc::RTLD_LOCAL,
            )
        };
        if lib.is_null() {
            return None;
        }
        let loaded = (|| -> Option<CudaDriverApi> {
            Some(CudaDriverApi {
                _lib: lib,
                cuInit: load_sym(lib, b"cuInit\0", None)?,
                cuDeviceGetCount: load_sym(lib, b"cuDeviceGetCount\0", None)?,
                cuDeviceGet: load_sym(lib, b"cuDeviceGet\0", None)?,
                cuDeviceGetName: load_sym(lib, b"cuDeviceGetName\0", None)?,
                cuDeviceTotalMem: load_sym(
                    lib,
                    b"cuDeviceTotalMem_v2\0",
                    Some(b"cuDeviceTotalMem\0"),
                )?,
                cuDeviceGetAttribute: load_sym(lib, b"cuDeviceGetAttribute\0", None)?,
                cuCtxCreate: load_sym(lib, b"cuCtxCreate_v2\0", Some(b"cuCtxCreate\0"))?,
                cuCtxDestroy: load_sym(lib, b"cuCtxDestroy_v2\0", Some(b"cuCtxDestroy\0"))?,
                cuCtxSetCurrent: load_sym(lib, b"cuCtxSetCurrent\0", None)?,
                cuCtxSynchronize: load_sym(lib, b"cuCtxSynchronize\0", None)?,
                cuMemAlloc: load_sym(lib, b"cuMemAlloc_v2\0", Some(b"cuMemAlloc\0"))?,
                cuMemFree: load_sym(lib, b"cuMemFree_v2\0", Some(b"cuMemFree\0"))?,
                cuMemcpyHtoD: load_sym(lib, b"cuMemcpyHtoD_v2\0", Some(b"cuMemcpyHtoD\0"))?,
                cuMemcpyDtoH: load_sym(lib, b"cuMemcpyDtoH_v2\0", Some(b"cuMemcpyDtoH\0"))?,
                cuMemcpyDtoD: load_sym(lib, b"cuMemcpyDtoD_v2\0", Some(b"cuMemcpyDtoD\0"))?,
                cuMemsetD8: load_sym(lib, b"cuMemsetD8_v2\0", Some(b"cuMemsetD8\0"))?,
                cuMemsetD32: load_sym(lib, b"cuMemsetD32_v2\0", Some(b"cuMemsetD32\0"))?,
                cuModuleLoadData: load_sym(lib, b"cuModuleLoadData\0", None)?,
                cuModuleUnload: load_sym(lib, b"cuModuleUnload\0", None)?,
                cuModuleGetFunction: load_sym(lib, b"cuModuleGetFunction\0", None)?,
                cuLaunchKernel: load_sym(lib, b"cuLaunchKernel\0", None)?,
                cuStreamCreate: load_sym(lib, b"cuStreamCreate\0", None)?,
                cuStreamDestroy: load_sym(
                    lib,
                    b"cuStreamDestroy_v2\0",
                    Some(b"cuStreamDestroy\0"),
                )?,
                cuStreamSynchronize: load_sym(lib, b"cuStreamSynchronize\0", None)?,
                cuEventCreate: load_sym(lib, b"cuEventCreate\0", None)?,
                cuEventDestroy: load_sym(
                    lib,
                    b"cuEventDestroy_v2\0",
                    Some(b"cuEventDestroy\0"),
                )?,
                cuEventRecord: load_sym(lib, b"cuEventRecord\0", None)?,
                cuEventSynchronize: load_sym(lib, b"cuEventSynchronize\0", None)?,
                cuMemGetInfo: load_sym(lib, b"cuMemGetInfo_v2\0", Some(b"cuMemGetInfo\0"))?,
            })
        })();
        if loaded.is_none() {
            // SAFETY: `lib` was opened above and is not stored anywhere else.
            unsafe {
                libc::dlclose(lib);
            }
        }
        loaded
    })
    .as_ref()
}

#[cfg(target_os = "linux")]
struct CudaContextState {
    cu_ctx: CuContext,
    /// Owned `dptr -> byte_size` map for bounds validation and exact `HeliosVramLedger` release.
    allocations: HashMap<u64, u64>,
    modules: HashMap<u64, CuModule>,
    functions: HashMap<u64, CuFunction>,
    streams: HashMap<u64, CuStream>,
    events: HashMap<u64, CuEvent>,
}

#[cfg(target_os = "linux")]
// SAFETY: `CudaContextState` is exclusively accessed under `VmSession`'s mutex and `cuCtxSetCurrent` is called before every driver op.
unsafe impl Send for CudaContextState {}

#[cfg(target_os = "linux")]
impl CudaContextState {
    fn is_range_owned(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.allocations.iter().any(|(&base, &size)| {
            base <= addr && base.checked_add(size).is_some_and(|alloc_end| end <= alloc_end)
        })
    }
}

/// Output of a single CUDA RPC dispatch call.
pub struct CudaDispatchOutput {
    pub reply_payload: Vec<u8>,
    pub pressure_event: Option<VramPressureEvent>,
}

/// Per-VM CUDA session state sharing `HeliosVramLedger` with Vulkan.
pub struct CudaSessionDispatcher {
    vm_id: String,
    vram_ledger: Arc<HeliosVramLedger>,
    #[cfg(target_os = "linux")]
    initialized: bool,
    #[cfg(target_os = "linux")]
    next_id: u64,
    #[cfg(target_os = "linux")]
    contexts: HashMap<u64, CudaContextState>,
}

impl CudaSessionDispatcher {
    pub fn new(vm_id: String, vram_ledger: Arc<HeliosVramLedger>) -> Self {
        Self {
            vm_id,
            vram_ledger,
            #[cfg(target_os = "linux")]
            initialized: false,
            #[cfg(target_os = "linux")]
            next_id: 1,
            #[cfg(target_os = "linux")]
            contexts: HashMap::new(),
        }
    }

    /// Returns whether `libcuda.so.1` was successfully loaded on this host.
    pub fn is_driver_available() -> bool {
        #[cfg(target_os = "linux")]
        {
            cuda_api().is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    pub fn dispatch(
        &mut self,
        opcode: u16,
        payload: &[u8],
        status_block: Option<StatusBlockRef<'_>>,
    ) -> CudaDispatchOutput {
        let mut r = BinReader::new(payload);
        let req = match CudaRpcReq::decode(opcode, &mut r) {
            Ok(req) => req,
            Err(_) => {
                return Self::encode_resp(
                    CudaRpcResp::Status {
                        cu_result: CUDA_ERROR_INVALID_VALUE,
                    },
                    None,
                );
            }
        };

        #[cfg(target_os = "linux")]
        {
            let (resp, pressure) = self.handle_linux(req, status_block);
            Self::encode_resp(resp, pressure)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (req, status_block, &self.vm_id, &self.vram_ledger);
            Self::encode_resp(
                CudaRpcResp::Status {
                    cu_result: CUDA_ERROR_NO_DEVICE,
                },
                None,
            )
        }
    }

    fn encode_resp(
        resp: CudaRpcResp,
        pressure_event: Option<VramPressureEvent>,
    ) -> CudaDispatchOutput {
        let mut w = BinWriter::with_capacity(64);
        let _ = resp.encode(&mut w);
        CudaDispatchOutput {
            reply_payload: w.into_vec(),
            pressure_event,
        }
    }

    #[cfg(target_os = "linux")]
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    #[cfg(target_os = "linux")]
    fn handle_linux(
        &mut self,
        req: CudaRpcReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let Some(api) = cuda_api() else {
            return (
                CudaRpcResp::Status {
                    cu_result: CUDA_ERROR_NO_DEVICE,
                },
                None,
            );
        };

        match req {
            CudaRpcReq::Init { flags } => {
                // SAFETY: `cuInit` is a valid function pointer loaded from `libcuda.so.1`.
                let rc = unsafe { (api.cuInit)(flags) };
                if rc == CUDA_SUCCESS {
                    self.initialized = true;
                }
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::DeviceGetCount => {
                if !self.initialized {
                    // SAFETY: Lazily initialize CUDA driver if guest skipped explicit Init.
                    let _ = unsafe { (api.cuInit)(0) };
                    self.initialized = true;
                }
                let mut count: c_int = 0;
                // SAFETY: `count` is a valid stack `c_int`.
                let rc = unsafe { (api.cuDeviceGetCount)(&mut count) };
                (
                    CudaRpcResp::I32 {
                        cu_result: rc,
                        value: count,
                    },
                    None,
                )
            }
            CudaRpcReq::DeviceGetName { ordinal } => {
                let mut dev: CuDevice = 0;
                // SAFETY: `dev` is a valid stack output.
                let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::Name {
                            cu_result: rc,
                            name: String::new(),
                        },
                        None,
                    );
                }
                let mut buf = [0u8; 256];
                // SAFETY: `buf` is a 256-byte writable buffer for `cuDeviceGetName`.
                let rc = unsafe {
                    (api.cuDeviceGetName)(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev)
                };
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let name = String::from_utf8_lossy(&buf[..nul]).into_owned();
                (CudaRpcResp::Name { cu_result: rc, name }, None)
            }
            CudaRpcReq::DeviceTotalMem { ordinal } => {
                let mut dev: CuDevice = 0;
                // SAFETY: `dev` is a valid stack output.
                let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut bytes: usize = 0;
                // SAFETY: `bytes` is a valid stack `usize`.
                let rc = unsafe { (api.cuDeviceTotalMem)(&mut bytes, dev) };
                let capped = if let Some(snap) = self.vram_ledger.snapshot(&self.vm_id) {
                    (bytes as u64).min(snap.hard_limit_bytes)
                } else {
                    bytes as u64
                };
                (
                    CudaRpcResp::U64 {
                        cu_result: rc,
                        value: capped,
                    },
                    None,
                )
            }
            CudaRpcReq::DeviceGetAttribute { ordinal, attribute } => {
                let mut dev: CuDevice = 0;
                // SAFETY: `dev` is a valid stack output.
                let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::I32 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut val: c_int = 0;
                // SAFETY: `val` is a valid stack `c_int`.
                let rc = unsafe { (api.cuDeviceGetAttribute)(&mut val, attribute, dev) };
                (
                    CudaRpcResp::I32 {
                        cu_result: rc,
                        value: val,
                    },
                    None,
                )
            }
            CudaRpcReq::CtxCreate { ordinal, flags } => {
                if !self.initialized {
                    // SAFETY: Ensure driver is initialized before `cuDeviceGet`/`cuCtxCreate`.
                    let _ = unsafe { (api.cuInit)(0) };
                    self.initialized = true;
                }
                let mut dev: CuDevice = 0;
                // SAFETY: `dev` is a valid stack output.
                let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut ctx: CuContext = core::ptr::null_mut();
                // SAFETY: `ctx` is a valid output pointer for `cuCtxCreate`.
                let rc = unsafe { (api.cuCtxCreate)(&mut ctx, flags, dev) };
                if rc != CUDA_SUCCESS || ctx.is_null() {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: if rc == CUDA_SUCCESS {
                                CUDA_ERROR_INVALID_HANDLE
                            } else {
                                rc
                            },
                            value: 0,
                        },
                        None,
                    );
                }
                let id = self.alloc_id();
                self.contexts.insert(
                    id,
                    CudaContextState {
                        cu_ctx: ctx,
                        allocations: HashMap::new(),
                        modules: HashMap::new(),
                        functions: HashMap::new(),
                        streams: HashMap::new(),
                        events: HashMap::new(),
                    },
                );
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::CtxDestroy { ctx_id } => {
                let Some(state) = self.contexts.remove(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let rc = self.destroy_context_state(api, state, status_block);
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::CtxSynchronize { ctx_id } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `state.cu_ctx` is a valid CUDA context owned by this session.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuCtxSynchronize)()
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemAlloc { ctx_id, byte_size } => {
                if byte_size == 0 {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                            value: 0,
                        },
                        None,
                    );
                }
                let Some(cu_ctx) = self.contexts.get(&ctx_id).map(|c| c.cu_ctx) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                // Account strictly in shared `HeliosVramLedger` before allocating on the GPU.
                let reserve = match self
                    .vram_ledger
                    .try_reserve(&self.vm_id, byte_size, status_block)
                {
                    Ok(o) => o,
                    Err(_) => {
                        return (
                            CudaRpcResp::U64 {
                                cu_result: CUDA_ERROR_OUT_OF_MEMORY,
                                value: 0,
                            },
                            None,
                        );
                    }
                };
                let mut dptr: CuDevicePtr = 0;
                // SAFETY: `cu_ctx` is a valid context and `dptr` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemAlloc)(&mut dptr, byte_size as usize)
                    }
                };
                if rc != CUDA_SUCCESS {
                    let _ = self.vram_ledger.release(&self.vm_id, byte_size, status_block);
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                if let Some(state) = self.contexts.get_mut(&ctx_id) {
                    state.allocations.insert(dptr, byte_size);
                }
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: dptr,
                    },
                    reserve.pressure_event,
                )
            }
            CudaRpcReq::MemFree { ctx_id, dptr } => {
                let Some(state) = self.contexts.get_mut(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(byte_size) = state.allocations.remove(&dptr) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                };
                // SAFETY: `state.cu_ctx` is valid and `dptr` was allocated in this context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemFree)(dptr)
                    }
                };
                let _ = self.vram_ledger.release(&self.vm_id, byte_size, status_block);
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_dptr,
                data,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                if !state.is_range_owned(dst_dptr, data.len() as u64) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+data.len()` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemcpyHtoD)(dst_dptr, data.as_ptr().cast(), data.len())
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemcpyDtoH {
                ctx_id,
                src_dptr,
                byte_size,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            data: Vec::new(),
                        },
                        None,
                    );
                };
                if byte_size > MAX_CUDA_TRANSFER_BYTES || !state.is_range_owned(src_dptr, byte_size)
                {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                            data: Vec::new(),
                        },
                        None,
                    );
                }
                let mut data = vec![0u8; byte_size as usize];
                // SAFETY: `src_dptr..src_dptr+byte_size` is owned by this VM and `data` is writable.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemcpyDtoH)(data.as_mut_ptr().cast(), src_dptr, data.len())
                    }
                };
                if rc != CUDA_SUCCESS {
                    data.clear();
                }
                (CudaRpcResp::Data { cu_result: rc, data }, None)
            }
            CudaRpcReq::MemcpyDtoD {
                ctx_id,
                dst_dptr,
                src_dptr,
                byte_size,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                if !state.is_range_owned(dst_dptr, byte_size)
                    || !state.is_range_owned(src_dptr, byte_size)
                {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: Both `dst_dptr` and `src_dptr` ranges are owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemcpyDtoD)(dst_dptr, src_dptr, byte_size as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemsetD8 {
                ctx_id,
                dst_dptr,
                value,
                count,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                if !state.is_range_owned(dst_dptr, count) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+count` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemsetD8)(dst_dptr, value, count as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemsetD32 {
                ctx_id,
                dst_dptr,
                value,
                count,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(byte_len) = count.checked_mul(4) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                };
                if !state.is_range_owned(dst_dptr, byte_len) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+count*4` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemsetD32)(dst_dptr, value, count as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::ModuleLoadData { ctx_id, mut image } => {
                let Some(cu_ctx) = self.contexts.get(&ctx_id).map(|c| c.cu_ctx) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                // Ensure PTX strings are NUL-terminated while keeping cubin intact.
                if !image.ends_with(&[0]) {
                    image.push(0);
                }
                let mut module: CuModule = core::ptr::null_mut();
                // SAFETY: `image` is a valid buffer and `module` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuModuleLoadData)(&mut module, image.as_ptr().cast())
                    }
                };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let id = self.alloc_id();
                if let Some(state) = self.contexts.get_mut(&ctx_id) {
                    state.modules.insert(id, module);
                }
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::ModuleUnload { ctx_id, module_id } => {
                let Some(state) = self.contexts.get_mut(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(module) = state.modules.remove(&module_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `module` belongs to `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuModuleUnload)(module)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::ModuleGetFunction {
                ctx_id,
                module_id,
                name,
            } => {
                let Ok(cname) = CString::new(name) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                            value: 0,
                        },
                        None,
                    );
                };
                let Some((cu_ctx, module)) = self
                    .contexts
                    .get(&ctx_id)
                    .and_then(|c| c.modules.get(&module_id).map(|&m| (c.cu_ctx, m)))
                else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let mut func: CuFunction = core::ptr::null_mut();
                // SAFETY: `module` and `cname` are valid for `cuModuleGetFunction`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuModuleGetFunction)(&mut func, module, cname.as_ptr())
                    }
                };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let id = self.alloc_id();
                if let Some(state) = self.contexts.get_mut(&ctx_id) {
                    state.functions.insert(id, func);
                }
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::LaunchKernel {
                ctx_id,
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                stream_id,
                mut params,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(&func) = state.functions.get(&func_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let stream = if stream_id == 0 {
                    core::ptr::null_mut()
                } else if let Some(&s) = state.streams.get(&stream_id) {
                    s
                } else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let mut ptrs: Vec<*mut c_void> = params
                    .iter_mut()
                    .map(|p| p.as_mut_ptr().cast::<c_void>())
                    .collect();
                let params_ptr = if ptrs.is_empty() {
                    core::ptr::null_mut()
                } else {
                    ptrs.as_mut_ptr()
                };
                // SAFETY: `func` and `stream` belong to `state.cu_ctx`; `ptrs` points into live `params` buffers.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuLaunchKernel)(
                            func,
                            grid_dim[0],
                            grid_dim[1],
                            grid_dim[2],
                            block_dim[0],
                            block_dim[1],
                            block_dim[2],
                            shared_mem_bytes,
                            stream,
                            params_ptr,
                            core::ptr::null_mut(),
                        )
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::StreamCreate { ctx_id, flags } => {
                let Some(cu_ctx) = self.contexts.get(&ctx_id).map(|c| c.cu_ctx) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let mut stream: CuStream = core::ptr::null_mut();
                // SAFETY: `cu_ctx` is valid and `stream` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuStreamCreate)(&mut stream, flags)
                    }
                };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let id = self.alloc_id();
                if let Some(state) = self.contexts.get_mut(&ctx_id) {
                    state.streams.insert(id, stream);
                }
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::StreamDestroy { ctx_id, stream_id } => {
                let Some(state) = self.contexts.get_mut(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(stream) = state.streams.remove(&stream_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `stream` belongs to `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuStreamDestroy)(stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::StreamSynchronize { ctx_id, stream_id } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let stream = if stream_id == 0 {
                    core::ptr::null_mut()
                } else if let Some(&s) = state.streams.get(&stream_id) {
                    s
                } else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `stream` is either default stream (null) or owned by `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuStreamSynchronize)(stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventCreate { ctx_id, flags } => {
                let Some(cu_ctx) = self.contexts.get(&ctx_id).map(|c| c.cu_ctx) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let mut event: CuEvent = core::ptr::null_mut();
                // SAFETY: `cu_ctx` is valid and `event` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventCreate)(&mut event, flags)
                    }
                };
                if rc != CUDA_SUCCESS {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                let id = self.alloc_id();
                if let Some(state) = self.contexts.get_mut(&ctx_id) {
                    state.events.insert(id, event);
                }
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::EventDestroy { ctx_id, event_id } => {
                let Some(state) = self.contexts.get_mut(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(event) = state.events.remove(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` belongs to `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventDestroy)(event)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventRecord {
                ctx_id,
                event_id,
                stream_id,
            } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(&event) = state.events.get(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let stream = if stream_id == 0 {
                    core::ptr::null_mut()
                } else if let Some(&s) = state.streams.get(&stream_id) {
                    s
                } else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` and `stream` belong to `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventRecord)(event, stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventSynchronize { ctx_id, event_id } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let Some(&event) = state.events.get(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` belongs to `state.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventSynchronize)(event)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemGetInfo { ctx_id } => {
                let Some(state) = self.contexts.get(&ctx_id) else {
                    return (
                        CudaRpcResp::MemInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            free_bytes: 0,
                            total_bytes: 0,
                        },
                        None,
                    );
                };
                let mut free_host: usize = 0;
                let mut total_host: usize = 0;
                // SAFETY: `free_host` and `total_host` are stack outputs.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(state.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemGetInfo)(&mut free_host, &mut total_host)
                    }
                };
                let (free_bytes, total_bytes) =
                    if let Some(snap) = self.vram_ledger.snapshot(&self.vm_id) {
                        let vm_rem = snap.hard_limit_bytes.saturating_sub(snap.used_bytes);
                        (
                            (free_host as u64).min(vm_rem),
                            (total_host as u64).min(snap.hard_limit_bytes),
                        )
                    } else {
                        (free_host as u64, total_host as u64)
                    };
                (
                    CudaRpcResp::MemInfo {
                        cu_result: rc,
                        free_bytes,
                        total_bytes,
                    },
                    None,
                )
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn destroy_context_state(
        &self,
        api: &CudaDriverApi,
        state: CudaContextState,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> CuResult {
        // SAFETY: `state.cu_ctx` is owned by this session; destroy all child resources in strict reverse order.
        unsafe {
            let _ = (api.cuCtxSetCurrent)(state.cu_ctx);
            for (_, ev) in state.events {
                let _ = (api.cuEventDestroy)(ev);
            }
            for (_, st) in state.streams {
                let _ = (api.cuStreamDestroy)(st);
            }
            for (_, m) in state.modules {
                let _ = (api.cuModuleUnload)(m);
            }
            let mut freed_vram = 0u64;
            for (dptr, sz) in state.allocations {
                let _ = (api.cuMemFree)(dptr);
                freed_vram = freed_vram.saturating_add(sz);
            }
            if freed_vram > 0 {
                let _ = self
                    .vram_ledger
                    .release(&self.vm_id, freed_vram, status_block);
            }
            (api.cuCtxDestroy)(state.cu_ctx)
        }
    }
}

impl Drop for CudaSessionDispatcher {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(api) = cuda_api() {
            let drained: Vec<_> = self.contexts.drain().collect();
            for (_, state) in drained {
                let _ = self.destroy_context_state(api, state, None);
            }
        }
    }
}
