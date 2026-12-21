//! Unified Host CUDA Driver API Dispatcher (`0x0A01..=0x0A28`, Specs 02 & 05).
//!
//! Dynamically loads `libcuda.so.1` via `dlopen` on Linux when an NVIDIA driver is present,
//! returning `CUDA_ERROR_NO_DEVICE` gracefully on AMD/Intel/CPU or non-Linux hosts.
//! All `cuMemAlloc` / `cuMemFree` allocations are strictly accounted in the shared
//! `HeliosVramLedger` alongside Vulkan `DEVICE_LOCAL` VRAM, validated for pointer bounds,
//! isolated per owning SHM queue, and synchronized without holding a global session mutex.

use crate::vram_ledger::HeliosVramLedger;
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::cuda::{
    CudaRpcReq, CudaRpcResp, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_NO_DEVICE, CUDA_ERROR_OUT_OF_MEMORY, CUDA_SUCCESS,
};
use helios_proto::events::VramPressureEvent;
use helios_shm::StatusBlockRef;
#[cfg(target_os = "linux")]
use parking_lot::{Mutex, RwLock};
#[cfg(target_os = "linux")]
use std::collections::HashMap;
#[cfg(target_os = "linux")]
use std::ffi::{c_char, c_float, c_int, c_uint, c_void, CString};
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

/// Maximum single DTOH/HTOD payload size accepted per RPC (64 MiB).
#[cfg(target_os = "linux")]
const MAX_CUDA_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;
#[cfg(target_os = "linux")]
const MAX_KERNEL_PARAMS: usize = 256;
#[cfg(target_os = "linux")]
const MAX_EXTRA_BUFFER_BYTES: usize = 65_536;

#[cfg(target_os = "linux")]
type CuResult = u32;
#[cfg(target_os = "linux")]
type CuDevice = c_int;
#[cfg(target_os = "linux")]
type CuDevicePtr = u64;
#[cfg(target_os = "linux")]
type CuContext = *mut c_void;
#[cfg(target_os = "linux")]
type CuModule = *mut c_void;
#[cfg(target_os = "linux")]
type CuFunction = *mut c_void;
#[cfg(target_os = "linux")]
type CuStream = *mut c_void;
#[cfg(target_os = "linux")]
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
    cuDeviceGetUuid: Option<unsafe extern "C" fn(*mut u8, CuDevice) -> CuResult>,
    cuDeviceGetPCIBusId: Option<unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult>,
    cuCtxCreate: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    cuCtxDestroy: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    cuCtxGetLimit: Option<unsafe extern "C" fn(*mut usize, c_uint) -> CuResult>,
    cuCtxSetLimit: Option<unsafe extern "C" fn(c_uint, usize) -> CuResult>,
    cuCtxGetStreamPriorityRange: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult>,
    cuMemAlloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    cuMemcpyHtoD: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    cuMemcpyDtoD: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    cuMemcpyHtoDAsync:
        Option<unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult>,
    cuMemcpyDtoHAsync:
        Option<unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult>,
    cuMemcpyDtoDAsync:
        Option<unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult>,
    cuMemsetD8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    cuMemsetD32: unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult,
    cuModuleLoadData: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuFuncGetParamInfo:
        Option<unsafe extern "C" fn(CuFunction, usize, *mut usize, *mut usize) -> CuResult>,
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
    cuStreamWaitEvent: Option<unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult>,
    cuStreamQuery: Option<unsafe extern "C" fn(CuStream) -> CuResult>,
    cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    cuEventDestroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    cuEventQuery: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    cuEventElapsedTime: Option<unsafe extern "C" fn(*mut c_float, CuEvent, CuEvent) -> CuResult>,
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
                cuDeviceGetUuid: load_sym(
                    lib,
                    b"cuDeviceGetUuid_v2\0",
                    Some(b"cuDeviceGetUuid\0"),
                ),
                cuDeviceGetPCIBusId: load_sym(lib, b"cuDeviceGetPCIBusId\0", None),
                cuCtxCreate: load_sym(lib, b"cuCtxCreate_v2\0", Some(b"cuCtxCreate\0"))?,
                cuCtxDestroy: load_sym(lib, b"cuCtxDestroy_v2\0", Some(b"cuCtxDestroy\0"))?,
                cuCtxSetCurrent: load_sym(lib, b"cuCtxSetCurrent\0", None)?,
                cuCtxSynchronize: load_sym(lib, b"cuCtxSynchronize\0", None)?,
                cuCtxGetLimit: load_sym(lib, b"cuCtxGetLimit\0", None),
                cuCtxSetLimit: load_sym(lib, b"cuCtxSetLimit\0", None),
                cuCtxGetStreamPriorityRange: load_sym(
                    lib,
                    b"cuCtxGetStreamPriorityRange\0",
                    None,
                ),
                cuMemAlloc: load_sym(lib, b"cuMemAlloc_v2\0", Some(b"cuMemAlloc\0"))?,
                cuMemFree: load_sym(lib, b"cuMemFree_v2\0", Some(b"cuMemFree\0"))?,
                cuMemcpyHtoD: load_sym(lib, b"cuMemcpyHtoD_v2\0", Some(b"cuMemcpyHtoD\0"))?,
                cuMemcpyDtoH: load_sym(lib, b"cuMemcpyDtoH_v2\0", Some(b"cuMemcpyDtoH\0"))?,
                cuMemcpyDtoD: load_sym(lib, b"cuMemcpyDtoD_v2\0", Some(b"cuMemcpyDtoD\0"))?,
                cuMemcpyHtoDAsync: load_sym(
                    lib,
                    b"cuMemcpyHtoDAsync_v2\0",
                    Some(b"cuMemcpyHtoDAsync\0"),
                ),
                cuMemcpyDtoHAsync: load_sym(
                    lib,
                    b"cuMemcpyDtoHAsync_v2\0",
                    Some(b"cuMemcpyDtoHAsync\0"),
                ),
                cuMemcpyDtoDAsync: load_sym(
                    lib,
                    b"cuMemcpyDtoDAsync_v2\0",
                    Some(b"cuMemcpyDtoDAsync\0"),
                ),
                cuMemsetD8: load_sym(lib, b"cuMemsetD8_v2\0", Some(b"cuMemsetD8\0"))?,
                cuMemsetD32: load_sym(lib, b"cuMemsetD32_v2\0", Some(b"cuMemsetD32\0"))?,
                cuModuleLoadData: load_sym(lib, b"cuModuleLoadData\0", None)?,
                cuModuleUnload: load_sym(lib, b"cuModuleUnload\0", None)?,
                cuModuleGetFunction: load_sym(lib, b"cuModuleGetFunction\0", None)?,
                cuFuncGetParamInfo: load_sym(lib, b"cuFuncGetParamInfo\0", None),
                cuLaunchKernel: load_sym(lib, b"cuLaunchKernel\0", None)?,
                cuStreamCreate: load_sym(lib, b"cuStreamCreate\0", None)?,
                cuStreamDestroy: load_sym(
                    lib,
                    b"cuStreamDestroy_v2\0",
                    Some(b"cuStreamDestroy\0"),
                )?,
                cuStreamSynchronize: load_sym(lib, b"cuStreamSynchronize\0", None)?,
                cuStreamWaitEvent: load_sym(lib, b"cuStreamWaitEvent\0", None),
                cuStreamQuery: load_sym(lib, b"cuStreamQuery\0", None),
                cuEventCreate: load_sym(lib, b"cuEventCreate\0", None)?,
                cuEventDestroy: load_sym(
                    lib,
                    b"cuEventDestroy_v2\0",
                    Some(b"cuEventDestroy\0"),
                )?,
                cuEventRecord: load_sym(lib, b"cuEventRecord\0", None)?,
                cuEventSynchronize: load_sym(lib, b"cuEventSynchronize\0", None)?,
                cuEventQuery: load_sym(lib, b"cuEventQuery\0", None),
                cuEventElapsedTime: load_sym(lib, b"cuEventElapsedTime\0", None),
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
struct CudaFunctionEntry {
    module_id: u64,
    cu_func: CuFunction,
    /// Optional parameter sizes queried via `cuFuncGetParamInfo` (CUDA 12.3+).
    param_sizes: Option<Vec<usize>>,
}

#[cfg(target_os = "linux")]
struct CudaContextState {
    /// Owned `dptr -> byte_size` map for bounds validation and exact `HeliosVramLedger` release.
    allocations: HashMap<u64, u64>,
    modules: HashMap<u64, CuModule>,
    functions: HashMap<u64, CudaFunctionEntry>,
    streams: HashMap<u64, CuStream>,
    events: HashMap<u64, CuEvent>,
}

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

/// Per-context handle entry with an `alive` RwLock so blocking `cu*Synchronize` waits
/// never hold the global CUDA registry or `VmSession` mutex, while `CtxDestroy` / reclaim
/// waits cleanly for any in-flight synchronize before destroying the native `CUcontext`.
#[cfg(target_os = "linux")]
struct CudaContextEntry {
    owner_group_id: u64,
    cu_ctx: CuContext,
    alive: RwLock<bool>,
    state: Mutex<CudaContextState>,
}

#[cfg(target_os = "linux")]
// SAFETY: `CudaContextEntry` synchronizes all mutations via `state` and lifetime via `alive`,
// and `cuCtxSetCurrent` binds `cu_ctx` to the calling thread before every CUDA driver call.
unsafe impl Send for CudaContextEntry {}
#[cfg(target_os = "linux")]
// SAFETY: Concurrent access is synchronized via `alive` RwLock and `state` Mutex.
unsafe impl Sync for CudaContextEntry {}

#[cfg(target_os = "linux")]
struct CudaRegistry {
    initialized: bool,
    next_id: u64,
    contexts: HashMap<u64, Arc<CudaContextEntry>>,
}

#[cfg(target_os = "linux")]
impl CudaRegistry {
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}

/// Output of a single CUDA RPC dispatch call.
pub struct CudaDispatchOutput {
    pub reply_payload: Vec<u8>,
    pub pressure_event: Option<VramPressureEvent>,
}

/// CUDA error code when a guest requests a device ordinal outside its assigned GPU(s).
#[cfg(target_os = "linux")]
const CUDA_ERROR_INVALID_DEVICE: u32 = 101;

/// Per-VM CUDA session state sharing `HeliosVramLedger` with Vulkan.
/// Uses fine-grained internal locking so blocking synchronizations never block sibling queues.
pub struct CudaSessionDispatcher {
    vm_id: String,
    vram_ledger: Arc<HeliosVramLedger>,
    /// Optional `(gpu_index, vulkan_device_uuid)` binding this VM strictly to its assigned GPU
    /// so multi-GPU or mixed-vendor hosts never expose another tenant's CUDA device.
    #[cfg(target_os = "linux")]
    assigned_gpu: Option<(u32, [u8; 16])>,
    #[cfg(target_os = "linux")]
    registry: Mutex<CudaRegistry>,
}

impl CudaSessionDispatcher {
    pub fn new(vm_id: String, vram_ledger: Arc<HeliosVramLedger>) -> Self {
        Self::with_assigned_gpu(vm_id, vram_ledger, None)
    }

    pub fn with_assigned_gpu(
        vm_id: String,
        vram_ledger: Arc<HeliosVramLedger>,
        assigned_gpu: Option<(u32, [u8; 16])>,
    ) -> Self {
        #[cfg(not(target_os = "linux"))]
        let _ = assigned_gpu;
        Self {
            vm_id,
            vram_ledger,
            #[cfg(target_os = "linux")]
            assigned_gpu,
            #[cfg(target_os = "linux")]
            registry: Mutex::new(CudaRegistry {
                initialized: false,
                next_id: 1,
                contexts: HashMap::new(),
            }),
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

    /// Reclaims all CUDA contexts (and their allocations, modules, functions, streams, events)
    /// owned by `owner_group_id`, releasing their VRAM in `HeliosVramLedger`.
    pub fn reclaim_for_group(&self, owner_group_id: u64, status_block: Option<StatusBlockRef<'_>>) {
        #[cfg(target_os = "linux")]
        {
            let victims: Vec<Arc<CudaContextEntry>> = {
                let mut reg = self.registry.lock();
                let ids: Vec<u64> = reg
                    .contexts
                    .iter()
                    .filter_map(|(&id, entry)| (entry.owner_group_id == owner_group_id).then_some(id))
                    .collect();
                ids.into_iter()
                    .filter_map(|id| reg.contexts.remove(&id))
                    .collect()
            };
            if let Some(api) = cuda_api() {
                for entry in victims {
                    let _ = self.destroy_context_entry(api, &entry, status_block);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (owner_group_id, status_block);
        }
    }

    /// Reclaims all CUDA contexts across all queues (called during session teardown).
    pub fn destroy_all(&self, status_block: Option<StatusBlockRef<'_>>) {
        #[cfg(target_os = "linux")]
        {
            let victims: Vec<Arc<CudaContextEntry>> = {
                let mut reg = self.registry.lock();
                reg.contexts.drain().map(|(_, v)| v).collect()
            };
            if let Some(api) = cuda_api() {
                for entry in victims {
                    let _ = self.destroy_context_entry(api, &entry, status_block);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = status_block;
        }
    }

    pub fn dispatch(
        &self,
        opcode: u16,
        owner_group_id: u64,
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
            let (resp, pressure) = self.handle_linux(req, owner_group_id, status_block);
            Self::encode_resp(resp, pressure)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (req, owner_group_id, status_block, &self.vm_id, &self.vram_ledger);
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
    fn get_owned_ctx(&self, ctx_id: u64, owner_group_id: u64) -> Option<Arc<CudaContextEntry>> {
        let reg = self.registry.lock();
        let entry = reg.contexts.get(&ctx_id)?;
        if entry.owner_group_id != owner_group_id {
            return None;
        }
        Some(Arc::clone(entry))
    }

    #[cfg(target_os = "linux")]
    fn ensure_initialized(&self, api: &CudaDriverApi) {
        let mut reg = self.registry.lock();
        if !reg.initialized {
            // SAFETY: Lazily initialize CUDA driver if guest skipped explicit `cuInit`.
            let _ = unsafe { (api.cuInit)(0) };
            reg.initialized = true;
        }
    }

    #[cfg(target_os = "linux")]
    fn query_func_param_layout(
        api: &CudaDriverApi,
        cu_ctx: CuContext,
        cu_func: CuFunction,
    ) -> Option<(Vec<u32>, Vec<u32>)> {
        let get_info = api.cuFuncGetParamInfo?;
        // SAFETY: `cu_ctx` and `cu_func` are valid CUDA handles.
        unsafe {
            if (api.cuCtxSetCurrent)(cu_ctx) != CUDA_SUCCESS {
                return None;
            }
        }
        let mut offsets = Vec::new();
        let mut sizes = Vec::new();
        for idx in 0..MAX_KERNEL_PARAMS {
            let mut off: usize = 0;
            let mut sz: usize = 0;
            // SAFETY: `cu_func` is valid and `off`/`sz` are stack outputs.
            let rc = unsafe { get_info(cu_func, idx, &mut off, &mut sz) };
            if rc != CUDA_SUCCESS {
                break;
            }
            let Ok(off_u32) = u32::try_from(off) else {
                break;
            };
            let Ok(sz_u32) = u32::try_from(sz) else {
                break;
            };
            offsets.push(off_u32);
            sizes.push(sz_u32);
        }
        Some((offsets, sizes))
    }

    #[cfg(target_os = "linux")]
    fn resolve_assigned_cuda_device(&self, api: &CudaDriverApi) -> Result<Option<CuDevice>, CuResult> {
        let Some((fallback_idx, target_uuid)) = self.assigned_gpu else {
            return Ok(None);
        };
        let mut count: c_int = 0;
        // SAFETY: `count` is a valid stack `c_int`.
        let rc = unsafe { (api.cuDeviceGetCount)(&mut count) };
        if rc != CUDA_SUCCESS {
            return Err(rc);
        }
        if count <= 0 {
            return Ok(None);
        }
        if let Some(get_uuid) = api.cuDeviceGetUuid {
            if target_uuid != [0u8; 16] {
                for host_ord in 0..count {
                    let mut dev: CuDevice = 0;
                    // SAFETY: `dev` is a valid stack output.
                    if unsafe { (api.cuDeviceGet)(&mut dev, host_ord) } == CUDA_SUCCESS {
                        let mut uuid = [0u8; 16];
                        // SAFETY: `uuid` is a 16-byte writable buffer matching `CUuuid`.
                        if unsafe { get_uuid(uuid.as_mut_ptr(), dev) } == CUDA_SUCCESS
                            && uuid == target_uuid
                        {
                            return Ok(Some(dev));
                        }
                    }
                }
                // Assigned GPU is not a CUDA device (e.g. AMD/Intel GPU on a mixed-vendor host).
                return Ok(None);
            }
        }
        if (fallback_idx as c_int) < count {
            let mut dev: CuDevice = 0;
            // SAFETY: `dev` is a valid stack output.
            let rc = unsafe { (api.cuDeviceGet)(&mut dev, fallback_idx as c_int) };
            if rc == CUDA_SUCCESS {
                return Ok(Some(dev));
            }
            return Err(rc);
        }
        Ok(None)
    }

    #[cfg(target_os = "linux")]
    fn resolve_guest_ordinal(&self, api: &CudaDriverApi, ordinal: i32) -> Result<CuDevice, CuResult> {
        if self.assigned_gpu.is_some() {
            if ordinal != 0 {
                return Err(CUDA_ERROR_INVALID_DEVICE);
            }
            return match self.resolve_assigned_cuda_device(api)? {
                Some(dev) => Ok(dev),
                None => Err(CUDA_ERROR_NO_DEVICE),
            };
        }
        let mut dev: CuDevice = 0;
        // SAFETY: `dev` is a valid stack output.
        let rc = unsafe { (api.cuDeviceGet)(&mut dev, ordinal) };
        if rc == CUDA_SUCCESS {
            Ok(dev)
        } else {
            Err(rc)
        }
    }

    #[cfg(target_os = "linux")]
    fn handle_linux(
        &self,
        req: CudaRpcReq,
        queue_id: u64,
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
                    self.registry.lock().initialized = true;
                }
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::DeviceGetCount => {
                self.ensure_initialized(api);
                if self.assigned_gpu.is_some() {
                    let (rc, count) = match self.resolve_assigned_cuda_device(api) {
                        Ok(Some(_)) => (CUDA_SUCCESS, 1),
                        Ok(None) => (CUDA_SUCCESS, 0),
                        Err(err_rc) => (err_rc, 0),
                    };
                    return (
                        CudaRpcResp::I32 {
                            cu_result: rc,
                            value: count,
                        },
                        None,
                    );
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
                self.ensure_initialized(api);
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::Name {
                                cu_result: rc,
                                name: String::new(),
                            },
                            None,
                        );
                    }
                };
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
                self.ensure_initialized(api);
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::U64 {
                                cu_result: rc,
                                value: 0,
                            },
                            None,
                        );
                    }
                };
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
                self.ensure_initialized(api);
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::I32 {
                                cu_result: rc,
                                value: 0,
                            },
                            None,
                        );
                    }
                };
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
            CudaRpcReq::DeviceGetUuid { ordinal } => {
                self.ensure_initialized(api);
                let Some(get_uuid) = api.cuDeviceGetUuid else {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            data: Vec::new(),
                        },
                        None,
                    );
                };
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::Data {
                                cu_result: rc,
                                data: Vec::new(),
                            },
                            None,
                        );
                    }
                };
                let mut uuid = [0u8; 16];
                // SAFETY: `uuid` is a 16-byte writable buffer matching `CUuuid`.
                let rc = unsafe { get_uuid(uuid.as_mut_ptr(), dev) };
                (
                    CudaRpcResp::Data {
                        cu_result: rc,
                        data: if rc == CUDA_SUCCESS {
                            uuid.to_vec()
                        } else {
                            Vec::new()
                        },
                    },
                    None,
                )
            }
            CudaRpcReq::DeviceGetPciBusId { ordinal } => {
                self.ensure_initialized(api);
                let Some(get_pci) = api.cuDeviceGetPCIBusId else {
                    return (
                        CudaRpcResp::Name {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            name: String::new(),
                        },
                        None,
                    );
                };
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::Name {
                                cu_result: rc,
                                name: String::new(),
                            },
                            None,
                        );
                    }
                };
                let mut buf = [0u8; 64];
                // SAFETY: `buf` is a 64-byte writable buffer for `cuDeviceGetPCIBusId`.
                let rc = unsafe {
                    get_pci(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev)
                };
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let name = String::from_utf8_lossy(&buf[..nul]).into_owned();
                (CudaRpcResp::Name { cu_result: rc, name }, None)
            }
            CudaRpcReq::CtxCreate { ordinal, flags } => {
                self.ensure_initialized(api);
                let dev = match self.resolve_guest_ordinal(api, ordinal) {
                    Ok(dev) => dev,
                    Err(rc) => {
                        return (
                            CudaRpcResp::U64 {
                                cu_result: rc,
                                value: 0,
                            },
                            None,
                        );
                    }
                };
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
                let mut reg = self.registry.lock();
                let id = reg.alloc_id();
                reg.contexts.insert(
                    id,
                    Arc::new(CudaContextEntry {
                        owner_group_id: queue_id,
                        cu_ctx: ctx,
                        alive: RwLock::new(true),
                        state: Mutex::new(CudaContextState {
                            allocations: HashMap::new(),
                            modules: HashMap::new(),
                            functions: HashMap::new(),
                            streams: HashMap::new(),
                            events: HashMap::new(),
                        }),
                    }),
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
                let entry = {
                    let mut reg = self.registry.lock();
                    if reg
                        .contexts
                        .get(&ctx_id)
                        .is_some_and(|e| e.owner_group_id == queue_id)
                    {
                        reg.contexts.remove(&ctx_id)
                    } else {
                        None
                    }
                };
                let Some(entry) = entry else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let rc = self.destroy_context_entry(api, &entry, status_block);
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::CtxSynchronize { ctx_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // Hold ONLY the per-context `alive` read lock across blocking `cuCtxSynchronize`!
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                // SAFETY: `entry.cu_ctx` stays alive for the duration of the `alive` read guard.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuCtxSynchronize)()
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::CtxGetLimit { ctx_id, limit } => {
                let Some(get_limit) = api.cuCtxGetLimit else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            value: 0,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut val: usize = 0;
                // SAFETY: `entry.cu_ctx` is live under `alive` guard and `val` is a stack output.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        get_limit(&mut val, limit)
                    }
                };
                (
                    CudaRpcResp::U64 {
                        cu_result: rc,
                        value: val as u64,
                    },
                    None,
                )
            }
            CudaRpcReq::CtxSetLimit {
                ctx_id,
                limit,
                value,
            } => {
                let Some(set_limit) = api.cuCtxSetLimit else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                // SAFETY: `entry.cu_ctx` is live under `alive` guard.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        set_limit(limit, value as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::CtxGetStreamPriorityRange { ctx_id } => {
                let Some(get_range) = api.cuCtxGetStreamPriorityRange else {
                    return (
                        CudaRpcResp::I32Pair {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            a: 0,
                            b: 0,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::I32Pair {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            a: 0,
                            b: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::I32Pair {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            a: 0,
                            b: 0,
                        },
                        None,
                    );
                }
                let mut least: c_int = 0;
                let mut greatest: c_int = 0;
                // SAFETY: `entry.cu_ctx` is live under `alive` guard.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        get_range(&mut least, &mut greatest)
                    }
                };
                (
                    CudaRpcResp::I32Pair {
                        cu_result: rc,
                        a: least,
                        b: greatest,
                    },
                    None,
                )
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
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
                // SAFETY: `entry.cu_ctx` is live under `alive` guard and `dptr` is a stack output.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemAlloc)(&mut dptr, byte_size as usize)
                    }
                };
                if rc != CUDA_SUCCESS {
                    let _ = self
                        .vram_ledger
                        .release(&self.vm_id, byte_size, status_block);
                    return (
                        CudaRpcResp::U64 {
                            cu_result: rc,
                            value: 0,
                        },
                        None,
                    );
                }
                entry.state.lock().allocations.insert(dptr, byte_size);
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: dptr,
                    },
                    reserve.pressure_event,
                )
            }
            CudaRpcReq::MemFree { ctx_id, dptr } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(byte_size) = entry.state.lock().allocations.remove(&dptr) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                };
                // SAFETY: `entry.cu_ctx` is live and `dptr` was allocated in this context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemFree)(dptr)
                    }
                };
                let _ = self
                    .vram_ledger
                    .release(&self.vm_id, byte_size, status_block);
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemcpyHtoD {
                ctx_id,
                dst_dptr,
                data,
            } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                if !entry.state.lock().is_range_owned(dst_dptr, data.len() as u64) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+data.len()` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemcpyHtoD)(dst_dptr, data.as_ptr().cast(), data.len())
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemcpyHtoDAsync {
                ctx_id,
                dst_dptr,
                stream_id,
                data,
            } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let stream = {
                    let st = entry.state.lock();
                    if !st.is_range_owned(dst_dptr, data.len() as u64) {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                            },
                            None,
                        );
                    }
                    if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    }
                };
                // SAFETY: `data` stays alive through the synchronous copy or stream sync so
                // `cuMemcpyHtoDAsync` cannot read freed host memory after this RPC returns.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else if let Some(async_fn) = api.cuMemcpyHtoDAsync {
                        let r = async_fn(dst_dptr, data.as_ptr().cast(), data.len(), stream);
                        if r == CUDA_SUCCESS {
                            (api.cuStreamSynchronize)(stream)
                        } else {
                            r
                        }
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            data: Vec::new(),
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            data: Vec::new(),
                        },
                        None,
                    );
                }
                if byte_size > MAX_CUDA_TRANSFER_BYTES
                    || !entry.state.lock().is_range_owned(src_dptr, byte_size)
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
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
            CudaRpcReq::MemcpyDtoHAsync {
                ctx_id,
                src_dptr,
                stream_id,
                byte_size,
            } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            data: Vec::new(),
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Data {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            data: Vec::new(),
                        },
                        None,
                    );
                }
                let stream = {
                    let st = entry.state.lock();
                    if byte_size > MAX_CUDA_TRANSFER_BYTES || !st.is_range_owned(src_dptr, byte_size)
                    {
                        return (
                            CudaRpcResp::Data {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                                data: Vec::new(),
                            },
                            None,
                        );
                    }
                    if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Data {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                                data: Vec::new(),
                            },
                            None,
                        );
                    }
                };
                let mut data = vec![0u8; byte_size as usize];
                // SAFETY: `data` stays pinned until `cuStreamSynchronize` finishes.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else if let Some(async_fn) = api.cuMemcpyDtoHAsync {
                        let r = async_fn(data.as_mut_ptr().cast(), src_dptr, data.len(), stream);
                        if r == CUDA_SUCCESS {
                            (api.cuStreamSynchronize)(stream)
                        } else {
                            r
                        }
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                {
                    let st = entry.state.lock();
                    if !st.is_range_owned(dst_dptr, byte_size)
                        || !st.is_range_owned(src_dptr, byte_size)
                    {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                            },
                            None,
                        );
                    }
                }
                // SAFETY: Both `dst_dptr` and `src_dptr` ranges are owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemcpyDtoD)(dst_dptr, src_dptr, byte_size as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::MemcpyDtoDAsync {
                ctx_id,
                dst_dptr,
                src_dptr,
                stream_id,
                byte_size,
            } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let stream = {
                    let st = entry.state.lock();
                    if !st.is_range_owned(dst_dptr, byte_size)
                        || !st.is_range_owned(src_dptr, byte_size)
                    {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                            },
                            None,
                        );
                    }
                    if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    }
                };
                // SAFETY: Both ranges and `stream` are owned by `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else if let Some(async_fn) = api.cuMemcpyDtoDAsync {
                        async_fn(dst_dptr, src_dptr, byte_size as usize, stream)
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                if !entry.state.lock().is_range_owned(dst_dptr, count) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+count` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(byte_len) = count.checked_mul(4) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                };
                if !entry.state.lock().is_range_owned(dst_dptr, byte_len) {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                // SAFETY: `dst_dptr..dst_dptr+count*4` is verified owned by this VM context.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuMemsetD32)(dst_dptr, value, count as usize)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::ModuleLoadData { ctx_id, mut image } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
                if image.is_empty() {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                            value: 0,
                        },
                        None,
                    );
                }
                // Ensure PTX text is NUL-terminated without corrupting binary ELF/fatbin headers.
                let is_elf = image.starts_with(b"\x7fELF");
                let is_fatbin = image.len() >= 4
                    && matches!(
                        u32::from_le_bytes([image[0], image[1], image[2], image[3]]),
                        0xBA55_ED50 | 0x1EE5_5A01
                    );
                if !is_elf && !is_fatbin && !image.ends_with(&[0]) {
                    image.push(0);
                }
                let mut module: CuModule = core::ptr::null_mut();
                // SAFETY: `image` is a valid buffer and `module` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let id = self.registry.lock().alloc_id();
                entry.state.lock().modules.insert(id, module);
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::ModuleUnload { ctx_id, module_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let module = {
                    let mut st = entry.state.lock();
                    let Some(m) = st.modules.remove(&module_id) else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    // Evict all child `CUfunction` handles belonging to this module to prevent UAF!
                    st.functions.retain(|_, f| f.module_id != module_id);
                    m
                };
                // SAFETY: `module` belongs to `entry.cu_ctx` and all child handles are evicted.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
                let Some(&module) = entry.state.lock().modules.get(&module_id) else {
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
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let param_sizes = Self::query_func_param_layout(api, entry.cu_ctx, func)
                    .map(|(_, sizes)| sizes.into_iter().map(|s| s as usize).collect());
                let id = self.registry.lock().alloc_id();
                entry.state.lock().functions.insert(
                    id,
                    CudaFunctionEntry {
                        module_id,
                        cu_func: func,
                        param_sizes,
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
            CudaRpcReq::FuncGetParamInfo { ctx_id, func_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::ParamInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            offsets: Vec::new(),
                            sizes: Vec::new(),
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::ParamInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            offsets: Vec::new(),
                            sizes: Vec::new(),
                        },
                        None,
                    );
                }
                let Some(cu_func) = entry.state.lock().functions.get(&func_id).map(|f| f.cu_func)
                else {
                    return (
                        CudaRpcResp::ParamInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            offsets: Vec::new(),
                            sizes: Vec::new(),
                        },
                        None,
                    );
                };
                match Self::query_func_param_layout(api, entry.cu_ctx, cu_func) {
                    Some((offsets, sizes)) => (
                        CudaRpcResp::ParamInfo {
                            cu_result: CUDA_SUCCESS,
                            offsets,
                            sizes,
                        },
                        None,
                    ),
                    None => (
                        CudaRpcResp::ParamInfo {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            offsets: Vec::new(),
                            sizes: Vec::new(),
                        },
                        None,
                    ),
                }
            }
            CudaRpcReq::LaunchKernel {
                ctx_id,
                func_id,
                grid_dim,
                block_dim,
                shared_mem_bytes,
                stream_id,
                params,
                mut extra_buffer,
            } => {
                if params.len() > MAX_KERNEL_PARAMS || extra_buffer.len() > MAX_EXTRA_BUFFER_BYTES {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_VALUE,
                        },
                        None,
                    );
                }
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let (func, expected_sizes, stream) = {
                    let st = entry.state.lock();
                    let Some(f) = st.functions.get(&func_id) else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    let stream = if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    (f.cu_func, f.param_sizes.clone(), stream)
                };

                if !extra_buffer.is_empty() {
                    // Packed parameter buffer path (`CU_LAUNCH_PARAM_BUFFER_POINTER` / `SIZE`).
                    const CU_LAUNCH_PARAM_END: *mut c_void = core::ptr::null_mut();
                    const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void = std::ptr::without_provenance_mut(1);
                    const CU_LAUNCH_PARAM_BUFFER_SIZE: *mut c_void = 2usize as *mut c_void;
                    // Copy into 16-byte-aligned backing storage so vector/u64 fields are aligned.
                    let words = extra_buffer.len().div_ceil(16);
                    let mut aligned_buf = vec![0u128; words.max(1)];
                    let aligned_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_buf);
                    aligned_bytes[..extra_buffer.len()].copy_from_slice(&extra_buffer);
                    let mut buf_size: usize = extra_buffer.len();
                    extra_buffer.clear();
                    let mut extra: [*mut c_void; 5] = [
                        CU_LAUNCH_PARAM_BUFFER_POINTER,
                        aligned_bytes.as_mut_ptr().cast::<c_void>(),
                        CU_LAUNCH_PARAM_BUFFER_SIZE,
                        (&mut buf_size as *mut usize).cast::<c_void>(),
                        CU_LAUNCH_PARAM_END,
                    ];
                    // SAFETY: `func` and `stream` belong to `entry.cu_ctx`; `aligned_buf` and `buf_size` live across call.
                    let rc = unsafe {
                        let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                                core::ptr::null_mut(),
                                extra.as_mut_ptr(),
                            )
                        }
                    };
                    return (CudaRpcResp::Status { cu_result: rc }, None);
                }

                // `kernelParams` path: validate param count & sizes against `cuFuncGetParamInfo`
                // (when available) and copy every parameter into 16-byte-aligned storage so
                // `libcuda` never reads out-of-bounds or unaligned memory.
                if let Some(ref exp) = expected_sizes {
                    if params.len() < exp.len() {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                            },
                            None,
                        );
                    }
                    for (i, &req_sz) in exp.iter().enumerate() {
                        if params[i].len() < req_sz {
                            return (
                                CudaRpcResp::Status {
                                    cu_result: CUDA_ERROR_INVALID_VALUE,
                                },
                                None,
                            );
                        }
                    }
                }
                let mut aligned_params: Vec<Vec<u128>> = Vec::with_capacity(params.len());
                for p in &params {
                    if p.is_empty() || p.len() > 4096 {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_VALUE,
                            },
                            None,
                        );
                    }
                    let mut slot = vec![0u128; p.len().div_ceil(16).max(1)];
                    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut slot);
                    bytes[..p.len()].copy_from_slice(p);
                    aligned_params.push(slot);
                }
                let mut ptrs: Vec<*mut c_void> = aligned_params
                    .iter_mut()
                    .map(|slot| slot.as_mut_ptr().cast::<c_void>())
                    .collect();
                let params_ptr = if ptrs.is_empty() {
                    core::ptr::null_mut()
                } else {
                    ptrs.as_mut_ptr()
                };
                // SAFETY: `func` and `stream` belong to `entry.cu_ctx`; `ptrs` point to live 16B-aligned buffers.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut stream: CuStream = core::ptr::null_mut();
                // SAFETY: `entry.cu_ctx` is live and `stream` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let id = self.registry.lock().alloc_id();
                entry.state.lock().streams.insert(id, stream);
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::StreamDestroy { ctx_id, stream_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(stream) = entry.state.lock().streams.remove(&stream_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `stream` belongs to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuStreamDestroy)(stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::StreamSynchronize { ctx_id, stream_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let stream = if stream_id == 0 {
                    core::ptr::null_mut()
                } else if let Some(&s) = entry.state.lock().streams.get(&stream_id) {
                    s
                } else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `stream` is live under `alive` read guard; registry & state locks are released.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuStreamSynchronize)(stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::StreamWaitEvent {
                ctx_id,
                stream_id,
                event_id,
                flags,
            } => {
                let Some(wait_ev) = api.cuStreamWaitEvent else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let (stream, event) = {
                    let st = entry.state.lock();
                    let stream = if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    let Some(&event) = st.events.get(&event_id) else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    (stream, event)
                };
                // SAFETY: `stream` and `event` belong to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        wait_ev(stream, event, flags)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::StreamQuery { ctx_id, stream_id } => {
                let Some(query_fn) = api.cuStreamQuery else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let stream = if stream_id == 0 {
                    core::ptr::null_mut()
                } else if let Some(&s) = entry.state.lock().streams.get(&stream_id) {
                    s
                } else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `stream` belongs to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        query_fn(stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventCreate { ctx_id, flags } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::U64 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0,
                        },
                        None,
                    );
                }
                let mut event: CuEvent = core::ptr::null_mut();
                // SAFETY: `entry.cu_ctx` is live and `event` is a stack output pointer.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let id = self.registry.lock().alloc_id();
                entry.state.lock().events.insert(id, event);
                (
                    CudaRpcResp::U64 {
                        cu_result: CUDA_SUCCESS,
                        value: id,
                    },
                    None,
                )
            }
            CudaRpcReq::EventDestroy { ctx_id, event_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(event) = entry.state.lock().events.remove(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` belongs to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let (event, stream) = {
                    let st = entry.state.lock();
                    let Some(&event) = st.events.get(&event_id) else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    let stream = if stream_id == 0 {
                        core::ptr::null_mut()
                    } else if let Some(&s) = st.streams.get(&stream_id) {
                        s
                    } else {
                        return (
                            CudaRpcResp::Status {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                            },
                            None,
                        );
                    };
                    (event, stream)
                };
                // SAFETY: `event` and `stream` belong to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventRecord)(event, stream)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventSynchronize { ctx_id, event_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(&event) = entry.state.lock().events.get(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` is live under `alive` read guard; registry & state locks are released.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        (api.cuEventSynchronize)(event)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventQuery { ctx_id, event_id } => {
                let Some(query_fn) = api.cuEventQuery else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                }
                let Some(&event) = entry.state.lock().events.get(&event_id) else {
                    return (
                        CudaRpcResp::Status {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                        },
                        None,
                    );
                };
                // SAFETY: `event` belongs to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        query_fn(event)
                    }
                };
                (CudaRpcResp::Status { cu_result: rc }, None)
            }
            CudaRpcReq::EventElapsedTime {
                ctx_id,
                start_event_id,
                end_event_id,
            } => {
                let Some(elapsed_fn) = api.cuEventElapsedTime else {
                    return (
                        CudaRpcResp::F32 {
                            cu_result: CUDA_ERROR_NOT_SUPPORTED,
                            value: 0.0,
                        },
                        None,
                    );
                };
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::F32 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0.0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::F32 {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            value: 0.0,
                        },
                        None,
                    );
                }
                let (start_ev, end_ev) = {
                    let st = entry.state.lock();
                    let (Some(&se), Some(&ee)) = (
                        st.events.get(&start_event_id),
                        st.events.get(&end_event_id),
                    ) else {
                        return (
                            CudaRpcResp::F32 {
                                cu_result: CUDA_ERROR_INVALID_HANDLE,
                                value: 0.0,
                            },
                            None,
                        );
                    };
                    (se, ee)
                };
                let mut ms: c_float = 0.0;
                // SAFETY: `start_ev` and `end_ev` belong to `entry.cu_ctx`.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
                    if s != CUDA_SUCCESS {
                        s
                    } else {
                        elapsed_fn(&mut ms, start_ev, end_ev)
                    }
                };
                (
                    CudaRpcResp::F32 {
                        cu_result: rc,
                        value: ms,
                    },
                    None,
                )
            }
            CudaRpcReq::MemGetInfo { ctx_id } => {
                let Some(entry) = self.get_owned_ctx(ctx_id, queue_id) else {
                    return (
                        CudaRpcResp::MemInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            free_bytes: 0,
                            total_bytes: 0,
                        },
                        None,
                    );
                };
                let alive = entry.alive.read();
                if !*alive {
                    return (
                        CudaRpcResp::MemInfo {
                            cu_result: CUDA_ERROR_INVALID_HANDLE,
                            free_bytes: 0,
                            total_bytes: 0,
                        },
                        None,
                    );
                }
                let mut free_host: usize = 0;
                let mut total_host: usize = 0;
                // SAFETY: `free_host` and `total_host` are stack outputs.
                let rc = unsafe {
                    let s = (api.cuCtxSetCurrent)(entry.cu_ctx);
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
    fn destroy_context_entry(
        &self,
        api: &CudaDriverApi,
        entry: &CudaContextEntry,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> CuResult {
        // Acquire exclusive write lock on `alive` so any in-flight `cu*Synchronize` finishes first.
        let mut alive = entry.alive.write();
        if !*alive {
            return CUDA_SUCCESS;
        }
        *alive = false;
        let mut st = entry.state.lock();
        // SAFETY: `entry.cu_ctx` is owned by this session and no concurrent waiters remain.
        unsafe {
            let _ = (api.cuCtxSetCurrent)(entry.cu_ctx);
            for (_, ev) in st.events.drain() {
                let _ = (api.cuEventDestroy)(ev);
            }
            for (_, s) in st.streams.drain() {
                let _ = (api.cuStreamDestroy)(s);
            }
            st.functions.clear();
            for (_, m) in st.modules.drain() {
                let _ = (api.cuModuleUnload)(m);
            }
            let mut freed_vram = 0u64;
            for (dptr, sz) in st.allocations.drain() {
                let _ = (api.cuMemFree)(dptr);
                freed_vram = freed_vram.saturating_add(sz);
            }
            if freed_vram > 0 {
                let _ = self
                    .vram_ledger
                    .release(&self.vm_id, freed_vram, status_block);
            }
            (api.cuCtxDestroy)(entry.cu_ctx)
        }
    }
}

impl Drop for CudaSessionDispatcher {
    fn drop(&mut self) {
        self.destroy_all(None);
    }
}
