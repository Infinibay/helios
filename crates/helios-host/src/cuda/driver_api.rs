//! Dynamic `libcuda.so.1` FFI bindings loaded lazily on Linux hosts.

#[cfg(target_os = "linux")]
use std::ffi::{c_char, c_float, c_int, c_uint, c_void};
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

/// Maximum single DTOH/HTOD payload size accepted per RPC (64 MiB).
#[cfg(target_os = "linux")]
pub(super) const MAX_CUDA_TRANSFER_BYTES: u64 = 64 * 1024 * 1024;
#[cfg(target_os = "linux")]
pub(super) const MAX_KERNEL_PARAMS: usize = 256;
#[cfg(target_os = "linux")]
pub(super) const MAX_EXTRA_BUFFER_BYTES: usize = 65_536;

#[cfg(target_os = "linux")]
pub(super) type CuResult = u32;
#[cfg(target_os = "linux")]
pub(super) type CuDevice = c_int;
#[cfg(target_os = "linux")]
pub(super) type CuDevicePtr = u64;
#[cfg(target_os = "linux")]
pub(super) type CuContext = *mut c_void;
#[cfg(target_os = "linux")]
pub(super) type CuModule = *mut c_void;
#[cfg(target_os = "linux")]
pub(super) type CuFunction = *mut c_void;
#[cfg(target_os = "linux")]
pub(super) type CuStream = *mut c_void;
#[cfg(target_os = "linux")]
pub(super) type CuEvent = *mut c_void;

#[cfg(target_os = "linux")]
#[allow(non_snake_case)]
pub(super) struct CudaDriverApi {
    pub(super) _lib: *mut c_void,
    pub(super) cuInit: unsafe extern "C" fn(c_uint) -> CuResult,
    pub(super) cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub(super) cuDeviceGet: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub(super) cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub(super) cuDeviceTotalMem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,
    pub(super) cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub(super) cuDeviceGetUuid: Option<unsafe extern "C" fn(*mut u8, CuDevice) -> CuResult>,
    pub(super) cuDeviceGetPCIBusId:
        Option<unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult>,
    pub(super) cuCtxCreate: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    pub(super) cuCtxDestroy: unsafe extern "C" fn(CuContext) -> CuResult,
    pub(super) cuCtxSetCurrent: unsafe extern "C" fn(CuContext) -> CuResult,
    pub(super) cuCtxSynchronize: unsafe extern "C" fn() -> CuResult,
    pub(super) cuCtxGetLimit: Option<unsafe extern "C" fn(*mut usize, c_uint) -> CuResult>,
    pub(super) cuCtxSetLimit: Option<unsafe extern "C" fn(c_uint, usize) -> CuResult>,
    pub(super) cuCtxGetStreamPriorityRange:
        Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult>,
    pub(super) cuMemAlloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub(super) cuMemFree: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub(super) cuMemcpyHtoD: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    pub(super) cuMemcpyDtoH: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    pub(super) cuMemcpyDtoD: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize) -> CuResult,
    pub(super) cuMemcpyHtoDAsync:
        Option<unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult>,
    pub(super) cuMemcpyDtoHAsync:
        Option<unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult>,
    pub(super) cuMemcpyDtoDAsync:
        Option<unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult>,
    pub(super) cuMemsetD8: unsafe extern "C" fn(CuDevicePtr, u8, usize) -> CuResult,
    pub(super) cuMemsetD32: unsafe extern "C" fn(CuDevicePtr, c_uint, usize) -> CuResult,
    pub(super) cuModuleLoadData: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub(super) cuModuleUnload: unsafe extern "C" fn(CuModule) -> CuResult,
    pub(super) cuModuleGetFunction:
        unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub(super) cuFuncGetParamInfo:
        Option<unsafe extern "C" fn(CuFunction, usize, *mut usize, *mut usize) -> CuResult>,
    pub(super) cuLaunchKernel: unsafe extern "C" fn(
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
    pub(super) cuStreamCreate: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub(super) cuStreamDestroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub(super) cuStreamSynchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    pub(super) cuStreamWaitEvent:
        Option<unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult>,
    pub(super) cuStreamQuery: Option<unsafe extern "C" fn(CuStream) -> CuResult>,
    pub(super) cuEventCreate: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub(super) cuEventDestroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub(super) cuEventRecord: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub(super) cuEventSynchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub(super) cuEventQuery: Option<unsafe extern "C" fn(CuEvent) -> CuResult>,
    pub(super) cuEventElapsedTime:
        Option<unsafe extern "C" fn(*mut c_float, CuEvent, CuEvent) -> CuResult>,
    pub(super) cuMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,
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
    debug_assert_eq!(
        core::mem::size_of::<T>(),
        core::mem::size_of::<*mut c_void>()
    );
    // SAFETY: `T` is a C function pointer with identical representation to `*mut c_void`, verified non-null above.
    Some(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

#[cfg(target_os = "linux")]
pub(super) fn cuda_api() -> Option<&'static CudaDriverApi> {
    static API: OnceLock<Option<CudaDriverApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: `dlopen` of standard system library `"libcuda.so.1"` with `RTLD_NOW | RTLD_LOCAL`.
        let lib =
            unsafe { libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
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
                cuDeviceGetUuid: load_sym(lib, b"cuDeviceGetUuid_v2\0", Some(b"cuDeviceGetUuid\0")),
                cuDeviceGetPCIBusId: load_sym(lib, b"cuDeviceGetPCIBusId\0", None),
                cuCtxCreate: load_sym(lib, b"cuCtxCreate_v2\0", Some(b"cuCtxCreate\0"))?,
                cuCtxDestroy: load_sym(lib, b"cuCtxDestroy_v2\0", Some(b"cuCtxDestroy\0"))?,
                cuCtxSetCurrent: load_sym(lib, b"cuCtxSetCurrent\0", None)?,
                cuCtxSynchronize: load_sym(lib, b"cuCtxSynchronize\0", None)?,
                cuCtxGetLimit: load_sym(lib, b"cuCtxGetLimit\0", None),
                cuCtxSetLimit: load_sym(lib, b"cuCtxSetLimit\0", None),
                cuCtxGetStreamPriorityRange: load_sym(lib, b"cuCtxGetStreamPriorityRange\0", None),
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
                cuEventDestroy: load_sym(lib, b"cuEventDestroy_v2\0", Some(b"cuEventDestroy\0"))?,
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
