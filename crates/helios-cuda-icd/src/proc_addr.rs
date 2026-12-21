//! Dynamic CUDA entry-point discovery (`cuGetProcAddress` / `cuGetProcAddress_v2`).

use crate::*;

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
