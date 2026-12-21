//! CUDA device enumeration, properties, UUID, PCI bus ID, and attribute entrypoints.

use crate::*;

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
