//! CUDA device/host memory allocation, transfers, memset, and meminfo entrypoints.

use crate::*;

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
pub unsafe extern "system" fn cuMemAlloc(dptr: *mut CuDevicePtrV1, byte_size: c_uint) -> CuResult {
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
    let stored = {
        let mut guard = state_lock().lock();
        if let Some(ref mut st) = *guard {
            if st.initialized {
                st.host_allocs.insert(ptr as usize, layout);
                true
            } else {
                false
            }
        } else {
            false
        }
    };
    if !stored {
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
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || {
        alloc_host_pinned(pp, byte_size)
    })
}

#[no_mangle]
pub unsafe extern "system" fn cuMemAllocHost(pp: *mut *mut c_void, byte_size: c_uint) -> CuResult {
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
    ffi_guard(CUDA_ERROR_OUT_OF_MEMORY, || {
        alloc_host_pinned(pp, byte_size)
    })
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
            if !st.initialized {
                return CUDA_ERROR_NOT_INITIALIZED;
            }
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
        memcpy_htod_impl(
            dst_device as CuDevicePtr,
            src_host,
            byte_count as usize,
            None,
        )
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
        memcpy_dtoh_impl(
            dst_host,
            src_device as CuDevicePtr,
            byte_count as usize,
            None,
        )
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
    unsafe {
        cuMemcpyDtoD_v2(
            dst_device as CuDevicePtr,
            src_device as CuDevicePtr,
            byte_count as usize,
        )
    }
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
pub unsafe extern "system" fn cuMemsetD8_v2(dst_device: CuDevicePtr, uc: u8, n: usize) -> CuResult {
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
pub unsafe extern "system" fn cuMemsetD8(dst_device: CuDevicePtrV1, uc: u8, n: c_uint) -> CuResult {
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
