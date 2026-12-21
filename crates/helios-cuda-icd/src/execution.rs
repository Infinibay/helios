//! CUDA module loading, kernel launch, stream, and event entrypoints.

use crate::*;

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
                        let layout: Vec<(u32, u32)> = offsets.into_iter().zip(sizes).collect();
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
                    let bytes =
                        unsafe { std::slice::from_raw_parts(arg_ptr.cast::<u8>(), byte_len) };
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
