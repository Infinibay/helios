//! CUDA context lifecycle, thread-local context stack, and primary context entrypoints.

use crate::*;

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
pub unsafe extern "system" fn cuCtxGetApiVersion(ctx: CuContext, version: *mut c_uint) -> CuResult {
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
            if !st.initialized {
                return CUDA_ERROR_NOT_INITIALIZED;
            }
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
            if !st.initialized {
                return CUDA_ERROR_NOT_INITIALIZED;
            }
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
        if !st.initialized {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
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
        if !st.initialized {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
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
            if !st.initialized {
                return CUDA_ERROR_NOT_INITIALIZED;
            }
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
