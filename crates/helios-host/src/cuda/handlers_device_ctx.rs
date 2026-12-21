//! CUDA init, device enumeration/properties, and context lifecycle handlers.

#[cfg(target_os = "linux")]
use super::driver_api::*;
#[cfg(target_os = "linux")]
use super::state::*;
#[cfg(target_os = "linux")]
use super::*;

#[cfg(target_os = "linux")]
impl CudaSessionDispatcher {
    pub(super) fn handle_device_and_context(
        &self,
        api: &CudaDriverApi,
        req: CudaRpcReq,
        queue_id: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let _ = (queue_id, status_block);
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
                    (api.cuDeviceGetName)(
                        buf.as_mut_ptr().cast::<c_char>(),
                        buf.len() as c_int,
                        dev,
                    )
                };
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let name = String::from_utf8_lossy(&buf[..nul]).into_owned();
                (
                    CudaRpcResp::Name {
                        cu_result: rc,
                        name,
                    },
                    None,
                )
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
                let rc =
                    unsafe { get_pci(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev) };
                let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                let name = String::from_utf8_lossy(&buf[..nul]).into_owned();
                (
                    CudaRpcResp::Name {
                        cu_result: rc,
                        name,
                    },
                    None,
                )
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
            _ => unreachable!("dispatched to wrong CUDA handler module"),
        }
    }
}
