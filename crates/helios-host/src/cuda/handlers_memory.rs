//! CUDA memory allocation, transfers, memset, and meminfo handlers.

#[cfg(target_os = "linux")]
use super::driver_api::*;
#[cfg(target_os = "linux")]
use super::*;

#[cfg(target_os = "linux")]
impl CudaSessionDispatcher {
    pub(super) fn handle_memory(
        &self,
        api: &CudaDriverApi,
        req: CudaRpcReq,
        queue_id: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let _ = (queue_id, status_block);
        match req {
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
                let reserve =
                    match self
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
                if !entry
                    .state
                    .lock()
                    .is_range_owned(dst_dptr, data.len() as u64)
                {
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
                (
                    CudaRpcResp::Data {
                        cu_result: rc,
                        data,
                    },
                    None,
                )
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
                    if byte_size > MAX_CUDA_TRANSFER_BYTES
                        || !st.is_range_owned(src_dptr, byte_size)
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
                (
                    CudaRpcResp::Data {
                        cu_result: rc,
                        data,
                    },
                    None,
                )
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
            _ => unreachable!("dispatched to wrong CUDA handler module"),
        }
    }
}
