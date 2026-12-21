//! CUDA stream and event lifecycle/synchronization handlers.

#[cfg(target_os = "linux")]
use super::driver_api::*;
#[cfg(target_os = "linux")]
use super::*;
#[cfg(target_os = "linux")]
use std::ffi::c_float;

#[cfg(target_os = "linux")]
impl CudaSessionDispatcher {
    pub(super) fn handle_streams_and_events(
        &self,
        api: &CudaDriverApi,
        req: CudaRpcReq,
        queue_id: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let _ = (queue_id, status_block);
        match req {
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
                    let (Some(&se), Some(&ee)) =
                        (st.events.get(&start_event_id), st.events.get(&end_event_id))
                    else {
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
            _ => unreachable!("dispatched to wrong CUDA handler module"),
        }
    }
}
