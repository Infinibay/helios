//! CUDA module loading, function discovery, and kernel launch handlers.

#[cfg(target_os = "linux")]
use super::driver_api::*;
#[cfg(target_os = "linux")]
use super::state::*;
#[cfg(target_os = "linux")]
use super::*;

#[cfg(target_os = "linux")]
impl CudaSessionDispatcher {
    pub(super) fn handle_modules_and_kernels(
        &self,
        api: &CudaDriverApi,
        req: CudaRpcReq,
        queue_id: u64,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (CudaRpcResp, Option<VramPressureEvent>) {
        let _ = (queue_id, status_block);
        match req {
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
                let Some(cu_func) = entry
                    .state
                    .lock()
                    .functions
                    .get(&func_id)
                    .map(|f| f.cu_func)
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
                    const CU_LAUNCH_PARAM_BUFFER_POINTER: *mut c_void =
                        std::ptr::without_provenance_mut(1);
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
            _ => unreachable!("dispatched to wrong CUDA handler module"),
        }
    }
}
