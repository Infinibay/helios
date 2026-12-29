//! Pipeline layouts, caches, and graphics/compute pipeline entrypoints.

mod graphics;

pub(crate) use graphics::*;

use super::*;

// ---------------------------------------------------------------------------
// Pipeline Layouts, Pipeline Caches, Graphics & Compute Pipelines
// ---------------------------------------------------------------------------

/// Strips flags that cannot be honored across Helios's zero-RTT async pipeline creation RPC:
/// - `DERIVATIVE`: `basePipelineHandle` is not forwarded across RPC.
/// - `FAIL_ON_PIPELINE_COMPILE_REQUIRED` / `EARLY_RETURN_ON_FAILURE`: Helios advertises
///   `pipelineCreationCacheControl = VK_FALSE`, and strips these flags as defense-in-depth so a
///   non-conformant caller never triggers a host-side cache-miss error that poisons the async handle.
#[inline]
pub(crate) fn sanitize_pipeline_create_flags(
    flags: vk::PipelineCreateFlags,
) -> vk::PipelineCreateFlags {
    flags
        & !(vk::PipelineCreateFlags::DERIVATIVE
            | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE)
}

/// 64-bit (`VK_KHR_maintenance5`) counterpart to [`sanitize_pipeline_create_flags`].
#[inline]
pub(crate) fn sanitize_pipeline_create_flags2(
    flags: vk::PipelineCreateFlags2KHR,
) -> vk::PipelineCreateFlags2KHR {
    flags
        & !(vk::PipelineCreateFlags2KHR::DERIVATIVE
            | vk::PipelineCreateFlags2KHR::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            | vk::PipelineCreateFlags2KHR::EARLY_RETURN_ON_FAILURE)
}

pub(crate) unsafe extern "system" fn vk_create_pipeline_layout(
    device: vk::Device,
    p_create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_layout: *mut vk::PipelineLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let layout_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineLayout, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let set_layouts: Vec<HeliosHandle> =
            if ci.set_layout_count > 0 && !ci.p_set_layouts.is_null() {
                // SAFETY: Caller supplies `set_layout_count` layouts.
                unsafe { slice::from_raw_parts(ci.p_set_layouts, ci.set_layout_count as usize) }
                    .iter()
                    .map(|l| HeliosHandle(l.as_raw()))
                    .collect()
            } else {
                Vec::new()
            };
        let push_constant_ranges =
            if ci.push_constant_range_count > 0 && !ci.p_push_constant_ranges.is_null() {
                // SAFETY: Caller supplies `push_constant_range_count` ranges.
                unsafe {
                    slice::from_raw_parts(
                        ci.p_push_constant_ranges,
                        ci.push_constant_range_count as usize,
                    )
                }
                .iter()
                .map(|r| PushConstantRangeDesc {
                    stage_flags: r.stage_flags.as_raw(),
                    offset: r.offset,
                    size: r.size,
                })
                .collect()
            } else {
                Vec::new()
            };

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &set_layouts);

        let req = CreatePipelineLayoutReq {
            layout_handle: layout_h,
            flags: ci.flags.as_raw(),
            set_layouts,
            push_constant_ranges,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_PIPELINE_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(layout_h, q_used, seq);
        // SAFETY: `p_pipeline_layout` checked non-null above.
        unsafe {
            *p_pipeline_layout = vk::PipelineLayout::from_raw(layout_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline_layout(
    device: vk::Device,
    pipeline_layout: vk::PipelineLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineLayout,
            OP_VK_DESTROY_PIPELINE_LAYOUT,
            pipeline_layout.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_pipeline_cache(
    device: vk::Device,
    p_create_info: *const vk::PipelineCacheCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_cache: *mut vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_cache.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let cache_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineCache, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // Security invariant (Spec 03 §4.2): Guest `pInitialData` raw bytes are NEVER sent to
        // the host Vulkan driver; send only the SHA-256 digest when non-empty so the host can
        // safely match a previously host-generated cache blob or its verified `PipelineCas`.
        let (has_initial_data, initial_data_sha256) =
            if ci.initial_data_size > 0 && !ci.p_initial_data.is_null() {
                // SAFETY: Caller guarantees `p_initial_data` points to `initial_data_size` readable bytes.
                let init_bytes = unsafe {
                    slice::from_raw_parts(ci.p_initial_data.cast::<u8>(), ci.initial_data_size)
                };
                (true, helios_proto::sha256_bytes(init_bytes))
            } else {
                (false, [0u8; 32])
            };
        let mut w = BinWriter::with_capacity(if has_initial_data { 48 } else { 16 });
        CreatePipelineCacheReq {
            cache_handle: cache_h,
            flags: ci.flags.as_raw(),
            has_initial_data,
            initial_data_sha256,
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_PIPELINE_CACHE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(cache_h, q, seq);
        // SAFETY: `p_pipeline_cache` checked non-null above.
        unsafe {
            *p_pipeline_cache = vk::PipelineCache::from_raw(cache_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline_cache(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineCache,
            OP_VK_DESTROY_PIPELINE_CACHE,
            pipeline_cache.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_get_pipeline_cache_data(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    p_data_size: *mut usize,
    p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_data_size.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[cache_h]);
        let size_only = p_data.is_null();
        // SAFETY: `p_data_size` checked non-null above.
        let cap = if size_only {
            0u32
        } else {
            (unsafe { *p_data_size }).min(u32::MAX as usize) as u32
        };
        let mut w = BinWriter::with_capacity(16);
        GetPipelineCacheDataReq {
            cache_handle: cache_h,
            max_bytes: cap,
            size_only,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_PIPELINE_CACHE_DATA,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetPipelineCacheDataResp::decode(&mut r) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if vr != vk::Result::SUCCESS && vr != vk::Result::INCOMPLETE {
            return vr;
        }
        if size_only {
            // SAFETY: `p_data_size` checked non-null above.
            unsafe {
                *p_data_size = resp.total_size as usize;
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies `*p_data_size` writable bytes in `p_data`.
        let out_cap = unsafe { *p_data_size };
        let n = out_cap.min(resp.data.len());
        unsafe {
            if n > 0 {
                ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
            }
            *p_data_size = n;
        }
        if vr == vk::Result::INCOMPLETE || n < resp.data.len() || (n as u64) < resp.total_size {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

pub(crate) unsafe extern "system" fn vk_merge_pipeline_caches(
    device: vk::Device,
    dst_cache: vk::PipelineCache,
    src_cache_count: u32,
    p_src_caches: *const vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if src_cache_count == 0 || p_src_caches.is_null() {
            return vk::Result::SUCCESS;
        }
        let dst_h = HeliosHandle(dst_cache.as_raw());
        // SAFETY: Caller supplies `src_cache_count` caches.
        let src_caches: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_src_caches, src_cache_count as usize) }
                .iter()
                .map(|c| HeliosHandle(c.as_raw()))
                .collect();
        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + src_caches.len());
        deps.push(dst_h);
        deps.extend_from_slice(&src_caches);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = MergePipelineCachesReq {
            dst_cache: dst_h,
            src_caches,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_MERGE_PIPELINE_CACHES,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(dst_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_create_compute_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` compute pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut descs = Vec::with_capacity(infos.len());
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        if !cache_h.is_null() {
            deps.push(cache_h);
        }

        for ci in infos {
            let pipe_h = {
                let mut h = dev.handles.lock();
                match h.alloc(HandleType::Pipeline, |qid| {
                    dev.transport.consumed_cmd_seq(qid)
                }) {
                    Some(handle) => handle,
                    None => {
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);
            let stage = match unsafe { encode_shader_stage(&dev, q, &ci.stage, &mut temp_modules) }
            {
                Ok(sd) => sd,
                Err(err) => {
                    destroy_temp_shader_modules(&dev, q, &temp_modules);
                    return err;
                }
            };
            let layout = HeliosHandle(ci.layout.as_raw());
            deps.push(stage.module);
            deps.push(layout);
            let clean_flags = sanitize_pipeline_create_flags(ci.flags);
            let flags2 = unsafe {
                find_pnext_const::<vk::PipelineCreateFlags2CreateInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
                )
                .map(|f2| sanitize_pipeline_create_flags2(f2.flags).as_raw())
                .unwrap_or(0)
            };
            descs.push(ComputePipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                flags2,
                stage,
                layout,
            });
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateComputePipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_COMPUTE_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for (i, ph) in handles_out.iter().enumerate() {
                h.stamp_origin(*ph, q_used, seq);
                // SAFETY: Caller supplies array of `create_info_count` outputs.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
                }
            }
        }
        destroy_temp_shader_modules(&dev, q, &temp_modules);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Pipeline,
            OP_VK_DESTROY_PIPELINE,
            pipeline.as_raw(),
        );
    });
}
