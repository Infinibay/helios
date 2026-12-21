//! Pipeline layouts, caches, and graphics/compute pipeline compilation.

use super::pipeline_compile::*;
use super::*;
use helios_proto::vulkan::GetPipelineCacheDataResp;

fn validate_spec_map_entries(
    entries: &[helios_proto::vulkan::SpecializationMapEntryDesc],
    spec_data_len: usize,
) -> bool {
    entries.iter().all(|e| {
        (e.offset as usize)
            .checked_add(e.size as usize)
            .is_some_and(|end| end <= spec_data_len)
    })
}

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Pipeline Layouts, Pipeline Caches & Graphics/Compute Pipelines
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_pipeline_layout(
        &mut self,
        req: CreatePipelineLayoutReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut set_layouts = Vec::with_capacity(req.set_layouts.len());
        for &lh in &req.set_layouts {
            match self.descriptor_set_layouts.get(lh) {
                Ok(&l) => set_layouts.push(l),
                Err(e) => {
                    let _ = self
                        .pipeline_layouts
                        .insert_poisoned(req.layout_handle, e.vk_result());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("unknown descriptor set layout in PipelineLayout: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        let push_ranges: Vec<vk::PushConstantRange> = req
            .push_constant_ranges
            .iter()
            .map(|p| vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::from_raw(p.stage_flags),
                offset: p.offset,
                size: p.size,
            })
            .collect();
        let ci = vk::PipelineLayoutCreateInfo::default()
            .flags(vk::PipelineLayoutCreateFlags::from_raw(req.flags))
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        // SAFETY: `set_layouts` and `push_ranges` remain live across `create_pipeline_layout`.
        match unsafe { self.device.create_pipeline_layout(&ci, None) } {
            Ok(vk_pl) => {
                if let Err(e) = self.pipeline_layouts.insert(req.layout_handle, vk_pl) {
                    // SAFETY: Clean up pipeline layout on slab insert failure.
                    unsafe {
                        self.device.destroy_pipeline_layout(vk_pl, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_LAYOUT,
                        req.layout_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreatePipelineLayout slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .pipeline_layouts
                    .insert_poisoned(req.layout_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_PIPELINE_LAYOUT,
                    req.layout_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreatePipelineLayout failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_create_pipeline_cache(
        &mut self,
        req: CreatePipelineCacheReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Security invariant (Spec 03 §4.2): NEVER ingest guest pInitialData; seed ONLY from trusted host PipelineCas!
        let host_seed = self.pipeline_cas.read_initial_data();
        let ci = vk::PipelineCacheCreateInfo::default()
            .flags(vk::PipelineCacheCreateFlags::from_raw(req.flags))
            .initial_data(&host_seed);
        // SAFETY: `host_seed` was produced exclusively by the trusted host Vulkan driver.
        match unsafe { self.device.create_pipeline_cache(&ci, None) } {
            Ok(vk_pc) => {
                if let Err(e) = self.pipeline_caches.insert(req.cache_handle, vk_pc) {
                    // SAFETY: Clean up pipeline cache on slab insert failure.
                    unsafe {
                        self.device.destroy_pipeline_cache(vk_pc, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_PIPELINE_CACHE,
                        req.cache_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreatePipelineCache slab insert failed: {e:?}"),
                        status_block,
                    );
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .pipeline_caches
                    .insert_poisoned(req.cache_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_PIPELINE_CACHE,
                    req.cache_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreatePipelineCache failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_merge_pipeline_caches(
        &mut self,
        req: MergePipelineCachesReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(&dst) = self.pipeline_caches.get(req.dst_cache) {
            let mut srcs = Vec::with_capacity(req.src_caches.len());
            for &sh in &req.src_caches {
                if let Ok(&sc) = self.pipeline_caches.get(sh) {
                    srcs.push(sc);
                }
            }
            if !srcs.is_empty() {
                // SAFETY: `dst` and `srcs` belong to `self.device`.
                let _ = unsafe { self.device.merge_pipeline_caches(dst, &srcs) };
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_pipeline_cache_data(
        &self,
        req: GetPipelineCacheDataReq,
    ) -> DispatchOutcome {
        let Ok(&cache) = self.pipeline_caches.get(req.cache_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown pipeline cache handle",
            );
        };
        // SAFETY: `cache` belongs to `self.device`.
        match unsafe { self.device.get_pipeline_cache_data(cache) } {
            Ok(mut data) => {
                // Opportunistically feed newly compiled pipelines into cross-VM PipelineCas.
                let _ = self.pipeline_cas.store_host_generated_blob(&data);
                // Keep guest wire replies safely within the SHM H2G bulk arena max slice
                // (1 MiB on canonical 4 MiB/queue 50/50 split). Because the host already
                // persists the full native binary blob in `self.pipeline_cas`, returning an
                // empty guest cache blob when the native cache exceeds the wire cap is 100%
                // Vulkan-spec compliant and never truncates or overflows H2G bulk transport.
                const MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES: usize = 768 * 1024;
                if data.len() > MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES {
                    log::debug!(
                        "vkGetPipelineCacheData blob ({} bytes) exceeds guest H2G wire cap ({}); persisted in host PipelineCas",
                        data.len(),
                        MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES
                    );
                    data.clear();
                } else if req.max_bytes > 0 && data.len() > req.max_bytes as usize {
                    data.truncate(req.max_bytes as usize);
                }
                let mut w = BinWriter::new();
                let _ = GetPipelineCacheDataResp { vk_result: 0, data }.encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            Err(e) => DispatchOutcome::err_reply(
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkGetPipelineCacheData failed: {e:?}"),
            ),
        }
    }

    pub(crate) fn handle_create_compute_pipelines(
        &mut self,
        req: CreateComputePipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let cache = if req.pipeline_cache.is_null() {
            self.shared_pipeline_cache
        } else {
            self.pipeline_caches
                .get(req.pipeline_cache)
                .copied()
                .unwrap_or(self.shared_pipeline_cache)
        };

        for desc in req.pipelines {
            let Ok(sh) = self.shader_modules.get(desc.stage.module) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown shader module in CreateComputePipelines",
                    status_block,
                );
            };
            let vk_module = sh.vk_module;
            let Ok(&layout) = self.pipeline_layouts.get(desc.layout) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown pipeline layout in CreateComputePipelines",
                    status_block,
                );
            };
            if !validate_spec_map_entries(&desc.stage.spec_map_entries, desc.stage.spec_data.len())
            {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::MalformedPayload,
                    "specialization map entry offset + size exceeds spec_data",
                    status_block,
                );
            }

            match compile_compute_pipeline_raw(&self.device, cache, vk_module, layout, &desc) {
                Ok(vk_pipe) => {
                    if let Err(e) = self.pipelines.insert(desc.pipeline_handle, vk_pipe) {
                        // SAFETY: Clean up created pipeline on slab insert failure.
                        unsafe {
                            self.device.destroy_pipeline(vk_pipe, None);
                        }
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_COMPUTE_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateComputePipelines slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                }
                Err(e) => {
                    let _ = self
                        .pipelines
                        .insert_poisoned(desc.pipeline_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateComputePipelines failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    /// Unlocked compute pipeline compilation: resolves handles under `dev_mutex`, drops
    /// `dev_mutex` while invoking `vkCreateComputePipelines` (caller holds `pipeline_dep_lock.read()`),
    /// then re-locks to insert created handles.
    pub(crate) fn handle_create_compute_pipelines_with_mutex(
        dev_mutex: &parking_lot::Mutex<VmVkDevice>,
        req: CreateComputePipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (vk_dev, cache, resolved) = {
            let mut dev = dev_mutex.lock();
            if dev.is_device_lost() {
                return dev.device_lost_outcome(wants_reply);
            }
            let cache = if req.pipeline_cache.is_null() {
                dev.shared_pipeline_cache
            } else {
                dev.pipeline_caches
                    .get(req.pipeline_cache)
                    .copied()
                    .unwrap_or(dev.shared_pipeline_cache)
            };
            let mut resolved = Vec::with_capacity(req.pipelines.len());
            for desc in req.pipelines {
                let Ok(sh) = dev.shader_modules.get(desc.stage.module) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown shader module in CreateComputePipelines",
                        status_block,
                    );
                };
                let vk_module = sh.vk_module;
                let Ok(&layout) = dev.pipeline_layouts.get(desc.layout) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown pipeline layout in CreateComputePipelines",
                        status_block,
                    );
                };
                if !validate_spec_map_entries(
                    &desc.stage.spec_map_entries,
                    desc.stage.spec_data.len(),
                ) {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_COMPUTE_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "specialization map entry offset + size exceeds spec_data",
                        status_block,
                    );
                }
                resolved.push((vk_module, layout, desc));
            }
            (std::sync::Arc::clone(&dev.device), cache, resolved)
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (vk_module, layout, desc) in &resolved {
            match compile_compute_pipeline_raw(&vk_dev, cache, *vk_module, *layout, desc) {
                Ok(vk_pipe) => compiled.push((desc.pipeline_handle, vk_pipe)),
                Err(e) => {
                    first_err = Some((desc.pipeline_handle, e));
                    break;
                }
            }
        }

        let mut dev = dev_mutex.lock();
        if let Some((bad_handle, e)) = first_err {
            for (_, p) in compiled {
                // SAFETY: Clean up compiled pipelines before returning error.
                unsafe {
                    dev.device.destroy_pipeline(p, None);
                }
            }
            let _ = dev.pipelines.insert_poisoned(bad_handle, e.as_raw());
            return dev.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_COMPUTE_PIPELINES,
                bad_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkCreateComputePipelines failed: {e:?}"),
                status_block,
            );
        }
        let mut iter = compiled.into_iter();
        while let Some((h, vk_pipe)) = iter.next() {
            if let Err(e) = dev.pipelines.insert(h, vk_pipe) {
                // SAFETY: Clean up this and any remaining uninserted pipelines.
                unsafe {
                    dev.device.destroy_pipeline(vk_pipe, None);
                    for (_, rem) in iter {
                        dev.device.destroy_pipeline(rem, None);
                    }
                }
                return dev.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_COMPUTE_PIPELINES,
                    h,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateComputePipelines slab insert failed: {e:?}"),
                    status_block,
                );
            }
        }
        dev.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_create_graphics_pipelines(
        &mut self,
        req: CreateGraphicsPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let cache = if req.pipeline_cache.is_null() {
            self.shared_pipeline_cache
        } else {
            self.pipeline_caches
                .get(req.pipeline_cache)
                .copied()
                .unwrap_or(self.shared_pipeline_cache)
        };
        let pipe_caps = self.graphics_pipeline_caps();

        for desc in req.pipelines {
            let Ok(&layout) = self.pipeline_layouts.get(desc.layout) else {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "unknown pipeline layout in CreateGraphicsPipelines",
                    status_block,
                );
            };
            let render_pass = if desc.render_pass.is_null() {
                vk::RenderPass::null()
            } else {
                match self.render_passes.get(desc.render_pass) {
                    Ok(&rp) => rp,
                    Err(e) => {
                        let _ = self
                            .pipelines
                            .insert_poisoned(desc.pipeline_handle, e.vk_result());
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("unknown render pass in CreateGraphicsPipelines: {e:?}"),
                            status_block,
                        );
                    }
                }
            };

            let mut stage_modules: Vec<vk::ShaderModule> = Vec::with_capacity(desc.stages.len());
            for s in &desc.stages {
                let Ok(sh) = self.shader_modules.get(s.module) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown shader module in CreateGraphicsPipelines",
                        status_block,
                    );
                };
                if !validate_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "specialization map entry offset + size exceeds spec_data",
                        status_block,
                    );
                }
                stage_modules.push(sh.vk_module);
            }
            let raster_samples = desc.rasterization_samples.max(1);
            let min_sample_mask_words = raster_samples.div_ceil(32) as usize;
            if !desc.sample_mask.is_empty() && desc.sample_mask.len() < min_sample_mask_words {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    desc.pipeline_handle,
                    err,
                    HeliosErrorCode::MalformedPayload,
                    "pSampleMask length smaller than ceil(rasterizationSamples / 32)",
                    status_block,
                );
            }

            match compile_graphics_pipeline_raw(
                &self.device,
                cache,
                layout,
                render_pass,
                &stage_modules,
                pipe_caps,
                &desc,
            ) {
                Ok(vk_pipe) => {
                    if let Err(e) = self.pipelines.insert(desc.pipeline_handle, vk_pipe) {
                        // SAFETY: Clean up created pipeline on slab insert failure.
                        unsafe {
                            self.device.destroy_pipeline(vk_pipe, None);
                        }
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateGraphicsPipelines slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                }
                Err(e) => {
                    let _ = self
                        .pipelines
                        .insert_poisoned(desc.pipeline_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateGraphicsPipelines failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    /// Unlocked graphics pipeline compilation: resolves handles under `dev_mutex`, drops
    /// `dev_mutex` while invoking `vkCreateGraphicsPipelines` (caller holds `pipeline_dep_lock.read()`),
    /// then re-locks to insert created handles.
    pub(crate) fn handle_create_graphics_pipelines_with_mutex(
        dev_mutex: &parking_lot::Mutex<VmVkDevice>,
        req: CreateGraphicsPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (vk_dev, cache, pipe_caps, resolved) = {
            let mut dev = dev_mutex.lock();
            if dev.is_device_lost() {
                return dev.device_lost_outcome(wants_reply);
            }
            let cache = if req.pipeline_cache.is_null() {
                dev.shared_pipeline_cache
            } else {
                dev.pipeline_caches
                    .get(req.pipeline_cache)
                    .copied()
                    .unwrap_or(dev.shared_pipeline_cache)
            };
            let pipe_caps = dev.graphics_pipeline_caps();
            let mut resolved = Vec::with_capacity(req.pipelines.len());
            for desc in req.pipelines {
                let Ok(&layout) = dev.pipeline_layouts.get(desc.layout) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown pipeline layout in CreateGraphicsPipelines",
                        status_block,
                    );
                };
                let render_pass = if desc.render_pass.is_null() {
                    vk::RenderPass::null()
                } else {
                    match dev.render_passes.get(desc.render_pass) {
                        Ok(&rp) => rp,
                        Err(e) => {
                            let _ = dev
                                .pipelines
                                .insert_poisoned(desc.pipeline_handle, e.vk_result());
                            return dev.fail_or_poison(
                                wants_reply,
                                seq_id,
                                queue_id,
                                op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                                desc.pipeline_handle,
                                e.vk_result(),
                                HeliosErrorCode::InvalidHandle,
                                format!("unknown render pass in CreateGraphicsPipelines: {e:?}"),
                                status_block,
                            );
                        }
                    }
                };
                let mut stage_modules = Vec::with_capacity(desc.stages.len());
                for s in &desc.stages {
                    let Ok(sh) = dev.shader_modules.get(s.module) else {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "unknown shader module in CreateGraphicsPipelines",
                            status_block,
                        );
                    };
                    if !validate_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::MalformedPayload,
                            "specialization map entry offset + size exceeds spec_data",
                            status_block,
                        );
                    }
                    stage_modules.push(sh.vk_module);
                }
                let raster_samples = desc.rasterization_samples.max(1);
                let min_sample_mask_words = raster_samples.div_ceil(32) as usize;
                if !desc.sample_mask.is_empty() && desc.sample_mask.len() < min_sample_mask_words {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return dev.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "pSampleMask length smaller than ceil(rasterizationSamples / 32)",
                        status_block,
                    );
                }
                resolved.push((layout, render_pass, stage_modules, desc));
            }
            (
                std::sync::Arc::clone(&dev.device),
                cache,
                pipe_caps,
                resolved,
            )
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (layout, render_pass, stage_modules, desc) in &resolved {
            match compile_graphics_pipeline_raw(
                &vk_dev,
                cache,
                *layout,
                *render_pass,
                stage_modules,
                pipe_caps,
                desc,
            ) {
                Ok(vk_pipe) => compiled.push((desc.pipeline_handle, vk_pipe)),
                Err(e) => {
                    first_err = Some((desc.pipeline_handle, e));
                    break;
                }
            }
        }

        let mut dev = dev_mutex.lock();
        if let Some((bad_handle, e)) = first_err {
            for (_, p) in compiled {
                // SAFETY: Clean up compiled pipelines before returning error.
                unsafe {
                    dev.device.destroy_pipeline(p, None);
                }
            }
            let _ = dev.pipelines.insert_poisoned(bad_handle, e.as_raw());
            return dev.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                bad_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkCreateGraphicsPipelines failed: {e:?}"),
                status_block,
            );
        }
        let mut iter = compiled.into_iter();
        while let Some((h, vk_pipe)) = iter.next() {
            if let Err(e) = dev.pipelines.insert(h, vk_pipe) {
                // SAFETY: Clean up this and any remaining uninserted pipelines.
                unsafe {
                    dev.device.destroy_pipeline(vk_pipe, None);
                    for (_, rem) in iter {
                        dev.device.destroy_pipeline(rem, None);
                    }
                }
                return dev.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                    h,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateGraphicsPipelines slab insert failed: {e:?}"),
                    status_block,
                );
            }
        }
        dev.ok_if_sync(wants_reply)
    }
}
