//! Graphics pipeline compilation handlers (direct and lock-releasing mutex paths).

use super::super::pipeline_compile::*;
use super::super::*;
use super::validate_spec_map_entries;

impl VmVkDevice {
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
        self.pipeline_cache_dirty = true;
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
        if !resolved.is_empty() {
            dev.pipeline_cache_dirty = true;
        }
        dev.ok_if_sync(wants_reply)
    }
}
