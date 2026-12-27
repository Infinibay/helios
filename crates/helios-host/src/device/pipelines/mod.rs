//! Pipeline layouts, caches, and compute/graphics pipeline compilation.

mod graphics;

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
        // Security & isolation invariant (Spec 03 §4.2): NEVER ingest untrusted guest
        // `pInitialData` bytes into the host Vulkan driver, and NEVER seed a per-app guest
        // `VkPipelineCache` with the cross-VM `PipelineCas` blob (doing so leaks cross-VM shader
        // ISA AND causes every Mesa Zink / DXVK `vkGetPipelineCacheData` call to serialize tens
        // of megabytes per shader compile!).
        // - When the guest passes non-empty `pInitialData`, restore strictly on an exact SHA-256
        //   hit in `verified_guest_blobs`; otherwise start an empty per-app cache (cross-VM
        //   warm-up still runs automatically on `shared_pipeline_cache` when `pipeline_cache == NULL`).
        let host_seed = if req.has_initial_data {
            self.pipeline_cas
                .lookup_verified_blob(&req.initial_data_sha256)
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut ci = vk::PipelineCacheCreateInfo::default()
            .flags(vk::PipelineCacheCreateFlags::from_raw(req.flags));
        if !host_seed.is_empty() {
            ci = ci.initial_data(&host_seed);
        }
        // SAFETY: `host_seed` (when non-empty) was produced exclusively by the trusted host Vulkan driver.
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
                self.pipeline_cache_dirty = true;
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
        // H2G bulk transport streams arbitrary replies via `FLAG_MORE_FRAGMENTS` up to
        // `MAX_STREAM_PACKET_LEN` (16 MiB); keep a 12 MiB cap for safety margin.
        const MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES: usize = 12 * 1024 * 1024;

        // First query the cache size in O(1) without allocating or copying megabytes out of the
        // host driver (and NEVER synchronously merge/fsync `shared_pipeline_cache` on the hot
        // `vkGetPipelineCacheData` RPC path — teardown handles cross-VM persistence).
        let mut size: usize = 0;
        // SAFETY: `cache` belongs to `self.device`; NULL `pData` performs a size-only query.
        let size_res = unsafe {
            (self.device.fp_v1_0().get_pipeline_cache_data)(
                self.device.handle(),
                cache,
                &mut size,
                std::ptr::null_mut(),
            )
        };
        if size_res != vk::Result::SUCCESS {
            return DispatchOutcome::err_reply(
                size_res.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkGetPipelineCacheData(size) failed: {size_res:?}"),
            );
        }

        if size > MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES {
            log::warn!(
                "vkGetPipelineCacheData blob ({size} bytes) exceeds 12 MiB wire cap; returning empty guest slice"
            );
            let mut w = BinWriter::new();
            let _ = GetPipelineCacheDataResp {
                vk_result: vk::Result::SUCCESS.as_raw(),
                data: Vec::new(),
                total_size: 0,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }

        if req.size_only || size == 0 {
            let mut w = BinWriter::new();
            let _ = GetPipelineCacheDataResp {
                vk_result: vk::Result::SUCCESS.as_raw(),
                data: Vec::new(),
                total_size: size as u64,
            }
            .encode(&mut w);
            return DispatchOutcome::ok_reply(w.into_vec());
        }

        // `size <= MAX_GUEST_PIPELINE_CACHE_WIRE_BYTES` (12 MiB) is guaranteed above, so reading
        // the full host blob is bounded and lets us both register its SHA-256 and honor any
        // caller `max_bytes` truncation (`VK_INCOMPLETE`) consistently across GPU drivers.
        let mut data = vec![0u8; size];
        let mut written = size;
        // SAFETY: `cache` belongs to `self.device`; `data` has `written` writable bytes.
        let data_res = unsafe {
            (self.device.fp_v1_0().get_pipeline_cache_data)(
                self.device.handle(),
                cache,
                &mut written,
                data.as_mut_ptr().cast(),
            )
        };
        match data_res {
            vk::Result::SUCCESS | vk::Result::INCOMPLETE => {
                data.truncate(written);
                if data_res == vk::Result::SUCCESS {
                    // Record exact host-generated blob by SHA-256 so `vkCreatePipelineCache(pInitialData)`
                    // can restore this exact cache safely without parsing untrusted guest bytes.
                    self.pipeline_cas.register_verified_blob(&data);
                }
                let total_size = data.len() as u64;
                let max_bytes = req.max_bytes as usize;
                let (vk_result, reply_data) = if max_bytes < data.len() {
                    data.truncate(max_bytes);
                    (vk::Result::INCOMPLETE.as_raw(), data)
                } else {
                    (data_res.as_raw(), data)
                };
                let mut w = BinWriter::new();
                let _ = GetPipelineCacheDataResp {
                    vk_result,
                    data: reply_data,
                    total_size,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            e => DispatchOutcome::err_reply(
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

            match compile_compute_pipeline_raw(
                &self.device,
                cache,
                vk_module,
                layout,
                self.maintenance5_ext.is_some(),
                self.caps.supported_features13.subgroup_size_control,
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
        self.pipeline_cache_dirty = true;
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
        let (vk_dev, cache, m5_active, sg_ctrl_active, resolved) = {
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
            let m5_active = dev.maintenance5_ext.is_some();
            let sg_ctrl_active = dev.caps.supported_features13.subgroup_size_control;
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
            (
                std::sync::Arc::clone(&dev.device),
                cache,
                m5_active,
                sg_ctrl_active,
                resolved,
            )
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (vk_module, layout, desc) in &resolved {
            match compile_compute_pipeline_raw(
                &vk_dev,
                cache,
                *vk_module,
                *layout,
                m5_active,
                sg_ctrl_active,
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
        if !resolved.is_empty() {
            dev.pipeline_cache_dirty = true;
        }
        dev.ok_if_sync(wants_reply)
    }
}
