//! Vulkan RPC packet dispatcher (`0x0100..=0x0202`, `0x0801..=0x0805`) and lock-releasing mutex dispatch.

use super::*;

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // Packet Dispatcher (`0x0100..=0x0202`, `0x0801..=0x0805`)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_packet(
        &mut self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        self.dispatch_packet_with_drr(
            opcode,
            flags,
            seq_id,
            queue_id,
            payload,
            bulk_data,
            status_block,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_packet_with_drr(
        &mut self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
        // L3: Reject all calls immediately if this device has already been destroyed!
        if self.destroyed {
            if wants_reply {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_DEVICE_LOST.as_raw(),
                    HeliosErrorCode::DeviceLost,
                    "device destroyed",
                );
            }
            return DispatchOutcome::none();
        }
        if self.device_lost && opcode != op::OP_VK_DESTROY_DEVICE {
            if wants_reply {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_DEVICE_LOST.as_raw(),
                    HeliosErrorCode::DeviceLost,
                    "device lost",
                );
            }
            return DispatchOutcome::none();
        }

        let mut r = BinReader::new(payload);
        match opcode {
            op::OP_VK_ALLOCATE_MEMORY => {
                let Ok(req) = AllocateMemoryReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_allocate_memory(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_REGISTER_SHM_MEMORY => {
                let Ok(req) = RegisterShmMemoryReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_register_shm_memory(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_FREE_MEMORY => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_free_memory(req.handle, wants_reply, status_block)
            }
            op::OP_VK_WRITE_MEMORY_RANGE => {
                let Ok(req) = WriteMemoryRangeReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                let data = bulk_data.unwrap_or(&req.data);
                self.handle_write_memory_range(req.memory_handle, req.offset, data, wants_reply)
            }
            op::OP_VK_READ_MEMORY_RANGE => {
                let Ok(req) = ReadMemoryRangeReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_read_memory_range(req)
            }
            op::OP_VK_CREATE_BUFFER => {
                let Ok(req) = CreateBufferReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_buffer(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_BUFFER => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_destroy_buffer(req.handle, wants_reply)
            }
            op::OP_VK_GET_BUFFER_MEM_REQS => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_buffer_mem_reqs(req.handle)
            }
            op::OP_VK_BIND_BUFFER_MEMORY2 => {
                let Ok(req) = BindMemoryBatchReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_bind_buffer_memory2(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_GET_BUFFER_DEVICE_ADDRESS => {
                let Ok(req) = GetBufferDeviceAddressReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_buffer_device_address(req.buffer_handle)
            }
            op::OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS => {
                let Ok(req) = GetBufferDeviceAddressReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_buffer_opaque_capture_address(req.buffer_handle)
            }
            op::OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_device_memory_opaque_capture_address(req.handle)
            }
            op::OP_VK_CREATE_BUFFER_VIEW => {
                let Ok(req) = CreateBufferViewReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_buffer_view(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_BUFFER_VIEW => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(bv)) = self.buffer_views.remove(req.handle) {
                    // SAFETY: `bv` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_buffer_view(bv, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_IMAGE => {
                let Ok(req) = CreateImageReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_image(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_IMAGE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_destroy_image(req.handle, wants_reply)
            }
            op::OP_VK_GET_IMAGE_MEM_REQS => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_image_mem_reqs(req.handle)
            }
            op::OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT => {
                let Ok(req) = GetImageSubresourceLayoutReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_image_subresource_layout(req)
            }
            op::OP_VK_BIND_IMAGE_MEMORY2 => {
                let Ok(req) = BindMemoryBatchReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_bind_image_memory2(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_CREATE_IMAGE_VIEW => {
                let Ok(req) = CreateImageViewReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_image_view(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_IMAGE_VIEW => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(iv)) = self.image_views.remove(req.handle) {
                    // SAFETY: `iv` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_image_view(iv, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_SAMPLER => {
                let Ok(req) = CreateSamplerReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_sampler(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_SAMPLER => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(s)) = self.samplers.remove(req.handle) {
                    // SAFETY: `s` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_sampler(s, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_SAMPLER_YCBCR => {
                let Ok(req) = CreateSamplerYcbcrConversionReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_sampler_ycbcr(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_SAMPLER_YCBCR => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(y)) = self.ycbcr_conversions.remove(req.handle) {
                    // SAFETY: `y` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_sampler_ycbcr_conversion(y, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_GET_DEVICE_IMAGE_MEM_REQS => {
                let Ok(req) = CreateImageReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_device_image_mem_reqs(req)
            }
            op::OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT => {
                let Ok(req) = GetDeviceImageSubresourceLayoutReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_device_image_subresource_layout(req)
            }
            op::OP_VK_CREATE_SHADER_MODULE => {
                let Ok(req) = CreateShaderModuleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_shader_module(
                    req,
                    bulk_data,
                    false,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_CREATE_SHADER_MODULE_BY_HASH => {
                let Ok(req_h) = CreateShaderModuleByHashReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                let req = CreateShaderModuleReq {
                    shader_handle: req_h.shader_handle,
                    blake3_hash: req_h.blake3_hash,
                    spirv_bytes: Vec::new(),
                };
                self.handle_create_shader_module(
                    req,
                    None,
                    true,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_DESTROY_SHADER_MODULE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(sh)) = self.shader_modules.remove(req.handle) {
                    // SAFETY: `sh.vk_module` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_shader_module(sh.vk_module, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_DESC_SET_LAYOUT => {
                let Ok(req) = CreateDescriptorSetLayoutReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_desc_set_layout(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_DESC_SET_LAYOUT => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(dsl)) = self.descriptor_set_layouts.remove(req.handle) {
                    // SAFETY: `dsl` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_descriptor_set_layout(dsl, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_DESC_POOL => {
                let Ok(req) = CreateDescriptorPoolReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_desc_pool(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_DESC_POOL => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(dp)) = self.descriptor_pools.remove(req.handle) {
                    // Evict all owned descriptor sets before destroying the pools (preventing UAF!).
                    for sh in dp.owned_sets {
                        let _ = self.descriptor_sets.remove(sh);
                    }
                    for pool in dp.pools {
                        // SAFETY: `pool` belongs to `self.device`.
                        unsafe {
                            self.device.destroy_descriptor_pool(pool, None);
                        }
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_RESET_DESC_POOL => {
                let Ok(req) = ResetDescriptorPoolReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_desc_pool(req, wants_reply)
            }
            op::OP_VK_ALLOCATE_DESC_SETS => {
                let Ok(req) = AllocateDescriptorSetsReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_allocate_desc_sets(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_FREE_DESC_SETS => {
                let Ok(req) = FreeDescriptorSetsReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_free_desc_sets(req, wants_reply)
            }
            op::OP_VK_UPDATE_DESC_SETS => match UpdateDescriptorSetsReq::decode(&mut r) {
                Ok(req) => self.handle_update_desc_sets(req, wants_reply),
                Err(e) => {
                    log::warn!(
                        "helios-host OP_VK_UPDATE_DESC_SETS decode failed vm={} seq={} len={}: {e:?}",
                        self.vm_id,
                        seq_id,
                        payload.len()
                    );
                    self.malformed(wants_reply)
                }
            },
            op::OP_VK_CREATE_PIPELINE_LAYOUT => {
                let Ok(req) = CreatePipelineLayoutReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_pipeline_layout(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_PIPELINE_LAYOUT => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(pl)) = self.pipeline_layouts.remove(req.handle) {
                    // SAFETY: `pl` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_pipeline_layout(pl, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_PIPELINE_CACHE => {
                let Ok(req) = CreatePipelineCacheReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_pipeline_cache(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_PIPELINE_CACHE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(pc)) = self.pipeline_caches.remove(req.handle) {
                    // SAFETY: `pc` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_pipeline_cache(pc, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_MERGE_PIPELINE_CACHES => {
                let Ok(req) = MergePipelineCachesReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_merge_pipeline_caches(req, wants_reply)
            }
            op::OP_VK_GET_PIPELINE_CACHE_DATA => {
                let Ok(req) = GetPipelineCacheDataReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_pipeline_cache_data(req)
            }
            op::OP_VK_CREATE_GRAPHICS_PIPELINES => {
                let Ok(req) = CreateGraphicsPipelinesReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_graphics_pipelines(
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_CREATE_COMPUTE_PIPELINES => {
                let Ok(req) = CreateComputePipelinesReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_compute_pipelines(
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_DESTROY_PIPELINE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(p)) = self.pipelines.remove(req.handle) {
                    // SAFETY: `p` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_pipeline(p, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_RENDER_PASS2 => {
                let Ok(req) = CreateRenderPassReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_render_pass2(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_RENDER_PASS => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(rp)) = self.render_passes.remove(req.handle) {
                    // SAFETY: `rp` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_render_pass(rp, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_FRAMEBUFFER => {
                let Ok(req) = CreateFramebufferReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_framebuffer(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_FRAMEBUFFER => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(fb)) = self.framebuffers.remove(req.handle) {
                    // SAFETY: `fb` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_framebuffer(fb, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_CREATE_FENCE => {
                let Ok(req) = CreateFenceReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_fence(req, wants_reply, status_block)
            }
            op::OP_VK_DESTROY_FENCE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(f)) = self.fences.remove(req.handle) {
                    // SAFETY: `f.vk_fence` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_fence(f.vk_fence, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_RESET_FENCES => {
                let Ok(req) = ResetFencesReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_fences(req, wants_reply)
            }
            op::OP_VK_WAIT_FOR_FENCES => {
                let Ok(req) = WaitForFencesReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wait_for_fences(req, status_block)
            }
            op::OP_VK_GET_FENCE_STATUS => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_fence_status(req.handle, status_block)
            }
            op::OP_VK_CREATE_SEMAPHORE => {
                let Ok(req) = CreateSemaphoreReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_semaphore(req, wants_reply, status_block)
            }
            op::OP_VK_DESTROY_SEMAPHORE => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(s)) = self.semaphores.remove(req.handle) {
                    // SAFETY: `s.vk_semaphore` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_semaphore(s.vk_semaphore, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_SIGNAL_SEMAPHORE => {
                let Ok(req) = SignalSemaphoreReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_signal_semaphore(req, wants_reply, status_block)
            }
            op::OP_VK_WAIT_SEMAPHORES => {
                let Ok(req) = WaitSemaphoresReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wait_semaphores(req, status_block)
            }
            op::OP_VK_GET_SEMAPHORE_COUNTER => {
                let Ok(req) = GetSemaphoreCounterReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_semaphore_counter(req, status_block)
            }
            op::OP_VK_CREATE_EVENT => {
                let Ok(req) = CreateEventReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_event(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_EVENT => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(ev)) = self.events.remove(req.handle) {
                    // SAFETY: `ev` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_event(ev, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_SET_EVENT => {
                let Ok(req) = SetEventReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_set_event(req, wants_reply)
            }
            op::OP_VK_RESET_EVENT => {
                let Ok(req) = ResetEventReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_event(req, wants_reply)
            }
            op::OP_VK_GET_EVENT_STATUS => {
                let Ok(req) = GetEventStatusReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_event_status(req)
            }
            op::OP_VK_CREATE_QUERY_POOL => {
                let Ok(req) = CreateQueryPoolReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_query_pool(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_QUERY_POOL => {
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                if let Ok(Some(qp)) = self.query_pools.remove(req.handle) {
                    // SAFETY: `qp.vk_pool` belongs to `self.device`.
                    unsafe {
                        self.device.destroy_query_pool(qp.vk_pool, None);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            op::OP_VK_RESET_QUERY_POOL => {
                let Ok(req) = ResetQueryPoolReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_query_pool(req, wants_reply)
            }
            op::OP_VK_GET_QUERY_POOL_RESULTS => {
                let Ok(req) = GetQueryPoolResultsReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_query_pool_results(req)
            }
            op::OP_VK_QUEUE_SUBMIT2 => {
                let Ok(req) = QueueSubmit2Req::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_queue_submit2(
                    req,
                    bulk_data,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                    pre_admitted_drr_ns,
                )
            }
            op::OP_VK_QUEUE_WAIT_IDLE => {
                let qfi = r.read_u32().unwrap_or(self.primary_queue_family);
                let qi = r.read_u32().unwrap_or(0);
                let q = self.resolve_queue_handle(qfi, qi);
                // SAFETY: `q` belongs to `self.device`.
                let res = unsafe { self.device.queue_wait_idle(q) };
                self.sync_vk_result(res, seq_id, queue_id, opcode, status_block)
            }
            op::OP_VK_DEVICE_WAIT_IDLE => {
                // SAFETY: `self.device` is valid and not lost (checked above).
                let res = unsafe { self.device.device_wait_idle() };
                self.sync_vk_result(res, seq_id, queue_id, opcode, status_block)
            }
            op::OP_VK_DESTROY_DEVICE => {
                self.destroy(status_block);
                self.ok_if_sync(wants_reply)
            }
            // -- WSI & Zero-Copy Present (0x0801..=0x0805) --
            op::OP_WSI_CREATE_SWAPCHAIN => {
                let Ok(req) = WsiCreateSwapchainReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_create_swapchain(req, status_block)
            }
            op::OP_WSI_DESTROY_SWAPCHAIN => {
                let Ok(req) = WsiDestroySwapchainReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_destroy_swapchain(req.swapchain_handle, wants_reply, status_block)
            }
            op::OP_WSI_ACQUIRE_SYNC => {
                let Ok(req) = WsiAcquireSyncReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_acquire_sync(req, wants_reply, status_block)
            }
            op::OP_WSI_PRESENT => {
                let Ok(req) = WsiPresentReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_present(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_WSI_WAIT_FOR_PRESENT => {
                let Ok(req) = WsiWaitForPresentReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_wait_for_present(req)
            }
            _ => {
                if wants_reply {
                    DispatchOutcome::err_reply(
                        vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                        HeliosErrorCode::UnknownOpcode,
                        format!("unhandled opcode 0x{opcode:04x}"),
                    )
                } else {
                    DispatchOutcome::none()
                }
            }
        }
    }

    pub(crate) fn malformed(&self, wants_reply: bool) -> DispatchOutcome {
        log::warn!(
            "helios-host malformed binary payload dropped (vm={}, wants_reply={wants_reply})",
            self.vm_id
        );
        if wants_reply {
            DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::MalformedPayload,
                "malformed binary payload",
            )
        } else {
            DispatchOutcome::none()
        }
    }

    pub(crate) fn ok_if_sync(&self, wants_reply: bool) -> DispatchOutcome {
        if wants_reply {
            let mut w = BinWriter::new();
            VkResultResp { vk_result: 0 }.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    pub(super) fn sync_vk_result(
        &mut self,
        res: Result<(), vk::Result>,
        seq_id: u64,
        queue_id: u16,
        opcode: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        match res {
            Ok(()) => self.ok_if_sync(true),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                let evt = self.mark_device_lost(seq_id, queue_id, opcode, status_block);
                let mut out = DispatchOutcome::err_reply(
                    vk::Result::ERROR_DEVICE_LOST.as_raw(),
                    HeliosErrorCode::DeviceLost,
                    "VK_ERROR_DEVICE_LOST",
                );
                out.async_event = Some(evt);
                out
            }
            Err(e) => {
                let mut w = BinWriter::new();
                VkResultResp {
                    vk_result: e.as_raw(),
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
        }
    }

    pub(crate) fn record_async_poison(
        &mut self,
        seq_id: u64,
        queue_id: u16,
        opcode: u16,
        handle: HeliosHandle,
        vk_result: i32,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (u16, Vec<u8>) {
        let is_first = self.async_error_count == 0;
        self.async_error_count = self.async_error_count.saturating_add(1);
        log::warn!(
            "helios-host async poison vm={} op=0x{:04x} handle=0x{:x} seq={} vk_result={} count={}",
            self.vm_id,
            opcode,
            handle.raw(),
            seq_id,
            vk_result,
            self.async_error_count
        );
        if let Some(sb) = status_block {
            sb.mirror_async_error(
                vk_result,
                seq_id,
                queue_id,
                opcode,
                is_first,
                self.async_error_count,
            );
        }
        let evt = AsyncErrorEventPayload {
            cmd_seq: seq_id,
            failed_handle: handle.raw(),
            vk_result,
            queue_id,
            opcode,
            severity: ASYNC_ERR_SEVERITY_HANDLE_POISONED,
            _pad: [0; 7],
        };
        (op::OP_EVT_ASYNC_ERROR, bytemuck::bytes_of(&evt).to_vec())
    }

    /// Helper for uniform sync error vs async poison reporting across object creation handlers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fail_or_poison(
        &mut self,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        opcode: u16,
        handle: HeliosHandle,
        vk_result: i32,
        code: HeliosErrorCode,
        msg: impl Into<String>,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let msg_str = msg.into();
        log::warn!(
            "helios-host op={opcode:#06x} handle={:#x} failed (vk_result={vk_result}, wants_reply={wants_reply}): {msg_str}",
            handle.raw()
        );
        if wants_reply {
            DispatchOutcome::err_reply(vk_result, code, msg_str)
        } else {
            DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    opcode,
                    handle,
                    vk_result,
                    status_block,
                )),
            }
        }
    }
}
