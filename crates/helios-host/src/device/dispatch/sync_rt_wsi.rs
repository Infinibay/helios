//! Sync, query, queue submit, sparse binding, ray tracing, device teardown, and WSI packet dispatch.

use super::super::*;

impl VmVkDevice {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_sync_rt_wsi(
        &mut self,
        opcode: u16,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        r: &mut BinReader<'_>,
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        match opcode {
            op::OP_VK_CREATE_FENCE => {
                let Ok(req) = CreateFenceReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_fence(req, wants_reply, status_block)
            }
            op::OP_VK_DESTROY_FENCE => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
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
                let Ok(req) = ResetFencesReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_fences(req, wants_reply)
            }
            op::OP_VK_WAIT_FOR_FENCES => {
                let Ok(req) = WaitForFencesReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wait_for_fences(req, status_block)
            }
            op::OP_VK_GET_FENCE_STATUS => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_fence_status(req.handle, status_block)
            }
            op::OP_VK_CREATE_SEMAPHORE => {
                let Ok(req) = CreateSemaphoreReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_semaphore(req, wants_reply, status_block)
            }
            op::OP_VK_DESTROY_SEMAPHORE => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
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
                let Ok(req) = SignalSemaphoreReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_signal_semaphore(req, wants_reply, status_block)
            }
            op::OP_VK_WAIT_SEMAPHORES => {
                let Ok(req) = WaitSemaphoresReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wait_semaphores(req, status_block)
            }
            op::OP_VK_GET_SEMAPHORE_COUNTER => {
                let Ok(req) = GetSemaphoreCounterReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_semaphore_counter(req, status_block)
            }
            op::OP_VK_CREATE_EVENT => {
                let Ok(req) = CreateEventReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_event(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_EVENT => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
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
                let Ok(req) = SetEventReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_set_event(req, wants_reply)
            }
            op::OP_VK_RESET_EVENT => {
                let Ok(req) = ResetEventReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_event(req, wants_reply)
            }
            op::OP_VK_GET_EVENT_STATUS => {
                let Ok(req) = GetEventStatusReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_event_status(req)
            }
            op::OP_VK_CREATE_QUERY_POOL => {
                let Ok(req) = CreateQueryPoolReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_query_pool(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_QUERY_POOL => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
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
                let Ok(req) = ResetQueryPoolReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_reset_query_pool(req, wants_reply)
            }
            op::OP_VK_GET_QUERY_POOL_RESULTS => {
                let Ok(req) = GetQueryPoolResultsReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_query_pool_results(req)
            }
            op::OP_VK_QUEUE_SUBMIT2 => {
                let Ok(req) = QueueSubmit2Req::decode(r) else {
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
            op::OP_VK_GET_IMAGE_SPARSE_MEM_REQS => {
                let Ok(req) = GetImageSparseMemReqsReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_image_sparse_mem_reqs(req)
            }
            op::OP_VK_GET_DEVICE_IMAGE_SPARSE_MEM_REQS => {
                let Ok(req) = GetDeviceImageSparseMemReqsReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_device_image_sparse_mem_reqs(req)
            }
            op::OP_VK_QUEUE_BIND_SPARSE => {
                let Ok(req) = QueueBindSparseReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_queue_bind_sparse(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_GET_CALIBRATED_TIMESTAMPS => {
                let Ok(req) = GetCalibratedTimestampsReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_calibrated_timestamps(req)
            }
            // -- Vulkan Ray Tracing (0x0220..=0x023F) --
            op::OP_VK_GET_AS_BUILD_SIZES => {
                let Ok(req) = helios_proto::vulkan::GetAsBuildSizesReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_as_build_sizes(req)
            }
            op::OP_VK_CREATE_AS => {
                let Ok(req) = helios_proto::vulkan::CreateAsReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_as(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_DESTROY_AS => {
                let Ok(req) = DestroyHandleReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_destroy_as(req.handle, wants_reply)
            }
            op::OP_VK_GET_AS_DEVICE_ADDRESS => {
                let Ok(req) = helios_proto::vulkan::GetAsDeviceAddressReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_as_device_address(req)
            }
            op::OP_VK_GET_DEVICE_AS_COMPATIBILITY => {
                let Ok(req) = helios_proto::vulkan::GetDeviceAsCompatibilityReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_device_as_compatibility(req)
            }
            op::OP_VK_CREATE_RT_PIPELINES => {
                let Ok(req) = helios_proto::vulkan::CreateRayTracingPipelinesReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_create_rt_pipelines(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_GET_RT_SHADER_GROUP_HANDLES => {
                let Ok(req) = helios_proto::vulkan::GetRtShaderGroupHandlesReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_rt_shader_group_handles(req, false)
            }
            op::OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES => {
                let Ok(req) = helios_proto::vulkan::GetRtShaderGroupHandlesReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_rt_shader_group_handles(req, true)
            }
            op::OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE => {
                let Ok(req) = helios_proto::vulkan::GetRtShaderGroupStackSizeReq::decode(r) else {
                    return self.malformed(true);
                };
                self.handle_get_rt_shader_group_stack_size(req)
            }
            op::OP_VK_DESTROY_DEVICE => {
                self.destroy(status_block);
                self.ok_if_sync(wants_reply)
            }
            // -- WSI & Zero-Copy Present (0x0801..=0x0805) --
            op::OP_WSI_CREATE_SWAPCHAIN => {
                let Ok(req) = WsiCreateSwapchainReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_create_swapchain(req, status_block)
            }
            op::OP_WSI_DESTROY_SWAPCHAIN => {
                let Ok(req) = WsiDestroySwapchainReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_destroy_swapchain(req.swapchain_handle, wants_reply, status_block)
            }
            op::OP_WSI_ACQUIRE_SYNC => {
                let Ok(req) = WsiAcquireSyncReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_acquire_sync(req, wants_reply, status_block)
            }
            op::OP_WSI_PRESENT => {
                let Ok(req) = WsiPresentReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_present(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_WSI_WAIT_FOR_PRESENT => {
                let Ok(req) = WsiWaitForPresentReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_wait_for_present(req)
            }
            op::OP_WSI_SET_CURSOR => {
                let Ok(req) = WsiSetCursorReq::decode(r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_wsi_set_cursor(req, wants_reply)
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
}
