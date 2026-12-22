//! Per-VM session packet routing (auth, instance/context lifecycle, CUDA proxy, and device dispatch).

use super::*;

impl VmSession {
    #[allow(clippy::too_many_arguments)]
    pub fn handle_packet(
        &self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        self.handle_packet_with_drr(
            opcode,
            flags,
            seq_id,
            queue_id,
            0,
            payload,
            bulk_data,
            status_block,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_packet_with_drr(
        &self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        context_id: u64,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
        let mut r = BinReader::new(payload);

        // Pre-auth gate: only AUTH_HELLO and PING allowed prior to auth when auth_secret is set.
        if !self.authenticated.load(Ordering::Acquire)
            && self.services.auth.requires_auth()
            && opcode != op::OP_CTRL_AUTH_HELLO
            && opcode != op::OP_CTRL_PING
        {
            return DispatchOutcome {
                reply: Some((
                    FLAG_ERROR,
                    encode_error(
                        -3,
                        HeliosErrorCode::AuthRejected,
                        "unauthenticated packet rejected",
                    ),
                )),
                async_event: None,
            };
        }

        // Unified CUDA Driver API proxy (`0x0A00..=0x0AFF`) sharing `HeliosVramLedger`!
        if (op::OP_CUDA_RANGE_START..=op::OP_CUDA_RANGE_END).contains(&opcode) {
            let owner_group = self.owner_group_for_queue(queue_id);
            let out = self
                .cuda
                .dispatch(opcode, owner_group, payload, status_block);
            let async_event = out
                .pressure_event
                .map(|pe| (op::OP_EVT_VRAM_PRESSURE, bytemuck::bytes_of(&pe).to_vec()));
            return DispatchOutcome {
                reply: Some((0, out.reply_payload)),
                async_event,
            };
        }

        match opcode {
            op::OP_CTRL_AUTH_HELLO => {
                let Ok(req) = AuthHelloReq::decode(&mut r) else {
                    return error_outcome(-3, HeliosErrorCode::MalformedPayload, "bad AuthHello");
                };
                let auth_res = if self.shm_hypervisor_bound.load(Ordering::Acquire) {
                    self.services.auth.verify_hello_hypervisor_bound(&req)
                } else {
                    self.services.auth.verify_hello(&req)
                };
                match auth_res {
                    Ok(()) => {
                        self.authenticated.store(true, Ordering::Release);
                        // Bind this SHM queue to the client's `jti` ownership group so all queues
                        // belonging to the same process share its VkDevices & CUDA contexts while
                        // reclaiming any orphaned resources from a previous process on this queue.
                        if self.shm_attachment.is_some()
                            || self.shm_hypervisor_bound.load(Ordering::Acquire)
                        {
                            self.bind_queue_to_auth_jti(queue_id, &req.jti, status_block);
                        }
                        let resp = AuthAckResp {
                            accepted: true,
                            active_features: req.requested_features & FEAT_ALL_V1,
                            error_code: HeliosErrorCode::Ok as u32,
                            message: "ok".to_owned(),
                        };
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    }
                    Err((code, msg)) => {
                        let resp = AuthAckResp {
                            accepted: false,
                            active_features: 0,
                            error_code: code as u32,
                            message: msg,
                        };
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((FLAG_ERROR, w.into_vec())),
                            async_event: None,
                        }
                    }
                }
            }
            op::OP_CTRL_PING => {
                if wants_reply {
                    DispatchOutcome {
                        reply: Some((0, payload.to_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_CTRL_CREATE_CONTEXT | op::OP_VK_CREATE_INSTANCE => {
                let _ = CreateContextReq::decode(&mut r);
                let ctx_id = self.next_context_id.fetch_add(1, Ordering::Relaxed);
                let caps = self
                    .services
                    .vk_instance
                    .select_gpu(self.services.cfg.gpu_index);
                let coherent_size = self.shm_attachment.as_ref().map_or(0, |(_, _, sz)| *sz);
                let coherent_ok =
                    caps.supports_external_memory_host && coherent_size >= 16 * 1024 * 1024;
                let snapshot = caps.build_guest_snapshot(
                    self.services.vk_instance.instance(),
                    self.services.cfg.vram_hard_limit_bytes,
                    coherent_size,
                    coherent_ok,
                    true,
                    self.services.cfg.sandbox_mode,
                    self.services.cfg.multi_tenant,
                );
                let resp = CreateContextResp {
                    context_id: ctx_id,
                    snapshot,
                };
                let mut w = BinWriter::new();
                let _ = resp.encode(&mut w);
                DispatchOutcome {
                    reply: Some((0, w.into_vec())),
                    async_event: None,
                }
            }
            op::OP_CTRL_DESTROY_CONTEXT | op::OP_VK_DESTROY_INSTANCE => {
                if context_id == RECLAIM_QUEUE_CONTEXT_ID {
                    self.reclaim_devices_for_queue(queue_id, status_block);
                } else {
                    // Only destroy devices owned by BOTH `context_id` AND `owner_group` so one guest
                    // process can NEVER tear down another concurrent process's VkDevice!
                    let owner_group = self.owner_group_for_queue(queue_id);
                    let to_destroy: Vec<Arc<OwnedVmDevice>> = {
                        let mut devs = self.devices.write();
                        let keys_to_remove: Vec<(u64, u8)> = devs
                            .iter()
                            .filter_map(|(&(ctx, slot), o)| {
                                let ctx_match = if context_id == 0 {
                                    ctx == 0
                                } else {
                                    ctx == context_id || (ctx >> 8) == context_id
                                };
                                (ctx_match && o.owner_group_id == owner_group)
                                    .then_some((ctx, slot))
                            })
                            .collect();
                        let mut out = Vec::with_capacity(keys_to_remove.len());
                        for k in keys_to_remove {
                            if let Some(owned) = devs.remove(&k) {
                                out.push(owned);
                            }
                        }
                        let mut active = self.active_device_key.lock();
                        if active.is_some_and(|ak| !devs.contains_key(&ak)) {
                            *active = devs.keys().next().copied();
                        }
                        out
                    };
                    for owned in to_destroy {
                        owned.destroy(status_block);
                    }
                }
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_CTRL_SHUTDOWN => {
                // Multi-process isolation: NEVER allow an untrusted guest SHM queue to kill the
                // entire VM SHM session! Only single-client non-SHM streams may request shutdown.
                if self.shm_attachment.is_some()
                    || self.shm_hypervisor_bound.load(Ordering::Acquire)
                {
                    log::warn!(
                        "rejecting OP_CTRL_SHUTDOWN from guest queue {queue_id} on shared VM session '{}'",
                        self.vm_id
                    );
                    return error_outcome(
                        -3,
                        HeliosErrorCode::AuthRejected,
                        "OP_CTRL_SHUTDOWN is not permitted on shared guest queues",
                    );
                }
                self.shutdown_requested.store(true, Ordering::Release);
                let drained: Vec<Arc<OwnedVmDevice>> = {
                    let mut devs = self.devices.write();
                    *self.active_device_key.lock() = None;
                    devs.drain().map(|(_, o)| o).collect()
                };
                for owned in drained {
                    owned.destroy(status_block);
                }
                self.cuda.destroy_all(status_block);
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_VK_GET_SPARSE_IMAGE_FORMAT_PROPS => {
                let Ok(req) = helios_proto::vulkan::GetSparseImageFormatPropsReq::decode(&mut r)
                else {
                    return error_outcome(
                        -3,
                        HeliosErrorCode::MalformedPayload,
                        "bad GetSparseImageFormatPropsReq",
                    );
                };
                let caps = self
                    .services
                    .vk_instance
                    .select_gpu(self.services.cfg.gpu_index);
                let instance = self.services.vk_instance.instance();
                // SAFETY: `caps.physical_device` belongs to `instance`.
                let props = unsafe {
                    instance.get_physical_device_sparse_image_format_properties(
                        caps.physical_device,
                        ash::vk::Format::from_raw(req.format),
                        ash::vk::ImageType::from_raw(req.image_type),
                        ash::vk::SampleCountFlags::from_raw(req.samples.max(1)),
                        ash::vk::ImageUsageFlags::from_raw(req.usage),
                        ash::vk::ImageTiling::from_raw(req.tiling),
                    )
                };
                let resp = helios_proto::vulkan::GetSparseImageFormatPropsResp {
                    properties: props
                        .into_iter()
                        .map(|p| helios_proto::vulkan::SparseImageFormatPropsDesc {
                            aspect_mask: p.aspect_mask.as_raw(),
                            image_granularity: [
                                p.image_granularity.width,
                                p.image_granularity.height,
                                p.image_granularity.depth,
                            ],
                            flags: p.flags.as_raw(),
                        })
                        .collect(),
                };
                let mut w = BinWriter::new();
                let _ = resp.encode(&mut w);
                DispatchOutcome {
                    reply: Some((0, w.into_vec())),
                    async_event: None,
                }
            }
            op::OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS => {
                let caps = self
                    .services
                    .vk_instance
                    .select_gpu(self.services.cfg.gpu_index);
                let entry = self.services.vk_instance.entry();
                let instance = self.services.vk_instance.instance();
                let resp = if caps
                    .host_extensions
                    .contains("VK_KHR_calibrated_timestamps")
                {
                    let ext = ash::khr::calibrated_timestamps::Instance::new(entry, instance);
                    // SAFETY: `caps.physical_device` belongs to `instance` and extension is supported.
                    match unsafe {
                        ext.get_physical_device_calibrateable_time_domains(caps.physical_device)
                    } {
                        Ok(domains) => helios_proto::vulkan::GetCalibrateableTimeDomainsResp {
                            vk_result: 0,
                            time_domains: domains.into_iter().map(|d| d.as_raw()).collect(),
                        },
                        Err(e) => helios_proto::vulkan::GetCalibrateableTimeDomainsResp {
                            vk_result: e.as_raw(),
                            time_domains: Vec::new(),
                        },
                    }
                } else if caps
                    .host_extensions
                    .contains("VK_EXT_calibrated_timestamps")
                {
                    let ext = ash::ext::calibrated_timestamps::Instance::new(entry, instance);
                    // SAFETY: `caps.physical_device` belongs to `instance` and extension is supported.
                    match unsafe {
                        ext.get_physical_device_calibrateable_time_domains(caps.physical_device)
                    } {
                        Ok(domains) => helios_proto::vulkan::GetCalibrateableTimeDomainsResp {
                            vk_result: 0,
                            time_domains: domains.into_iter().map(|d| d.as_raw()).collect(),
                        },
                        Err(e) => helios_proto::vulkan::GetCalibrateableTimeDomainsResp {
                            vk_result: e.as_raw(),
                            time_domains: Vec::new(),
                        },
                    }
                } else {
                    helios_proto::vulkan::GetCalibrateableTimeDomainsResp {
                        vk_result: 0,
                        time_domains: vec![ash::vk::TimeDomainKHR::DEVICE.as_raw()],
                    }
                };
                let mut w = BinWriter::new();
                let _ = resp.encode(&mut w);
                DispatchOutcome {
                    reply: Some((0, w.into_vec())),
                    async_event: None,
                }
            }
            op::OP_VK_CREATE_DEVICE => {
                let Ok(req) = CreateDeviceReq::decode(&mut r) else {
                    return error_outcome(
                        -3,
                        HeliosErrorCode::MalformedPayload,
                        "bad CreateDevice",
                    );
                };
                // C1: Reject device_slot == 0 instead of silently remapping!
                let dev_slot = req.device_handle.device_slot();
                if dev_slot == 0 {
                    return error_outcome(
                        -3,
                        HeliosErrorCode::InvalidHandle,
                        "CreateDevice device_slot must be in 1..=255",
                    );
                }
                let dev_key = (context_id, dev_slot);
                let owner_group = self.owner_group_for_queue(queue_id);
                // Ensure we do not overwrite a live device belonging to a DIFFERENT client group.
                let prev_owned = {
                    let mut devs = self.devices.write();
                    if let Some(existing) = devs.get(&dev_key) {
                        if existing.owner_group_id != owner_group {
                            return error_outcome(
                                -3,
                                HeliosErrorCode::AuthRejected,
                                "CreateDevice target key belongs to another queue",
                            );
                        }
                        devs.remove(&dev_key)
                    } else {
                        None
                    }
                };
                if let Some(prev) = prev_owned {
                    prev.destroy(status_block);
                }
                let present_ipc = PresentIpcClient::connect_optional(
                    self.services.cfg.present_sock_path.as_deref(),
                );
                match VmVkDevice::new_with_extensions(
                    self.vm_id.clone(),
                    dev_slot,
                    Arc::clone(&self.services.vk_instance),
                    self.services.cfg.gpu_index,
                    self.services.cfg.sandbox_mode,
                    self.services.cfg.multi_tenant,
                    req.request_bda,
                    &req.enabled_extensions,
                    Arc::clone(&self.services.vram_ledger),
                    Arc::clone(&self.services.scheduler),
                    Arc::clone(&self.services.spirv_cas),
                    Arc::clone(&self.services.pipeline_cas),
                    present_ipc,
                    self.shm_attachment.clone(),
                ) {
                    Ok(mut dev) => {
                        dev.set_wsi_pool(Arc::clone(&self.wsi_pool));
                        let resp = dev.create_device_response();
                        let owned = Arc::new(OwnedVmDevice::new(owner_group, dev));
                        {
                            let mut devs = self.devices.write();
                            devs.insert(dev_key, owned);
                            *self.active_device_key.lock() = Some(dev_key);
                        }
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    }
                    Err(e) => {
                        log::warn!(
                            "OP_VK_CREATE_DEVICE failed for vm={} ctx={context_id} gpu={} bda={} exts={}: {e:?}",
                            self.vm_id,
                            req.physical_device_index,
                            req.request_bda,
                            req.enabled_extensions.len()
                        );
                        error_outcome(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("vkCreateDevice failed: {e:?}"),
                        )
                    }
                }
            }
            op::OP_VK_DESTROY_DEVICE => {
                let Some((key, owned)) = self.resolve_target_key(context_id, queue_id) else {
                    return if wants_reply {
                        let mut w = BinWriter::new();
                        VkResultResp { vk_result: 0 }.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    } else {
                        DispatchOutcome::none()
                    };
                };
                {
                    let mut devs = self.devices.write();
                    devs.remove(&key);
                    let mut active = self.active_device_key.lock();
                    if *active == Some(key) {
                        *active = devs.keys().next().copied();
                    }
                }
                owned.destroy(status_block);
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome::none()
                }
            }
            _ => {
                let Some((_key, owned)) = self.resolve_target_key(context_id, queue_id) else {
                    if wants_reply {
                        return error_outcome(
                            -3,
                            HeliosErrorCode::InvalidHandle,
                            "no active VkDevice for session",
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: None,
                    };
                };
                let alive = owned.alive.read();
                if !*alive {
                    return if wants_reply {
                        error_outcome(
                            -3,
                            HeliosErrorCode::InvalidHandle,
                            "VkDevice already destroyed",
                        )
                    } else {
                        DispatchOutcome::none()
                    };
                }
                match opcode {
                    op::OP_VK_WAIT_FOR_FENCES
                    | op::OP_VK_WAIT_SEMAPHORES
                    | op::OP_VK_QUEUE_WAIT_IDLE
                    | op::OP_VK_DEVICE_WAIT_IDLE => {
                        let _sync_rd = owned.sync_destroy_lock.read();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_DESTROY_FENCE | op::OP_VK_DESTROY_SEMAPHORE => {
                        let _sync_wr = owned.sync_destroy_lock.write();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES
                    | op::OP_VK_CREATE_COMPUTE_PIPELINES
                    | op::OP_VK_CREATE_RT_PIPELINES => {
                        let _pipe_rd = owned.pipeline_dep_lock.read();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_DESTROY_SHADER_MODULE
                    | op::OP_VK_DESTROY_PIPELINE_LAYOUT
                    | op::OP_VK_DESTROY_RENDER_PASS
                    | op::OP_VK_DESTROY_PIPELINE_CACHE
                    | op::OP_VK_DESTROY_PIPELINE => {
                        let _pipe_wr = owned.pipeline_dep_lock.write();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    _ => VmVkDevice::dispatch_with_mutex(
                        &owned.dev,
                        opcode,
                        flags,
                        seq_id,
                        queue_id,
                        payload,
                        bulk_data,
                        status_block,
                        pre_admitted_drr_ns,
                    ),
                }
            }
        }
    }
}
