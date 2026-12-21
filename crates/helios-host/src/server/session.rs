//! Per-VM session state (`VmSession`), multi-queue device ownership, and packet routing.

use super::*;

/// Wrapper tracking which client ownership group owns a `VmVkDevice` and synchronizing concurrent
/// blocking operations (`vkWaitForFences`, `vkWaitSemaphores`, `vkQueueWaitIdle`, `vkDeviceWaitIdle`,
/// `PresentIpcClient::send_present_slot`, `vkCreate*Pipelines`) against resource destruction
/// without holding a global session mutex.
///
/// Lock hierarchy (strictly ordered to prevent deadlock):
/// `VmSession.devices` -> `OwnedVmDevice.alive` -> `sync_destroy_lock` / `pipeline_dep_lock` -> `dev`.
pub(super) struct OwnedVmDevice {
    owner_group_id: u64,
    alive: RwLock<bool>,
    sync_destroy_lock: RwLock<()>,
    pipeline_dep_lock: RwLock<()>,
    dev: Mutex<VmVkDevice>,
}

impl OwnedVmDevice {
    fn new(owner_group_id: u64, dev: VmVkDevice) -> Self {
        Self {
            owner_group_id,
            alive: RwLock::new(true),
            sync_destroy_lock: RwLock::new(()),
            pipeline_dep_lock: RwLock::new(()),
            dev: Mutex::new(dev),
        }
    }

    fn destroy(&self, status_block: Option<StatusBlockRef<'_>>) {
        let mut alive = self.alive.write();
        if !*alive {
            return;
        }
        *alive = false;
        let _sync_guard = self.sync_destroy_lock.write();
        let _pipe_guard = self.pipeline_dep_lock.write();
        self.dev.lock().destroy(status_block);
    }
}

/// Sentinel `context_id` sent by `helios-guest-agent` with `OP_CTRL_DESTROY_CONTEXT` when a
/// brokered client disconnects (even after SIGKILL/crash) to reclaim all devices on `queue_id`.
pub const RECLAIM_QUEUE_CONTEXT_ID: u64 = u64::MAX;

/// Per-VM session state wrapping auth, multi-device Vulkan map (C1), and unified CUDA dispatcher.
///
/// Uses fine-grained interior mutability (`RwLock<HashMap<_, Arc<OwnedVmDevice>>>` + lock-free
/// `AtomicBool` shutdown flag) so concurrent queues never deadlock or block the SHM heartbeat.
pub struct VmSession {
    vm_id: String,
    services: Arc<HostServices>,
    authenticated: AtomicBool,
    /// True ONLY for hypervisor-bound per-VM `ivshmem-plain` / registered `AF_VSOCK` sessions,
    /// strictly false on TCP/TLS or unregistered stream listeners (REAL-VM BUG #1).
    shm_hypervisor_bound: AtomicBool,
    next_context_id: AtomicU64,
    next_owner_group: AtomicU64,
    /// Maps `queue_id -> owner_group_id`. Queues that authenticate with the same unguessable
    /// client `jti` join the same `owner_group_id` so multi-queue clients (e.g. Windows exclusive
    /// BAR2 leasing 12 queues) can stripe commands across all of their own queues while remaining
    /// strictly isolated from other guest processes. Unregistered queues default to `queue_id as u64`.
    queue_groups: RwLock<HashMap<u16, u64>>,
    shm_jti_groups: Mutex<HashMap<String, u64>>,
    shm_attachment: Option<(ShmRegion, u64, u64)>,
    /// Keyed by `(device_context_id, device_slot)` so concurrent guest processes (each starting
    /// at `device_slot = 1`) and multiple `VkDevice`s per instance never overwrite each other.
    devices: RwLock<HashMap<(u64, u8), Arc<OwnedVmDevice>>>,
    active_device_key: Mutex<Option<(u64, u8)>>,
    wsi_pool: Arc<Mutex<WsiSyncSlotPool>>,
    cuda: CudaSessionDispatcher,
    shutdown_requested: Arc<AtomicBool>,
    detached: AtomicBool,
}

impl VmSession {
    pub fn new(
        vm_id: impl Into<String>,
        services: Arc<HostServices>,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Self {
        let vm_id = vm_id.into();
        let snap = services.vram_ledger.attach_session(
            vm_id.clone(),
            services.cfg.vram_soft_limit_bytes,
            services.cfg.vram_hard_limit_bytes,
        );
        services.scheduler.attach_session(vm_id.clone(), 1);
        if let Some((ref reg, _, _)) = shm_attachment {
            mirror_snapshot(reg.status_block(), &snap);
        }
        let assigned_gpu = {
            let g = services.vk_instance.select_gpu(services.cfg.gpu_index);
            Some((g.gpu_index, g.device_uuid))
        };
        let cuda = CudaSessionDispatcher::with_assigned_gpu(
            vm_id.clone(),
            Arc::clone(&services.vram_ledger),
            assigned_gpu,
        );
        Self {
            vm_id,
            services,
            authenticated: AtomicBool::new(false),
            shm_hypervisor_bound: AtomicBool::new(false),
            next_context_id: AtomicU64::new(1),
            next_owner_group: AtomicU64::new(1u64 << 32),
            queue_groups: RwLock::new(HashMap::new()),
            shm_jti_groups: Mutex::new(HashMap::new()),
            shm_attachment,
            devices: RwLock::new(HashMap::new()),
            active_device_key: Mutex::new(None),
            wsi_pool: Arc::new(Mutex::new(WsiSyncSlotPool::default())),
            cuda,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            detached: AtomicBool::new(false),
        }
    }

    /// Marks this session as backed by a hypervisor-bound per-VM `ivshmem-plain` region.
    pub fn set_shm_hypervisor_bound(&self, bound: bool) {
        self.shm_hypervisor_bound.store(bound, Ordering::Release);
    }

    pub fn vm_id(&self) -> &str {
        &self.vm_id
    }

    pub fn is_authenticated(&self) -> bool {
        self.authenticated.load(Ordering::Acquire)
    }

    pub fn shutdown_requested(&self) -> bool {
        self.shutdown_requested.load(Ordering::Acquire)
    }

    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown_requested)
    }

    pub fn device_count(&self) -> usize {
        self.devices.read().len()
    }

    #[inline]
    fn owner_group_for_queue(&self, queue_id: u16) -> u64 {
        self.queue_groups
            .read()
            .get(&queue_id)
            .copied()
            .unwrap_or(queue_id as u64)
    }

    fn reclaim_owner_group(&self, owner_group_id: u64, status_block: Option<StatusBlockRef<'_>>) {
        let removed: Vec<((u64, u8), Arc<OwnedVmDevice>)> = {
            let mut devs = self.devices.write();
            let stale_keys: Vec<(u64, u8)> = devs
                .iter()
                .filter_map(|(&k, o)| (o.owner_group_id == owner_group_id).then_some(k))
                .collect();
            let mut out = Vec::with_capacity(stale_keys.len());
            for k in stale_keys {
                if let Some(owned) = devs.remove(&k) {
                    out.push((k, owned));
                }
            }
            let mut active = self.active_device_key.lock();
            if active.is_some_and(|ak| !devs.contains_key(&ak)) {
                *active = devs.keys().next().copied();
            }
            out
        };
        for (k, owned) in removed {
            log::debug!(
                "reclaiming orphaned VkDevice key={k:?} for group {owner_group_id} on vm {}",
                self.vm_id
            );
            owned.destroy(status_block);
        }
        self.cuda.reclaim_for_group(owner_group_id, status_block);
    }

    /// Binds `queue_id` to the client ownership group for `jti` on hypervisor-bound SHM sessions.
    /// If `queue_id` previously belonged to a DIFFERENT client group (e.g. a crashed process),
    /// reclaims that stale group's devices and detaches all of its stale queue mappings first.
    fn bind_queue_to_auth_jti(
        &self,
        queue_id: u16,
        jti: &str,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        let new_group = if jti.is_empty() {
            self.next_owner_group.fetch_add(1, Ordering::Relaxed)
        } else {
            let mut jtis = self.shm_jti_groups.lock();
            if let Some(&existing) = jtis.get(jti) {
                existing
            } else {
                let g = self.next_owner_group.fetch_add(1, Ordering::Relaxed);
                jtis.insert(jti.to_owned(), g);
                g
            }
        };

        let stale_group = {
            let mut groups = self.queue_groups.write();
            let prev = groups.get(&queue_id).copied();
            if let Some(old_group) = prev {
                if old_group != new_group {
                    groups.retain(|_, &mut g| g != old_group);
                    groups.insert(queue_id, new_group);
                    Some(old_group)
                } else {
                    None
                }
            } else {
                groups.insert(queue_id, new_group);
                Some(queue_id as u64)
            }
        };

        if let Some(old_group) = stale_group {
            {
                let mut jtis = self.shm_jti_groups.lock();
                jtis.retain(|_, &mut g| g != old_group);
            }
            self.reclaim_owner_group(old_group, status_block);
        }
    }

    pub fn reclaim_devices_for_queue(
        &self,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        let group = {
            let mut groups = self.queue_groups.write();
            let g = groups.get(&queue_id).copied().unwrap_or(queue_id as u64);
            groups.retain(|_, &mut mapped| mapped != g);
            g
        };
        {
            let mut jtis = self.shm_jti_groups.lock();
            jtis.retain(|_, &mut mapped| mapped != group);
        }
        self.reclaim_owner_group(group, status_block);
    }

    pub(super) fn resolve_target_key(
        &self,
        context_id: u64,
        queue_id: u16,
    ) -> Option<((u64, u8), Arc<OwnedVmDevice>)> {
        let owner_group = self.owner_group_for_queue(queue_id);
        let devs = self.devices.read();
        if context_id != 0 {
            let slot_hint = (context_id & 0xFF) as u8;
            // 1. Canonical `(inst_ctx << 8) | dev_slot` fast path (O(1) exact match).
            if slot_hint != 0 {
                let exact = (context_id, slot_hint);
                if let Some(owned) = devs.get(&exact) {
                    if owned.owner_group_id == owner_group {
                        return Some((exact, Arc::clone(owned)));
                    }
                    return None;
                }
            }
            // 2. Plain `inst_ctx` match (e.g. callers passing unshifted `context_id`).
            if let Some((&k, owned)) = devs
                .iter()
                .find(|(&(ctx, _), o)| ctx == context_id && o.owner_group_id == owner_group)
            {
                return Some((k, Arc::clone(owned)));
            }
            // 3. Legacy `(0, slot_hint)` match for single-context callers passing raw `device_slot`.
            if slot_hint != 0 && (context_id >> 8) == 0 {
                let legacy = (0, slot_hint);
                if let Some(owned) = devs.get(&legacy) {
                    if owned.owner_group_id == owner_group {
                        return Some((legacy, Arc::clone(owned)));
                    }
                }
            }
            return None;
        }
        // When `context_id == 0`, NEVER fall back to a device owned by a different client group!
        if let Some(k) = *self.active_device_key.lock() {
            if let Some(owned) = devs.get(&k) {
                if owned.owner_group_id == owner_group {
                    return Some((k, Arc::clone(owned)));
                }
            }
        }
        devs.iter()
            .find(|(_, o)| o.owner_group_id == owner_group)
            .map(|(&k, o)| (k, Arc::clone(o)))
    }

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
                    Err(e) => error_outcome(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateDevice failed: {e:?}"),
                    ),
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
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES | op::OP_VK_CREATE_COMPUTE_PIPELINES => {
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
                    | op::OP_VK_DESTROY_PIPELINE_CACHE => {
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

    pub fn teardown(&self, status_block: Option<StatusBlockRef<'_>>) {
        let drained: Vec<Arc<OwnedVmDevice>> = {
            let mut devs = self.devices.write();
            *self.active_device_key.lock() = None;
            devs.drain().map(|(_, o)| o).collect()
        };
        for owned in drained {
            owned.destroy(status_block);
        }
        self.cuda.destroy_all(status_block);
        if !self.detached.swap(true, Ordering::AcqRel) {
            self.services.vram_ledger.detach_session(&self.vm_id);
            self.services.scheduler.detach_session(&self.vm_id);
        }
    }
}

impl Drop for VmSession {
    fn drop(&mut self) {
        self.teardown(None);
    }
}

pub(super) fn encode_error(
    vk_result: i32,
    code: HeliosErrorCode,
    msg: impl Into<String>,
) -> Vec<u8> {
    let mut w = BinWriter::new();
    let _ = ErrorReplyPayload {
        vk_result,
        helios_err: code as u32,
        message: msg.into(),
    }
    .encode(&mut w);
    w.into_vec()
}

fn error_outcome(vk_result: i32, code: HeliosErrorCode, msg: impl Into<String>) -> DispatchOutcome {
    DispatchOutcome {
        reply: Some((FLAG_ERROR, encode_error(vk_result, code, msg))),
        async_event: None,
    }
}
