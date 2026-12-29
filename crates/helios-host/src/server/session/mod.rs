//! Per-VM RPC session state, queue ownership tracking, and lifecycle management.

mod dispatch;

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
    gpu_index: u32,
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
        let gpu_index = services.vm_gpu_index(&vm_id);
        Self::new_with_gpu(vm_id, services, shm_attachment, gpu_index)
    }

    pub fn new_with_gpu(
        vm_id: impl Into<String>,
        services: Arc<HostServices>,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
        gpu_index: u32,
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
            let g = services.vk_instance.select_gpu(gpu_index);
            Some((g.gpu_index, g.device_uuid))
        };
        let effective_gpu_index = assigned_gpu.map_or(gpu_index, |(idx, _)| idx);
        let cuda = CudaSessionDispatcher::with_assigned_gpu(
            vm_id.clone(),
            Arc::clone(&services.vram_ledger),
            assigned_gpu,
        );
        Self {
            vm_id,
            gpu_index: effective_gpu_index,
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

    pub fn gpu_index(&self) -> u32 {
        self.gpu_index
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

    /// Non-blocking snapshot of active Vulkan devices (uses `try_lock` so diagnostics never
    /// deadlock even if a worker thread is stuck holding a device mutex).
    pub fn diag_devices(&self) -> Vec<super::shm_diag::DeviceDiagSnapshot> {
        let Some(devs) = self.devices.try_read() else {
            return Vec::new();
        };
        devs.iter()
            .map(|(&(ctx_id, slot), owned)| {
                let alive = owned.alive.try_read().is_none_or(|g| *g);
                if let Some(dev) = owned.dev.try_lock() {
                    let (fence_count, active_slabs, slab_cap, slab_size_mib, retire_in_flight) =
                        dev.diag_shm_and_fences();
                    super::shm_diag::DeviceDiagSnapshot {
                        context_id: ctx_id,
                        device_slot: slot,
                        owner_group_id: owned.owner_group_id,
                        alive,
                        mutex_locked: false,
                        fence_count,
                        retire_in_flight,
                        active_super_slabs: active_slabs,
                        super_slab_capacity: slab_cap,
                        super_slab_size_mib: slab_size_mib,
                    }
                } else {
                    super::shm_diag::DeviceDiagSnapshot {
                        context_id: ctx_id,
                        device_slot: slot,
                        owner_group_id: owned.owner_group_id,
                        alive,
                        mutex_locked: true,
                        fence_count: 0,
                        retire_in_flight: 0,
                        active_super_slabs: Vec::new(),
                        super_slab_capacity: 0,
                        super_slab_size_mib: 0,
                    }
                }
            })
            .collect()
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
