//! Internal resource table entries, `WsiSyncSlotPool`, `DispatchOutcome`, and `ReplayScratch`.

use super::*;

/// Session-wide pool of `HostStatusBlock::sync_slots[384..480]` pairs and unique `surface_id`s
/// shared across all `VmVkDevice` instances inside a `VmSession` so concurrent guest applications
/// with active swapchains never collide on WSI sync slots or HPRS surface IDs.
pub struct WsiSyncSlotPool {
    pub(super) free_wsi_sync_slots: Vec<(u16, u16)>,
    pub(super) next_surface_id: u64,
}

impl Default for WsiSyncSlotPool {
    fn default() -> Self {
        // Pre-populate all 48 disjoint pairs in [384..480) (popped top-down from 478..384).
        let mut pairs = Vec::with_capacity((SYNC_SLOT_COUNT.saturating_sub(384)) / 2);
        let mut slot = 384u16;
        while (slot as usize) + 1 < SYNC_SLOT_COUNT {
            pairs.push((slot, slot + 1));
            slot += 2;
        }
        Self {
            free_wsi_sync_slots: pairs,
            next_surface_id: 1,
        }
    }
}

impl WsiSyncSlotPool {
    pub fn alloc_pair(&mut self) -> Option<(u16, u16)> {
        self.free_wsi_sync_slots.pop()
    }

    pub fn free_pair(&mut self, pair: (u16, u16)) {
        if pair.0 >= 384
            && pair.1 == pair.0 + 1
            && (pair.1 as usize) < SYNC_SLOT_COUNT
            && !self.free_wsi_sync_slots.contains(&pair)
        {
            self.free_wsi_sync_slots.push(pair);
        }
    }

    pub fn alloc_surface_id(&mut self) -> u64 {
        let id = self.next_surface_id;
        self.next_surface_id = self.next_surface_id.wrapping_add(1).max(1);
        id
    }
}

/// Result of dispatching a single decoded packet against `VmVkDevice`.
pub struct DispatchOutcome {
    /// Reply payload to send on `CompRing`/stream when `FLAG_SYNC_REPLY` was set.
    pub reply: Option<(u16, Vec<u8>)>,
    /// Optional unsolicited Host -> Guest async event (`OP_EVT_*`) for `CompRing[0]`.
    pub async_event: Option<(u16, Vec<u8>)>,
}

impl DispatchOutcome {
    pub(crate) fn none() -> Self {
        Self {
            reply: None,
            async_event: None,
        }
    }

    pub(crate) fn ok_reply(payload: Vec<u8>) -> Self {
        Self {
            reply: Some((0, payload)),
            async_event: None,
        }
    }

    pub(crate) fn err_reply(vk_result: i32, code: HeliosErrorCode, msg: impl Into<String>) -> Self {
        let message = msg.into();
        log::warn!("helios-host err_reply vk_result={vk_result} code={code:?}: {message}");
        let mut w = BinWriter::new();
        let err = ErrorReplyPayload {
            vk_result,
            helios_err: code as u32,
            message,
        };
        let _ = err.encode(&mut w);
        Self {
            reply: Some((FLAG_ERROR, w.into_vec())),
            async_event: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Object Resource Entries
// ---------------------------------------------------------------------------

pub(super) enum MemoryBacking {
    /// Real host `vkAllocateMemory` (`DEVICE_LOCAL` or fallback `HOST_VISIBLE`).
    HostAllocated {
        vk_memory: vk::DeviceMemory,
        size: u64,
        is_device_local: bool,
        is_host_visible: bool,
        /// Persistently mapped host CPU pointer for `is_host_visible` allocations (eliminates
        /// per-chunk `vkMapMemory`/`vkUnmapMemory` kernel ioctls on `AF_VSOCK` `HostShadow` sync).
        mapped_ptr: *mut u8,
    },
    /// Zero-copy sub-allocation inside a pre-imported `COHERENT_SHM` super-slab.
    CoherentShm {
        super_slab_id: u16,
        slab_offset: u64,
        size: u64,
    },
}

// SAFETY: `MemoryBacking` is exclusively owned by `VmVkDevice::memories` behind the device lock.
unsafe impl Send for MemoryBacking {}
unsafe impl Sync for MemoryBacking {}

pub(crate) struct BufferEntry {
    pub(super) flags: u32,
    pub(super) size: u64,
    pub(super) usage: u32,
    pub(super) usage2: u64,
    pub(super) sharing_mode: u32,
    pub(super) queue_family_indices: Vec<u32>,
    pub(crate) vk_buffer: Option<vk::Buffer>,
    pub(crate) bound_to_shm: bool,
    /// `(super_slab_id, slab_byte_offset)` when bound to `COHERENT_SHM` (enables host-side
    /// zero-copy dirty-row diffing and optional `RLE4` compaction for `ReadbackShm`).
    pub(crate) shm_binding: Option<(u16, u64)>,
}

pub(crate) struct ImageEntry {
    pub(crate) vk_image: vk::Image,
    pub(super) owned_by_swapchain: bool,
    pub(super) bound: bool,
}

pub(crate) struct ShaderEntry {
    pub(crate) vk_module: vk::ShaderModule,
    #[allow(dead_code)]
    pub(crate) blake3_hash: [u8; 32],
}

/// Host descriptor pool with transparent overflow pool chaining (Spec 03 §1.2 Class B).
pub(crate) struct HostDescriptorPoolEntry {
    pub(crate) flags: vk::DescriptorPoolCreateFlags,
    pub(crate) max_sets: u32,
    pub(crate) pool_sizes: Vec<vk::DescriptorPoolSize>,
    /// Optional `VK_EXT_mutable_descriptor_type` lists preserved for chained overflow pools.
    pub(crate) mutable_type_lists: Vec<Vec<vk::DescriptorType>>,
    pub(crate) pools: Vec<vk::DescriptorPool>,
    /// Tracks all descriptor set handles currently allocated from this pool so reset/destroy
    /// evicts them from `VmVkDevice::descriptor_sets` immediately (preventing host UAF).
    pub(crate) owned_sets: HashSet<HeliosHandle>,
}

pub(crate) struct QueryPoolEntry {
    pub(crate) vk_pool: vk::QueryPool,
    pub(crate) query_count: u32,
    pub(crate) values_per_query: u32,
}

pub(crate) struct DescriptorSetEntry {
    pub(crate) vk_set: vk::DescriptorSet,
    pub(crate) pool_handle: HeliosHandle,
    pub(crate) actual_vk_pool: vk::DescriptorPool,
}

pub(crate) struct FenceEntry {
    pub(crate) vk_fence: vk::Fence,
    pub(crate) sync_slot_idx: Option<u16>,
    pub(crate) pending_epoch: u64,
}

pub(crate) struct SemaphoreEntry {
    pub(crate) vk_semaphore: vk::Semaphore,
    pub(crate) is_timeline: bool,
    pub(crate) sync_slot_idx: Option<u16>,
}

/// Deferred GPU job retirement tracked asynchronously by `RetirePoller` (H2).
pub(super) struct PendingRetire {
    pub(super) recycle_sem: vk::Semaphore,
    pub(super) retire_val: u64,
    pub(super) fence_slot: Option<(u16, u64)>,
    pub(super) timeline_updates: Vec<(u16, u64)>,
    pub(super) ts_query: Option<(vk::QueryPool, u32, Arc<[AtomicBool; CMD_RING_SLOTS]>, usize)>,
    pub(super) provisional_ns: u64,
}

impl PendingRetire {
    pub(super) fn release_ts_slot(&self) {
        if let Some((_, _, ref busy_arr, slot_idx)) = self.ts_query {
            busy_arr[slot_idx].store(false, Ordering::Release);
        }
    }
}

pub(super) struct RetirePollerState {
    pub(super) stop: bool,
    pub(super) pending: VecDeque<(PendingRetire, Option<String>)>,
    /// Semaphores being synchronously drained by `drain_semaphore()` prior to `vkDestroySemaphore`.
    pub(super) draining_sems: Vec<vk::Semaphore>,
    /// Monotonic epoch incremented whenever the poller purges `draining_sems` outside `vkWaitSemaphores`.
    pub(super) drain_ack_epoch: u64,
    /// `true` while the poller thread is parked inside `vkWaitSemaphores`.
    pub(super) waiting_in_vk: bool,
    /// Snapshot of `(recycle_sem, min_retire_val)` currently passed to `vkWaitSemaphores`.
    pub(super) watched_sems: Vec<(vk::Semaphore, u64)>,
    /// Highest value signaled on `wakeup_sem` so far (strictly monotonic under `lock`).
    pub(super) wakeup_next_val: u64,
    /// Number of currently tracked in-flight retire jobs (for non-blocking `/shm-diag`).
    pub(super) in_flight_count: usize,
    /// Last 24 semaphore-touching sync ops (`ACQUIRE`/`SUBMIT`/`SIGNAL`/`PRESENT`) for watchdog dump.
    pub(super) recent_sync_ops: VecDeque<String>,
}

struct TrackedRetire {
    job: PendingRetire,
    enqueued_ns: u64,
    last_warn_ns: u64,
    diag_label: Option<String>,
}

fn purge_draining_jobs(in_flight: &mut Vec<TrackedRetire>, g: &mut RetirePollerState) {
    g.pending.retain(|(job, _)| {
        if g.draining_sems.contains(&job.recycle_sem) {
            job.release_ts_slot();
            false
        } else {
            true
        }
    });
    let mut i = 0;
    while i < in_flight.len() {
        if g.draining_sems.contains(&in_flight[i].job.recycle_sem) {
            let entry = in_flight.swap_remove(i);
            entry.job.release_ts_slot();
        } else {
            i += 1;
        }
    }
    g.in_flight_count = in_flight.len();
    g.drain_ack_epoch = g.drain_ack_epoch.saturating_add(1);
}

/// Background completion poller ensuring GPU jobs taking `> 50 µs` always mirror
/// `fence_epoch` / timeline semaphore values into `HostStatusBlock::sync_slots` and
/// report real GPU timestamps to `DrrScheduler` (H2) without head-of-line starvation.
///
/// Uses a dedicated host-signaled timeline `wakeup_sem` inside `vkWaitSemaphores(ANY_BIT)` so
/// newly submitted jobs on sibling queues, `drain_semaphore()`, and `stop_and_join()` wake
/// the poller in `< 5 µs` instead of waiting for a 10 ms poll timeout.
pub(super) struct RetirePoller {
    pub(super) shared: Arc<(Mutex<RetirePollerState>, Condvar)>,
    device: Arc<ash::Device>,
    wakeup_sem: Option<vk::Semaphore>,
    pub(super) thread: Option<JoinHandle<()>>,
}

impl RetirePoller {
    pub(super) fn spawn(
        vm_id: String,
        device: Arc<ash::Device>,
        shm: Option<ShmRegion>,
        scheduler: Arc<DrrScheduler>,
        timestamp_period: f32,
    ) -> Self {
        let mut tl_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut tl_ci);
        // SAFETY: `device` is a live Vulkan 1.2+ device supporting timeline semaphores.
        let wakeup_sem = unsafe { device.create_semaphore(&sem_ci, None) }.ok();

        let shared = Arc::new((
            Mutex::new(RetirePollerState {
                stop: false,
                pending: VecDeque::new(),
                draining_sems: Vec::new(),
                drain_ack_epoch: 0,
                waiting_in_vk: false,
                watched_sems: Vec::new(),
                wakeup_next_val: 0,
                in_flight_count: 0,
                recent_sync_ops: VecDeque::with_capacity(24),
            }),
            Condvar::new(),
        ));
        let shared_bg = Arc::clone(&shared);
        let bg_device = Arc::clone(&device);
        let thread = std::thread::Builder::new()
            .name(format!("helios-retire-{vm_id}"))
            .spawn(move || {
                let (lock, cvar) = &*shared_bg;
                let mut in_flight: Vec<TrackedRetire> = Vec::new();
                let mut wait_sems: Vec<vk::Semaphore> = Vec::new();
                let mut wait_vals: Vec<u64> = Vec::new();
                let wait_timeout_ns = if wakeup_sem.is_some() {
                    50_000_000
                } else {
                    10_000_000
                };
                loop {
                    {
                        let mut g = lock.lock();
                        loop {
                            if !g.draining_sems.is_empty() {
                                purge_draining_jobs(&mut in_flight, &mut g);
                                cvar.notify_all();
                            }
                            if g.stop {
                                for entry in in_flight.drain(..) {
                                    entry.job.release_ts_slot();
                                }
                                for (job, _) in g.pending.drain(..) {
                                    job.release_ts_slot();
                                }
                                g.in_flight_count = 0;
                                cvar.notify_all();
                                return;
                            }
                            if !g.pending.is_empty() {
                                let now_enq = crate::present::monotonic_ns();
                                for (job, diag_label) in g.pending.drain(..) {
                                    in_flight.push(TrackedRetire {
                                        job,
                                        enqueued_ns: now_enq,
                                        last_warn_ns: 0,
                                        diag_label,
                                    });
                                }
                                if !g.draining_sems.is_empty() {
                                    purge_draining_jobs(&mut in_flight, &mut g);
                                    cvar.notify_all();
                                }
                            }
                            g.in_flight_count = in_flight.len();
                            if !in_flight.is_empty() {
                                break;
                            }
                            cvar.wait(&mut g);
                        }

                        // Wait with ANY_BIT across ALL in-flight queues (deduplicated per
                        // `recycle_sem` using the earliest pending `retire_val` on each queue)
                        // plus host-signaled `wakeup_sem` so sibling queue submissions wake
                        // `vkWaitSemaphores` in `< 5 µs`.
                        wait_sems.clear();
                        wait_vals.clear();
                        for entry in &in_flight {
                            let job = &entry.job;
                            if let Some(pos) = wait_sems.iter().position(|&s| s == job.recycle_sem)
                            {
                                if job.retire_val < wait_vals[pos] {
                                    wait_vals[pos] = job.retire_val;
                                }
                            } else {
                                wait_sems.push(job.recycle_sem);
                                wait_vals.push(job.retire_val);
                            }
                        }
                        g.watched_sems.clear();
                        for (&s, &v) in wait_sems.iter().zip(wait_vals.iter()) {
                            g.watched_sems.push((s, v));
                        }
                        if let Some(wsem) = wakeup_sem {
                            wait_sems.push(wsem);
                            wait_vals.push(g.wakeup_next_val.saturating_add(1));
                        }
                        g.waiting_in_vk = true;
                    }

                    let wi = vk::SemaphoreWaitInfo::default()
                        .flags(vk::SemaphoreWaitFlags::ANY)
                        .semaphores(&wait_sems)
                        .values(&wait_vals);
                    // SAFETY: All semaphores in `wait_sems` belong to `bg_device` and remain alive
                    // until either `drain_semaphore()` completes or `stop_and_join()` finishes in Stage 0.
                    match unsafe { bg_device.wait_semaphores(&wi, wait_timeout_ns) } {
                        Ok(()) | Err(vk::Result::TIMEOUT) => {}
                        Err(e) => {
                            log::warn!(
                                "helios-host RetirePoller wait_semaphores failed vm={vm_id}: {e:?}"
                            );
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                let mut g = lock.lock();
                                g.waiting_in_vk = false;
                                g.watched_sems.clear();
                                for entry in in_flight.drain(..) {
                                    entry.job.release_ts_slot();
                                }
                                g.in_flight_count = 0;
                                if !g.draining_sems.is_empty() {
                                    purge_draining_jobs(&mut in_flight, &mut g);
                                    cvar.notify_all();
                                }
                                continue;
                            }
                        }
                    }

                    {
                        let mut g = lock.lock();
                        g.waiting_in_vk = false;
                        g.watched_sems.clear();
                        if !g.draining_sems.is_empty() {
                            purge_draining_jobs(&mut in_flight, &mut g);
                            cvar.notify_all();
                        }
                        if g.stop {
                            for entry in in_flight.drain(..) {
                                entry.job.release_ts_slot();
                            }
                            for (job, _) in g.pending.drain(..) {
                                job.release_ts_slot();
                            }
                            g.in_flight_count = 0;
                            cvar.notify_all();
                            return;
                        }
                    }

                    // Drain every job whose timeline semaphore has reached `retire_val`, and
                    // emit a 3-second `[RETIRE-WATCHDOG]` log if any job stalls so timeline
                    // semaphore deadlocks can never fail silently.
                    let now_check_ns = crate::present::monotonic_ns();
                    let mut i = 0;
                    while i < in_flight.len() {
                        let completed = unsafe {
                            bg_device.get_semaphore_counter_value(in_flight[i].job.recycle_sem)
                        };
                        let done = match completed {
                            Ok(cur) => cur >= in_flight[i].job.retire_val,
                            Err(_) => true,
                        };
                        if !done {
                            let elapsed_ns = now_check_ns.saturating_sub(in_flight[i].enqueued_ns);
                            if elapsed_ns >= 3_000_000_000
                                && (in_flight[i].last_warn_ns == 0
                                    || now_check_ns.saturating_sub(in_flight[i].last_warn_ns)
                                        >= 10_000_000_000)
                            {
                                in_flight[i].last_warn_ns = now_check_ns;
                                let trace: Vec<String> = {
                                    let g = lock.lock();
                                    g.recent_sync_ops.iter().cloned().collect()
                                };
                                log::error!(
                                    "[RETIRE-WATCHDOG] vm={} STALLED {}ms sem={:?} cur={:?} target={} fence_slot={:?} timeline_updates={:?} info={:?}\n  recent_sync_ops:\n    {}",
                                    vm_id,
                                    elapsed_ns / 1_000_000,
                                    in_flight[i].job.recycle_sem,
                                    completed,
                                    in_flight[i].job.retire_val,
                                    in_flight[i].job.fence_slot,
                                    in_flight[i].job.timeline_updates,
                                    in_flight[i].diag_label.as_deref().unwrap_or("-"),
                                    trace.join("\n    ")
                                );
                            }
                            i += 1;
                            continue;
                        }
                        let job = in_flight.swap_remove(i).job;
                        if let Some(ref region) = shm {
                            let sb = region.status_block();
                            // Publish timeline semaphore counters BEFORE the fence slot so any
                            // guest waking from `vkWaitForFences` immediately observes the
                            // signaled timeline values in `vkWaitSemaphores(..., timeout=0)`.
                            for &(slot, val) in &job.timeline_updates {
                                sb.write_sync_slot(slot, val);
                            }
                            if let Some((slot, epoch)) = job.fence_slot {
                                sb.write_sync_slot(slot, epoch);
                            }
                        }
                        if let Some((ts_pool, ts_base, ref busy_arr, slot_idx)) = job.ts_query {
                            let mut ticks = [0u64; 2];
                            // SAFETY: `ts_pool` completed via `job.recycle_sem` and `busy_arr[slot_idx]`
                            // prevents `handle_queue_submit2` from resetting this slot until released below.
                            if unsafe {
                                bg_device.get_query_pool_results(
                                    ts_pool,
                                    ts_base,
                                    &mut ticks,
                                    vk::QueryResultFlags::TYPE_64,
                                )
                            }
                            .is_ok()
                            {
                                let delta = ticks[1].saturating_sub(ticks[0]);
                                let gpu_ns = (delta as f64 * timestamp_period as f64) as u64;
                                scheduler.record_gpu_time(&vm_id, job.provisional_ns, gpu_ns);
                            }
                            busy_arr[slot_idx].store(false, Ordering::Release);
                        }
                    }
                }
            })
            .ok();
        Self {
            shared,
            device,
            wakeup_sem,
            thread,
        }
    }

    fn signal_wakeup_locked(&self, g: &mut RetirePollerState) {
        if let Some(wsem) = self.wakeup_sem {
            let next_val = g.wakeup_next_val.saturating_add(1);
            let si = vk::SemaphoreSignalInfo::default()
                .semaphore(wsem)
                .value(next_val);
            // SAFETY: `wsem` stays alive until after `self.thread.join()` in `stop_and_join()`;
            // holding `lock` serializes `wakeup_next_val` so timeline values strictly increase.
            if unsafe { self.device.signal_semaphore(&si) }.is_ok() {
                g.wakeup_next_val = next_val;
            }
        }
    }

    pub(super) fn record_sync_op(&self, line: String) {
        let (lock, _) = &*self.shared;
        let mut g = lock.lock();
        if g.recent_sync_ops.len() >= 24 {
            g.recent_sync_ops.pop_front();
        }
        g.recent_sync_ops.push_back(line);
    }

    pub(super) fn in_flight_count(&self) -> usize {
        self.shared
            .0
            .try_lock()
            .map_or(0, |g| g.in_flight_count + g.pending.len())
    }

    pub(super) fn enqueue(&self, job: PendingRetire) {
        self.enqueue_with_label(job, None);
    }

    pub(super) fn enqueue_with_label(&self, job: PendingRetire, diag_label: Option<String>) {
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock();
        if !g.stop {
            // Wake `vkWaitSemaphores` in `< 5 µs` only when the poller is parked in Vulkan AND
            // this job introduces an unwatched semaphore or an earlier target value (so single-queue
            // bursts incur zero extra `vkSignalSemaphore` calls).
            let needs_vk_wake = g.waiting_in_vk
                && !g
                    .watched_sems
                    .iter()
                    .any(|&(s, v)| s == job.recycle_sem && v <= job.retire_val);
            g.pending.push_back((job, diag_label));
            if needs_vk_wake {
                self.signal_wakeup_locked(&mut g);
            }
            cvar.notify_one();
        } else {
            job.release_ts_slot();
        }
    }

    /// Enqueues an arbitrary timeline semaphore (e.g. a swapchain present/encode timeline) whose
    /// completion mirrors `timeline_updates` (`(sync_slot, value)`) into `HostStatusBlock`.
    #[allow(dead_code)]
    pub(super) fn enqueue_timeline_slots(
        &self,
        sem: vk::Semaphore,
        target_val: u64,
        timeline_updates: Vec<(u16, u64)>,
    ) {
        self.enqueue_timeline_slots_with_label(sem, target_val, timeline_updates, None);
    }

    #[allow(dead_code)]
    pub(super) fn enqueue_timeline_slots_with_label(
        &self,
        sem: vk::Semaphore,
        target_val: u64,
        timeline_updates: Vec<(u16, u64)>,
        diag_label: Option<String>,
    ) {
        self.enqueue_with_label(
            PendingRetire {
                recycle_sem: sem,
                retire_val: target_val,
                fence_slot: None,
                timeline_updates,
                ts_query: None,
                provisional_ns: 0,
            },
            diag_label,
        );
    }

    /// Synchronously purges all pending/in-flight jobs referencing `sem` and blocks until the
    /// poller thread confirms `sem` is no longer passed to `vkWaitSemaphores` or queried.
    /// Call before `vkDestroySemaphore(sem)` (e.g. swapchain teardown) to guarantee UAF freedom.
    #[allow(dead_code)]
    pub(super) fn drain_semaphore(&self, sem: vk::Semaphore) {
        if sem == vk::Semaphore::null() {
            return;
        }
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock();
        g.pending.retain(|(job, _)| {
            if job.recycle_sem == sem {
                job.release_ts_slot();
                false
            } else {
                true
            }
        });
        if g.stop || self.thread.is_none() {
            return;
        }
        let target_epoch = g.drain_ack_epoch.saturating_add(1);
        g.draining_sems.push(sem);
        if g.waiting_in_vk {
            self.signal_wakeup_locked(&mut g);
        }
        cvar.notify_all();
        while !g.stop && g.drain_ack_epoch < target_epoch {
            cvar.wait(&mut g);
        }
        if let Some(pos) = g.draining_sems.iter().position(|&s| s == sem) {
            g.draining_sems.swap_remove(pos);
        }
    }

    pub(super) fn stop_and_join(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut g = lock.lock();
            g.stop = true;
            for (job, _) in g.pending.drain(..) {
                job.release_ts_slot();
            }
            if g.waiting_in_vk {
                self.signal_wakeup_locked(&mut g);
            }
            cvar.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
        if let Some(wsem) = self.wakeup_sem.take() {
            // SAFETY: Poller thread has joined above; no thread can touch `wsem` anymore.
            unsafe {
                self.device.destroy_semaphore(wsem, None);
            }
        }
    }
}

pub(super) struct QueueState {
    pub(super) queue: vk::Queue,
    pub(super) cmd_pool: vk::CommandPool,
    pub(super) recycle_sem: vk::Semaphore,
    pub(super) cmd_ring: Vec<(vk::CommandBuffer, u64)>,
    pub(super) next_slot: usize,
    pub(super) next_retire_val: u64,
    /// Optional `2 * CMD_RING_SLOTS` per-slot timestamp query pool for DRR GPU time accounting (H2).
    pub(super) ts_query_pool: vk::QueryPool,
    /// Per-slot busy flags preventing `cmd_reset_query_pool` from racing with `RetirePoller`.
    pub(super) ts_slot_busy: Arc<[AtomicBool; CMD_RING_SLOTS]>,
}

/// Flat slice-range record for one resolved descriptor write inside `ReplayScratch`.
#[derive(Clone, Copy, Default)]
pub(crate) struct DescWriteRanges {
    pub(crate) dst_set: vk::DescriptorSet,
    pub(crate) dst_binding: u32,
    pub(crate) dst_array_element: u32,
    pub(crate) descriptor_type: vk::DescriptorType,
    pub(crate) img_start: usize,
    pub(crate) img_len: usize,
    pub(crate) buf_start: usize,
    pub(crate) buf_len: usize,
    pub(crate) view_start: usize,
    pub(crate) view_len: usize,
    pub(crate) as_struct_idx: Option<usize>,
    pub(crate) inline_struct_idx: Option<usize>,
    pub(crate) inline_len: u32,
    pub(crate) as_len: u32,
}

/// Pre-allocated scratch buffers cleared between `HCMD` records (0 heap allocs per command).
#[derive(Default)]
pub(crate) struct ReplayScratch {
    pub(crate) aligned_stream: AlignedBuf,
    pub(crate) vk_buffers: Vec<vk::Buffer>,
    pub(crate) vk_offsets: Vec<vk::DeviceSize>,
    pub(crate) vk_desc_sets: Vec<vk::DescriptorSet>,
    pub(crate) mem_barriers: Vec<vk::MemoryBarrier2<'static>>,
    pub(crate) buf_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    pub(crate) img_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    pub(crate) viewports: Vec<vk::Viewport>,
    pub(crate) scissors: Vec<vk::Rect2D>,
    pub(crate) wait_sem_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub(crate) signal_sem_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub(crate) buf_copies: Vec<vk::BufferCopy>,
    pub(crate) img_copies: Vec<vk::ImageCopy>,
    pub(crate) buf_img_copies: Vec<vk::BufferImageCopy>,
    pub(crate) img_blits: Vec<vk::ImageBlit>,
    pub(crate) img_resolves: Vec<vk::ImageResolve>,
    pub(crate) subresource_ranges: Vec<vk::ImageSubresourceRange>,
    pub(crate) clear_values: Vec<vk::ClearValue>,
    pub(crate) clear_attachments: Vec<vk::ClearAttachment>,
    pub(crate) clear_rects: Vec<vk::ClearRect>,
    pub(crate) rendering_colors: Vec<vk::RenderingAttachmentInfo<'static>>,
    pub(crate) push_desc_images: Vec<vk::DescriptorImageInfo>,
    pub(crate) push_desc_buffers: Vec<vk::DescriptorBufferInfo>,
    pub(crate) push_desc_views: Vec<vk::BufferView>,
    pub(crate) push_desc_as: Vec<vk::AccelerationStructureKHR>,
    // Flat reusable scratch buffers for `handle_update_desc_sets` (0 heap allocs/call).
    pub(crate) desc_images: Vec<vk::DescriptorImageInfo>,
    pub(crate) desc_buffers: Vec<vk::DescriptorBufferInfo>,
    pub(crate) desc_views: Vec<vk::BufferView>,
    pub(crate) desc_as: Vec<vk::AccelerationStructureKHR>,
    pub(crate) desc_write_ranges: Vec<DescWriteRanges>,
    pub(crate) desc_as_ranges: Vec<(usize, usize)>,
    pub(crate) desc_inline_indices: Vec<usize>,
    pub(crate) desc_copies: Vec<vk::CopyDescriptorSet<'static>>,
    // Flat reusable scratch buffers for `replay_ray_tracing` (`BUILD_AS` / `BUILD_AS_INDIRECT`).
    pub(crate) rt_geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    pub(crate) rt_ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
}

/// Unified wrapper supporting either `VK_KHR_line_rasterization` or legacy `VK_EXT_line_rasterization`.
pub(crate) enum LineRasterizationDevice {
    Khr(ash::khr::line_rasterization::Device),
    Ext(ash::ext::line_rasterization::Device),
}

impl LineRasterizationDevice {
    #[inline]
    pub(crate) unsafe fn cmd_set_line_stipple(
        &self,
        command_buffer: vk::CommandBuffer,
        line_stipple_factor: u32,
        line_stipple_pattern: u16,
    ) {
        // SAFETY: Caller guarantees `command_buffer` is recording and line rasterization is enabled.
        unsafe {
            match self {
                Self::Khr(d) => d.cmd_set_line_stipple(
                    command_buffer,
                    line_stipple_factor,
                    line_stipple_pattern,
                ),
                Self::Ext(d) => (d.fp().cmd_set_line_stipple_ext)(
                    command_buffer,
                    line_stipple_factor,
                    line_stipple_pattern,
                ),
            }
        }
    }
}

/// Unified wrapper supporting either `VK_KHR_calibrated_timestamps` or `VK_EXT_calibrated_timestamps`.
pub(crate) enum CalibratedTimestampsDevice {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}

impl CalibratedTimestampsDevice {
    pub(crate) unsafe fn get_calibrated_timestamps(
        &self,
        domains: &[i32],
    ) -> Result<(Vec<u64>, u64), vk::Result> {
        // SAFETY: Caller guarantees `self` belongs to an active `VkDevice` with calibrated timestamps enabled.
        unsafe {
            match self {
                Self::Khr(d) => {
                    let infos: Vec<vk::CalibratedTimestampInfoKHR<'_>> = domains
                        .iter()
                        .map(|&td| {
                            vk::CalibratedTimestampInfoKHR::default()
                                .time_domain(vk::TimeDomainKHR::from_raw(td))
                        })
                        .collect();
                    d.get_calibrated_timestamps(&infos)
                }
                Self::Ext(d) => {
                    let infos: Vec<vk::CalibratedTimestampInfoEXT<'_>> = domains
                        .iter()
                        .map(|&td| {
                            vk::CalibratedTimestampInfoEXT::default()
                                .time_domain(vk::TimeDomainEXT::from_raw(td))
                        })
                        .collect();
                    d.get_calibrated_timestamps(&infos)
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use helios_shm::layout::ShmLayoutConfig;
    use helios_shm::region::ShmHostSession;
    use std::time::{Duration, Instant};

    #[test]
    fn retire_poller_wakes_immediately_on_sibling_queue_and_drains_semaphore() {
        let Ok(entry) = (unsafe { ash::Entry::load() }) else {
            return;
        };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app);
        let Ok(instance) = (unsafe { entry.create_instance(&inst_ci, None) }) else {
            return;
        };
        let Ok(pdevs) = (unsafe { instance.enumerate_physical_devices() }) else {
            unsafe { instance.destroy_instance(None) };
            return;
        };
        let Some(&pdev) = pdevs.first() else {
            unsafe { instance.destroy_instance(None) };
            return;
        };
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let q_prios = [1.0f32];
        let q_ci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(0)
            .queue_priorities(&q_prios)];
        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_ci)
            .push_next(&mut feat12);
        let Ok(raw_dev) = (unsafe { instance.create_device(pdev, &dev_ci, None) }) else {
            unsafe { instance.destroy_instance(None) };
            return;
        };
        let device = Arc::new(raw_dev);

        let region = ShmRegion::create_memfd("helios-retire-poller-test", 4 * 1024 * 1024).unwrap();
        let _host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
            .expect("host init");
        let scheduler = Arc::new(DrrScheduler::new(10_000_000));

        let mut tl0 = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_slow = unsafe {
            device
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut tl0),
                    None,
                )
                .unwrap()
        };
        let mut tl1 = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(1);
        let sem_fast = unsafe {
            device
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut tl1),
                    None,
                )
                .unwrap()
        };

        let mut poller = RetirePoller::spawn(
            "test-vm".to_owned(),
            Arc::clone(&device),
            Some(region.clone()),
            scheduler,
            1.0,
        );

        // 1. Park poller inside `vkWaitSemaphores` on unsignaled `sem_slow`.
        poller.enqueue_timeline_slots(sem_slow, 1, vec![(3, 99)]);
        let wait_park = Instant::now();
        while wait_park.elapsed() < Duration::from_millis(50) {
            if poller.shared.0.lock().waiting_in_vk {
                break;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        assert!(poller.shared.0.lock().waiting_in_vk);

        // 2. Enqueue already-signaled `sem_fast` on sibling queue: must wake via `wakeup_sem`
        //    in << 5 ms (NOT blocked for the 50 ms wait_semaphores timeout!).
        let t_fast = Instant::now();
        poller.enqueue_timeline_slots(sem_fast, 1, vec![(7, 42)]);
        while region.status_block().read_sync_slot(7) != Some(42) {
            assert!(
                t_fast.elapsed() < Duration::from_millis(15),
                "RetirePoller did not wake immediately on sibling queue submission: {:?}",
                t_fast.elapsed()
            );
            std::thread::sleep(Duration::from_micros(100));
        }

        // 3. Synchronously drain `sem_slow` while poller is parked on it, then safely destroy it.
        let t_drain = Instant::now();
        poller.drain_semaphore(sem_slow);
        assert!(
            t_drain.elapsed() < Duration::from_millis(15),
            "drain_semaphore stalled: {:?}",
            t_drain.elapsed()
        );
        unsafe {
            device.destroy_semaphore(sem_slow, None);
        }

        poller.stop_and_join();
        unsafe {
            device.destroy_semaphore(sem_fast, None);
            device.destroy_device(None);
            instance.destroy_instance(None);
        }
    }
}
