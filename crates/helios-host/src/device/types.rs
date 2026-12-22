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
    pub(super) pending: VecDeque<PendingRetire>,
}

/// Background completion poller ensuring GPU jobs taking `> 50 µs` always mirror
/// `fence_epoch` / timeline semaphore values into `HostStatusBlock::sync_slots` and
/// report real GPU timestamps to `DrrScheduler` (H2) without head-of-line starvation.
pub(super) struct RetirePoller {
    pub(super) shared: Arc<(Mutex<RetirePollerState>, Condvar)>,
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
        let shared = Arc::new((
            Mutex::new(RetirePollerState {
                stop: false,
                pending: VecDeque::new(),
            }),
            Condvar::new(),
        ));
        let shared_bg = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name(format!("helios-retire-{vm_id}"))
            .spawn(move || {
                let (lock, cvar) = &*shared_bg;
                let mut in_flight: Vec<PendingRetire> = Vec::new();
                let mut wait_sems: Vec<vk::Semaphore> = Vec::new();
                let mut wait_vals: Vec<u64> = Vec::new();
                loop {
                    {
                        let mut g = lock.lock();
                        while in_flight.is_empty() && g.pending.is_empty() && !g.stop {
                            cvar.wait(&mut g);
                        }
                        if g.stop {
                            for job in in_flight.drain(..) {
                                job.release_ts_slot();
                            }
                            for job in g.pending.drain(..) {
                                job.release_ts_slot();
                            }
                            break;
                        }
                        in_flight.extend(g.pending.drain(..));
                    }

                    if in_flight.is_empty() {
                        continue;
                    }

                    // Wait with ANY_BIT across ALL in-flight queues (deduplicated per
                    // `recycle_sem` using the earliest pending `retire_val` on each queue) so a
                    // slow compute job on one queue never starves completions on sibling queues
                    // and drivers never see duplicate semaphore handles in `pSemaphores`!
                    wait_sems.clear();
                    wait_vals.clear();
                    for job in &in_flight {
                        if let Some(pos) = wait_sems.iter().position(|&s| s == job.recycle_sem) {
                            if job.retire_val < wait_vals[pos] {
                                wait_vals[pos] = job.retire_val;
                            }
                        } else {
                            wait_sems.push(job.recycle_sem);
                            wait_vals.push(job.retire_val);
                        }
                    }
                    let wi = vk::SemaphoreWaitInfo::default()
                        .flags(vk::SemaphoreWaitFlags::ANY)
                        .semaphores(&wait_sems)
                        .values(&wait_vals);
                    // SAFETY: All `recycle_sem` handles belong to `device` and remain alive until
                    // `RetirePoller::stop_and_join()` finishes in Stage 0 of `destroy()`.
                    match unsafe { device.wait_semaphores(&wi, 10_000_000) } {
                        Ok(()) | Err(vk::Result::TIMEOUT) => {}
                        Err(e) => {
                            log::warn!(
                                "helios-host RetirePoller wait_semaphores failed vm={vm_id}: {e:?}"
                            );
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                for job in in_flight.drain(..) {
                                    job.release_ts_slot();
                                }
                                continue;
                            }
                        }
                    }

                    // Drain every job whose timeline semaphore has reached `retire_val`.
                    let mut i = 0;
                    while i < in_flight.len() {
                        let completed =
                            unsafe { device.get_semaphore_counter_value(in_flight[i].recycle_sem) };
                        let done = match completed {
                            Ok(cur) => cur >= in_flight[i].retire_val,
                            Err(_) => true,
                        };
                        if !done {
                            i += 1;
                            continue;
                        }
                        let job = in_flight.swap_remove(i);
                        if let Some(ref region) = shm {
                            let sb = region.status_block();
                            if let Some((slot, epoch)) = job.fence_slot {
                                sb.write_sync_slot(slot, epoch);
                            }
                            for &(slot, val) in &job.timeline_updates {
                                sb.write_sync_slot(slot, val);
                            }
                        }
                        if let Some((ts_pool, ts_base, ref busy_arr, slot_idx)) = job.ts_query {
                            let mut ticks = [0u64; 2];
                            // SAFETY: `ts_pool` completed via `job.recycle_sem` and `busy_arr[slot_idx]`
                            // prevents `handle_queue_submit2` from resetting this slot until released below.
                            if unsafe {
                                device.get_query_pool_results(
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
        Self { shared, thread }
    }

    pub(super) fn enqueue(&self, job: PendingRetire) {
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock();
        if !g.stop {
            g.pending.push_back(job);
            cvar.notify_one();
        } else {
            job.release_ts_slot();
        }
    }

    pub(super) fn stop_and_join(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            let mut g = lock.lock();
            g.stop = true;
            for job in g.pending.drain(..) {
                job.release_ts_slot();
            }
            cvar.notify_all();
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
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
