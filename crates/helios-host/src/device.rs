//! Per-VM isolated Vulkan 1.3 Execution Engine (`VmVkDevice`, Specs 03, 04, 05).
//!
//! Features:
//! - Bounded chunked generational handle tables (`GenSlab<T>`) with canonical caps.
//! - Pre-imported `16..=64 MiB` `COHERENT_SHM` super-slabs (`VK_EXT_external_memory_host`) +
//!   lazy `VkBuffer` materialization (`VUID-vkBindBufferMemory-memory-02985`-clean).
//! - Unconditional host `VK_EXT_robustness2` enforcement and `SandboxMode`-gated BDA.
//! - `BufferMemoryReqTable` probed at `size = 1` and `size = 4097` with `SyncFallback` guard.
//! - Host descriptor pool overflow chaining preventing spurious async fragmentation poisoning.
//! - 64-slot timeline-semaphore-recycled command buffer ring per queue + reusable `ReplayScratch`
//!   for zero-allocation `HCMD` command stream replay.
//! - Monotonic `fence_epoch: u64` signaling into `HostStatusBlock.sync_slots[480]`.
//! - Canonical 22-stage deterministic reverse-order teardown (`device_wait_idle` skipped when
//!   `device_lost == true`; pre-imported `COHERENT_SHM` freed at Stage 19 before `munmap` at Stage 22).

use crate::cache::{DriverCachePartition, PipelineCas, SpirvCas};
use crate::capabilities::{
    HostGpuCapabilities, HostVulkanInstance, SandboxMode, GUEST_ALLOWED_DEVICE_EXTENSIONS,
};
use crate::coherent_shm::CoherentShmImporter;
use crate::present::{
    build_present_slot_msg, build_register_swapchain_msg, monotonic_ns, HostSwapchainEntry,
    PresentIpcClient, SwapchainImageEntry, MAX_SWAPCHAIN_DIM, MAX_SWAPCHAIN_IMAGES,
};
use crate::scheduler::{AdmitDecision, DrrScheduler};
use crate::slab::{GenSlab, SlabError};
use crate::vram_ledger::{HeliosVramLedger, VramError};
use ash::vk;
use helios_proto::cmd_stream::AlignedBuf;
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::events::{
    AsyncErrorEventPayload, ErrorReplyPayload, ASYNC_ERR_SEVERITY_DEVICE_LOST,
    ASYNC_ERR_SEVERITY_HANDLE_POISONED,
};
use helios_proto::handle::{handle_caps, HandleType, HeliosHandle};
use helios_proto::opcodes::{self as op, HeliosErrorCode};
use helios_proto::present::{
    PresentMode, WsiAcquireSyncReq, WsiCreateSwapchainReq, WsiCreateSwapchainResp,
    WsiDestroySwapchainReq, WsiPresentReq, WsiPresentResp, WsiWaitForPresentReq,
    PRESENT_ACK_STATUS_FALLBACK_STAGING,
};
use helios_proto::vulkan::{
    eds3_bit, AllocateDescriptorSetsReq, AllocateMemoryReq, BindMemoryBatchReq,
    BufferMemoryReqEntry, BufferMemoryReqTable, CreateBufferReq, CreateBufferViewReq,
    CreateComputePipelinesReq, CreateDescriptorPoolReq, CreateDescriptorSetLayoutReq,
    CreateDeviceResp, CreateEventReq, CreateFenceReq, CreateFramebufferReq,
    CreateGraphicsPipelinesReq, CreateImageReq, CreateImageViewReq, CreatePipelineCacheReq,
    CreatePipelineLayoutReq, CreateQueryPoolReq, CreateRenderPassReq, CreateSamplerReq,
    CreateSamplerYcbcrConversionReq, CreateSemaphoreReq, CreateShaderModuleByHashReq,
    CreateShaderModuleReq, DestroyHandleReq, FreeDescriptorSetsReq, GetBufferDeviceAddressReq,
    GetBufferDeviceAddressResp, GetDeviceImageSubresourceLayoutReq, GetEventStatusReq,
    GetImageSubresourceLayoutReq, GetPipelineCacheDataReq, GetQueryPoolResultsReq,
    GetSemaphoreCounterReq, ImageSubresourceLayoutResp, MemoryRequirementsResp,
    MergePipelineCachesReq, QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp,
    RegisterShmMemoryReq, ResetDescriptorPoolReq, ResetEventReq, ResetFencesReq,
    ResetQueryPoolReq, SetEventReq, SignalSemaphoreReq, UpdateDescriptorSetsReq, VkResultResp,
    WaitForFencesReq, WaitSemaphoresReq, WriteMemoryRangeReq,
};
use helios_shm::{ShmRegion, StatusBlockRef, FLAG_ERROR, FLAG_SYNC_REPLY, SYNC_SLOT_COUNT};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

const CMD_RING_SLOTS: usize = 64;

/// Session-wide pool of `HostStatusBlock::sync_slots[384..480]` pairs and unique `surface_id`s
/// shared across all `VmVkDevice` instances inside a `VmSession` so concurrent guest applications
/// with active swapchains never collide on WSI sync slots or HPRS surface IDs.
pub struct WsiSyncSlotPool {
    free_wsi_sync_slots: Vec<(u16, u16)>,
    next_surface_id: u64,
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

enum MemoryBacking {
    /// Real host `vkAllocateMemory` (`DEVICE_LOCAL` or fallback `HOST_VISIBLE`).
    HostAllocated {
        vk_memory: vk::DeviceMemory,
        size: u64,
        is_device_local: bool,
        is_host_visible: bool,
    },
    /// Zero-copy sub-allocation inside a pre-imported `COHERENT_SHM` super-slab.
    CoherentShm {
        super_slab_id: u16,
        slab_offset: u64,
        size: u64,
    },
}

pub(crate) struct BufferEntry {
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_indices: Vec<u32>,
    pub(crate) vk_buffer: Option<vk::Buffer>,
    pub(crate) bound_to_shm: bool,
}

pub(crate) struct ImageEntry {
    pub(crate) vk_image: vk::Image,
    owned_by_swapchain: bool,
    bound: bool,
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
struct PendingRetire {
    recycle_sem: vk::Semaphore,
    retire_val: u64,
    fence_slot: Option<(u16, u64)>,
    timeline_updates: Vec<(u16, u64)>,
    ts_query: Option<(vk::QueryPool, u32, Arc<[AtomicBool; CMD_RING_SLOTS]>, usize)>,
    provisional_ns: u64,
}

impl PendingRetire {
    fn release_ts_slot(&self) {
        if let Some((_, _, ref busy_arr, slot_idx)) = self.ts_query {
            busy_arr[slot_idx].store(false, Ordering::Release);
        }
    }
}

struct RetirePollerState {
    stop: bool,
    pending: VecDeque<PendingRetire>,
}

/// Background completion poller ensuring GPU jobs taking `> 50 µs` always mirror
/// `fence_epoch` / timeline semaphore values into `HostStatusBlock::sync_slots` and
/// report real GPU timestamps to `DrrScheduler` (H2) without head-of-line starvation.
struct RetirePoller {
    shared: Arc<(Mutex<RetirePollerState>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl RetirePoller {
    fn spawn(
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
                        let completed = unsafe {
                            device.get_semaphore_counter_value(in_flight[i].recycle_sem)
                        };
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

    fn enqueue(&self, job: PendingRetire) {
        let (lock, cvar) = &*self.shared;
        let mut g = lock.lock();
        if !g.stop {
            g.pending.push_back(job);
            cvar.notify_one();
        } else {
            job.release_ts_slot();
        }
    }

    fn stop_and_join(&mut self) {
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

struct QueueState {
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    recycle_sem: vk::Semaphore,
    cmd_ring: Vec<(vk::CommandBuffer, u64)>,
    next_slot: usize,
    next_retire_val: u64,
    /// Optional `2 * CMD_RING_SLOTS` per-slot timestamp query pool for DRR GPU time accounting (H2).
    ts_query_pool: vk::QueryPool,
    /// Per-slot busy flags preventing `cmd_reset_query_pool` from racing with `RetirePoller`.
    ts_slot_busy: Arc<[AtomicBool; CMD_RING_SLOTS]>,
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

/// Per-VM isolated Vulkan 1.3 device state.
pub struct VmVkDevice {
    pub(crate) vm_id: String,
    device_slot: u8,
    vk_instance: Arc<HostVulkanInstance>,
    pub(crate) caps: HostGpuCapabilities,
    pub(crate) device: Arc<ash::Device>,
    pub(crate) push_descriptor_ext: Option<ash::khr::push_descriptor::Device>,
    pub(crate) eds2_ext: Option<ash::ext::extended_dynamic_state2::Device>,
    pub(crate) eds3_ext: Option<ash::ext::extended_dynamic_state3::Device>,
    pub(crate) color_write_enable_ext: Option<ash::ext::color_write_enable::Device>,
    pub(crate) maintenance5_ext: Option<ash::khr::maintenance5::Device>,
    pub(crate) transform_feedback_ext: Option<ash::ext::transform_feedback::Device>,
    pub(crate) line_rasterization_ext: Option<LineRasterizationDevice>,
    device_fault_ext: Option<ash::ext::device_fault::Device>,
    pub(crate) active_eds2_logic_op: bool,
    pub(crate) active_eds2_patch_control_points: bool,
    pub(crate) active_eds3_mask: u32,
    pub(crate) active_maintenance6: bool,
    pub(crate) active_vertex_divisor: bool,
    pub(crate) active_depth_clip_control: bool,
    pub(crate) active_depth_clip_enable: bool,
    pub(crate) active_geometry_streams: bool,
    pub(crate) active_provoking_vertex: bool,
    pub(crate) active_image_view_min_lod: bool,
    pub(crate) active_border_color_swizzle: bool,
    bda_active: bool,
    robustness2_active: bool,
    pub(crate) supports_1_3: bool,
    pub(crate) supports_sync2: bool,
    pub(crate) supports_timeline_sem: bool,
    pub(crate) supports_dynamic_rendering: bool,
    device_lost: bool,
    destroyed: bool,
    async_error_count: u32,
    retire_poller: Option<RetirePoller>,

    // Host shared services
    vram_ledger: Arc<HeliosVramLedger>,
    scheduler: Arc<DrrScheduler>,
    spirv_cas: Arc<SpirvCas>,
    pub(crate) pipeline_cas: Arc<PipelineCas>,
    pub(crate) present_ipc: Arc<PresentIpcClient>,

    // Pre-imported COHERENT_SHM super-slabs (Stage 19 freed BEFORE Stage 22 SHM drop!)
    coherent_shm: Option<CoherentShmImporter>,
    shm_keepalive: Option<ShmRegion>,
    buffer_req_table: BufferMemoryReqTable,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    host_visible_cached_is_coherent: bool,
    non_coherent_atom_size: u64,
    host_device_memory_count: u32,
    max_host_device_memory: u32,

    // Queues & per-queue recycled command pools
    primary_queue_family: u32,
    queues: HashMap<(u32, u32), QueueState>,
    pub(crate) scratch: ReplayScratch,

    // Shared read-only host pipeline cache handle (VM-private wrapper)
    pub(crate) shared_pipeline_cache: vk::PipelineCache,

    // Sync-slot allocator for swapchain timeline / present_id slots (top of 384..480) shared
    // across all devices in the owning `VmSession`.
    wsi_pool: Arc<Mutex<WsiSyncSlotPool>>,

    // Bounded chunked generational handle tables (canonical caps from 00-SPEC-REVIEW-SIGN-OFF.md)
    memories: GenSlab<MemoryBacking>,
    pub(crate) buffers: GenSlab<BufferEntry>,
    pub(crate) buffer_views: GenSlab<vk::BufferView>,
    pub(crate) images: GenSlab<ImageEntry>,
    pub(crate) image_views: GenSlab<vk::ImageView>,
    pub(crate) samplers: GenSlab<vk::Sampler>,
    pub(crate) ycbcr_conversions: GenSlab<vk::SamplerYcbcrConversion>,
    pub(crate) shader_modules: GenSlab<ShaderEntry>,
    pub(crate) descriptor_set_layouts: GenSlab<vk::DescriptorSetLayout>,
    pub(crate) descriptor_pools: GenSlab<HostDescriptorPoolEntry>,
    pub(crate) descriptor_sets: GenSlab<DescriptorSetEntry>,
    pub(crate) pipeline_layouts: GenSlab<vk::PipelineLayout>,
    pub(crate) pipeline_caches: GenSlab<vk::PipelineCache>,
    pub(crate) pipelines: GenSlab<vk::Pipeline>,
    pub(crate) render_passes: GenSlab<vk::RenderPass>,
    pub(crate) framebuffers: GenSlab<vk::Framebuffer>,
    pub(crate) fences: GenSlab<FenceEntry>,
    pub(crate) semaphores: GenSlab<SemaphoreEntry>,
    pub(crate) events: GenSlab<vk::Event>,
    pub(crate) query_pools: GenSlab<QueryPoolEntry>,
    pub(crate) swapchains: GenSlab<HostSwapchainEntry>,
}

impl VmVkDevice {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vm_id: impl Into<String>,
        device_slot: u8,
        vk_instance: Arc<HostVulkanInstance>,
        gpu_index: u32,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
        request_bda: bool,
        vram_ledger: Arc<HeliosVramLedger>,
        scheduler: Arc<DrrScheduler>,
        spirv_cas: Arc<SpirvCas>,
        pipeline_cas: Arc<PipelineCas>,
        present_ipc: PresentIpcClient,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Result<Self, vk::Result> {
        Self::new_with_extensions(
            vm_id,
            device_slot,
            vk_instance,
            gpu_index,
            sandbox_mode,
            multi_tenant,
            request_bda,
            &[],
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            present_ipc,
            shm_attachment,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_extensions(
        vm_id: impl Into<String>,
        device_slot: u8,
        vk_instance: Arc<HostVulkanInstance>,
        gpu_index: u32,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
        request_bda: bool,
        requested_extensions: &[String],
        vram_ledger: Arc<HeliosVramLedger>,
        scheduler: Arc<DrrScheduler>,
        spirv_cas: Arc<SpirvCas>,
        pipeline_cas: Arc<PipelineCas>,
        present_ipc: PresentIpcClient,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Result<Self, vk::Result> {
        // C1: Slot 0 is reserved for instance/null handles; logical devices MUST use 1..=255.
        if device_slot == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let vm_id = vm_id.into();
        let caps = vk_instance.select_gpu(gpu_index).clone();
        let instance = vk_instance.instance();

        let supports_1_2 = caps.api_version >= vk::API_VERSION_1_2;
        let supports_1_3 = caps.api_version >= vk::API_VERSION_1_3;

        // Enforce BDA isolation policy (Spec 03 §3.1 & 00-SPEC-REVIEW-SIGN-OFF.md F2).
        let bda_active = request_bda && caps.bda_allowed(sandbox_mode, multi_tenant);
        if request_bda && !bda_active {
            log::warn!(
                "VM '{vm_id}': VK_KHR_buffer_device_address disabled by policy (sandbox={sandbox_mode:?}, multi_tenant={multi_tenant})"
            );
        }

        // Collect host device extensions: host-required + allowlisted guest-requested intersection (M1).
        let guest_allow: HashSet<&str> = GUEST_ALLOWED_DEVICE_EXTENSIONS.iter().copied().collect();
        let mut enabled_ext_set: HashSet<String> = HashSet::new();
        for ext in [
            "VK_EXT_external_memory_host",
            "VK_EXT_robustness2",
            "VK_EXT_device_fault",
            "VK_KHR_external_memory_fd",
            "VK_KHR_external_semaphore_fd",
            "VK_EXT_external_memory_dma_buf",
            "VK_EXT_image_drm_format_modifier",
            "VK_EXT_memory_budget",
            "VK_KHR_push_descriptor",
            "VK_EXT_extended_dynamic_state2",
            "VK_EXT_extended_dynamic_state3",
            "VK_EXT_color_write_enable",
            "VK_EXT_custom_border_color",
            "VK_KHR_load_store_op_none",
            "VK_EXT_load_store_op_none",
            "VK_KHR_index_type_uint8",
            "VK_KHR_line_rasterization",
            "VK_KHR_vertex_attribute_divisor",
            "VK_KHR_maintenance5",
            "VK_KHR_maintenance6",
            "VK_KHR_map_memory2",
            "VK_KHR_dynamic_rendering_local_read",
            "VK_EXT_transform_feedback",
            "VK_EXT_mutable_descriptor_type",
            "VK_EXT_depth_clip_enable",
            "VK_EXT_depth_clip_control",
            "VK_EXT_provoking_vertex",
            "VK_KHR_fragment_shader_barycentric",
        ] {
            if caps.host_extensions.contains(ext) {
                enabled_ext_set.insert(ext.to_owned());
            }
        }
        // Multi-vendor fallback for drivers exposing EXT rather than promoted KHR variants.
        if !enabled_ext_set.contains("VK_KHR_line_rasterization")
            && caps.host_extensions.contains("VK_EXT_line_rasterization")
        {
            enabled_ext_set.insert("VK_EXT_line_rasterization".to_owned());
        }
        if !enabled_ext_set.contains("VK_KHR_vertex_attribute_divisor")
            && caps.host_extensions.contains("VK_EXT_vertex_attribute_divisor")
        {
            enabled_ext_set.insert("VK_EXT_vertex_attribute_divisor".to_owned());
        }
        for req_ext in requested_extensions {
            // WSI swapchain extensions are emulated guest-side via ReadbackShm/DMA-BUF and
            // require `VK_KHR_surface` on the host VkInstance, which headless host omits.
            if req_ext == "VK_KHR_swapchain" || req_ext == "VK_KHR_swapchain_mutable_format" {
                continue;
            }
            if req_ext == "VK_KHR_buffer_device_address" && !bda_active {
                continue;
            }
            if guest_allow.contains(req_ext.as_str()) && caps.host_extensions.contains(req_ext) {
                enabled_ext_set.insert(req_ext.clone());
            }
        }
        let ext_names: Vec<CString> = enabled_ext_set
            .iter()
            .filter_map(|s| CString::new(s.as_str()).ok())
            .collect();
        let ext_ptrs: Vec<*const std::ffi::c_char> = ext_names.iter().map(|s| s.as_ptr()).collect();

        // Build queue create infos (up to 4 queues per non-empty queue family).
        let priorities = [1.0f32; 4];
        let mut q_infos = Vec::new();
        let mut created_families = Vec::new();
        for (idx, qf) in caps.queue_families.iter().enumerate() {
            if qf.queue_count == 0 {
                continue;
            }
            let cnt = qf.queue_count.min(4);
            q_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(idx as u32)
                    .queue_priorities(&priorities[..cnt as usize]),
            );
            created_families.push((idx as u32, cnt));
        }
        let primary_queue_family = caps
            .queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .or_else(|| {
                caps.queue_families
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            })
            .or_else(|| caps.queue_families.iter().enumerate().find(|(_, q)| q.queue_count > 0))
            .map(|(i, _)| i as u32)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;

        // Feature chains: strictly gate every feature bit on queried host GPU support (M1 + Zink)!
        // Enable all host-supported Vulkan 1.0 features except sparse residency (not virtualized).
        let mut f10 = caps.supported_features10;
        f10.sparse_binding = 0;
        f10.sparse_residency_buffer = 0;
        f10.sparse_residency_image2_d = 0;
        f10.sparse_residency_image3_d = 0;
        f10.sparse_residency2_samples = 0;
        f10.sparse_residency4_samples = 0;
        f10.sparse_residency8_samples = 0;
        f10.sparse_residency16_samples = 0;
        f10.sparse_residency_aliased = 0;

        let sf11 = caps.supported_features11;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        if supports_1_2 {
            f11.shader_draw_parameters = vk::Bool32::from(sf11.shader_draw_parameters);
            f11.multiview = vk::Bool32::from(sf11.multiview);
            f11.multiview_geometry_shader = vk::Bool32::from(sf11.multiview_geometry_shader);
            f11.multiview_tessellation_shader =
                vk::Bool32::from(sf11.multiview_tessellation_shader);
            f11.storage_buffer16_bit_access = vk::Bool32::from(sf11.storage_buffer16_bit_access);
            f11.uniform_and_storage_buffer16_bit_access =
                vk::Bool32::from(sf11.uniform_and_storage_buffer16_bit_access);
            f11.storage_push_constant16 = vk::Bool32::from(sf11.storage_push_constant16);
            f11.variable_pointers = vk::Bool32::from(sf11.variable_pointers);
            f11.variable_pointers_storage_buffer =
                vk::Bool32::from(sf11.variable_pointers_storage_buffer);
            f11.sampler_ycbcr_conversion = vk::Bool32::from(sf11.sampler_ycbcr_conversion);
        }
        let sf12 = caps.supported_features12;
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        if supports_1_2 {
            f12.timeline_semaphore = vk::Bool32::from(sf12.timeline_semaphore);
            f12.buffer_device_address = vk::Bool32::from(bda_active && sf12.buffer_device_address);
            f12.descriptor_indexing = vk::Bool32::from(sf12.descriptor_indexing);
            f12.shader_input_attachment_array_dynamic_indexing =
                vk::Bool32::from(sf12.shader_input_attachment_array_dynamic_indexing);
            f12.shader_uniform_texel_buffer_array_dynamic_indexing =
                vk::Bool32::from(sf12.shader_uniform_texel_buffer_array_dynamic_indexing);
            f12.shader_storage_texel_buffer_array_dynamic_indexing =
                vk::Bool32::from(sf12.shader_storage_texel_buffer_array_dynamic_indexing);
            f12.shader_uniform_buffer_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_uniform_buffer_array_non_uniform_indexing);
            f12.shader_sampled_image_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_sampled_image_array_non_uniform_indexing);
            f12.shader_storage_buffer_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_storage_buffer_array_non_uniform_indexing);
            f12.shader_storage_image_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_storage_image_array_non_uniform_indexing);
            f12.shader_input_attachment_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_input_attachment_array_non_uniform_indexing);
            f12.shader_uniform_texel_buffer_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_uniform_texel_buffer_array_non_uniform_indexing);
            f12.shader_storage_texel_buffer_array_non_uniform_indexing =
                vk::Bool32::from(sf12.shader_storage_texel_buffer_array_non_uniform_indexing);
            f12.descriptor_binding_uniform_buffer_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_uniform_buffer_update_after_bind);
            f12.descriptor_binding_sampled_image_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_sampled_image_update_after_bind);
            f12.descriptor_binding_storage_image_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_storage_image_update_after_bind);
            f12.descriptor_binding_storage_buffer_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_storage_buffer_update_after_bind);
            f12.descriptor_binding_uniform_texel_buffer_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_uniform_texel_buffer_update_after_bind);
            f12.descriptor_binding_storage_texel_buffer_update_after_bind =
                vk::Bool32::from(sf12.descriptor_binding_storage_texel_buffer_update_after_bind);
            f12.descriptor_binding_partially_bound =
                vk::Bool32::from(sf12.descriptor_binding_partially_bound);
            f12.descriptor_binding_update_unused_while_pending =
                vk::Bool32::from(sf12.descriptor_binding_update_unused_while_pending);
            f12.descriptor_binding_variable_descriptor_count =
                vk::Bool32::from(sf12.descriptor_binding_variable_descriptor_count);
            f12.runtime_descriptor_array = vk::Bool32::from(sf12.runtime_descriptor_array);
            f12.scalar_block_layout = vk::Bool32::from(sf12.scalar_block_layout);
            f12.uniform_buffer_standard_layout =
                vk::Bool32::from(sf12.uniform_buffer_standard_layout);
            f12.host_query_reset = vk::Bool32::from(sf12.host_query_reset);
            f12.draw_indirect_count = vk::Bool32::from(sf12.draw_indirect_count);
            f12.separate_depth_stencil_layouts =
                vk::Bool32::from(sf12.separate_depth_stencil_layouts);
            // Explicitly disable imagelessFramebuffer on host so Zink/DXVK use normal framebuffers
            // or dynamic rendering instead of unforwarded VkFramebufferAttachmentsCreateInfo.
            f12.imageless_framebuffer = vk::FALSE;
            f12.sampler_mirror_clamp_to_edge = vk::Bool32::from(sf12.sampler_mirror_clamp_to_edge);
            f12.shader_float16 = vk::Bool32::from(sf12.shader_float16);
            f12.shader_int8 = vk::Bool32::from(sf12.shader_int8);
            f12.storage_buffer8_bit_access = vk::Bool32::from(sf12.storage_buffer_8bit_access);
            f12.uniform_and_storage_buffer8_bit_access =
                vk::Bool32::from(sf12.uniform_and_storage_buffer_8bit_access);
            f12.storage_push_constant8 = vk::Bool32::from(sf12.storage_push_constant_8);
            f12.vulkan_memory_model = vk::Bool32::from(sf12.vulkan_memory_model);
            f12.vulkan_memory_model_device_scope =
                vk::Bool32::from(sf12.vulkan_memory_model_device_scope);
            f12.shader_buffer_int64_atomics = vk::Bool32::from(sf12.shader_buffer_int64_atomics);
            f12.shader_shared_int64_atomics = vk::Bool32::from(sf12.shader_shared_int64_atomics);
            f12.shader_output_viewport_index = vk::Bool32::from(sf12.shader_output_viewport_index);
            f12.shader_output_layer = vk::Bool32::from(sf12.shader_output_layer);
            f12.sampler_filter_minmax = vk::Bool32::from(sf12.sampler_filter_minmax);
            f12.shader_subgroup_extended_types =
                vk::Bool32::from(sf12.shader_subgroup_extended_types);
            f12.subgroup_broadcast_dynamic_id =
                vk::Bool32::from(sf12.subgroup_broadcast_dynamic_id);
        }
        let sf13 = caps.supported_features13;
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        if supports_1_3 {
            f13.synchronization2 = vk::Bool32::from(sf13.synchronization2);
            f13.dynamic_rendering = vk::Bool32::from(sf13.dynamic_rendering);
            f13.maintenance4 = vk::Bool32::from(sf13.maintenance4);
            f13.inline_uniform_block = vk::Bool32::from(sf13.inline_uniform_block);
            f13.descriptor_binding_inline_uniform_block_update_after_bind = vk::Bool32::from(
                sf13.descriptor_binding_inline_uniform_block_update_after_bind,
            );
            f13.pipeline_creation_cache_control =
                vk::Bool32::from(sf13.pipeline_creation_cache_control);
            f13.subgroup_size_control = vk::Bool32::from(sf13.subgroup_size_control);
            f13.compute_full_subgroups = vk::Bool32::from(sf13.compute_full_subgroups);
            f13.shader_demote_to_helper_invocation =
                vk::Bool32::from(sf13.shader_demote_to_helper_invocation);
            f13.shader_terminate_invocation = vk::Bool32::from(sf13.shader_terminate_invocation);
            f13.shader_zero_initialize_workgroup_memory =
                vk::Bool32::from(sf13.shader_zero_initialize_workgroup_memory);
            f13.shader_integer_dot_product = vk::Bool32::from(sf13.shader_integer_dot_product);
            f13.robust_image_access = vk::Bool32::from(sf13.robust_image_access);
            f13.private_data = vk::Bool32::from(sf13.private_data);
        }
        let robustness2_active = caps.supports_robustness2;
        let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(caps.robust_buffer_access2)
            .robust_image_access2(caps.robust_image_access2)
            .null_descriptor(caps.null_descriptor);
        let device_fault_active =
            enabled_ext_set.contains("VK_EXT_device_fault") && caps.supports_device_fault_feature;
        let mut fault_feats = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        let color_write_enable_active = enabled_ext_set.contains("VK_EXT_color_write_enable")
            && caps.supports_color_write_enable_feature;
        let mut cwe_feats =
            vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default().color_write_enable(true);
        let custom_border_color_active = enabled_ext_set.contains("VK_EXT_custom_border_color")
            && caps.supports_custom_border_color_feature;
        let mut cbc_feats = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(true)
            .custom_border_color_without_format(caps.supports_custom_border_color_without_format);
        let idx_u8_active = (enabled_ext_set.contains("VK_KHR_index_type_uint8")
            || enabled_ext_set.contains("VK_EXT_index_type_uint8"))
            && caps.supports_index_type_uint8_feature;
        let mut idx_u8_feats =
            vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(true);
        let dcc_active = enabled_ext_set.contains("VK_EXT_depth_clip_control")
            && caps.supports_depth_clip_control_feature;
        let mut dcc_feats =
            vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
        let dcz_active = (enabled_ext_set.contains("VK_KHR_depth_clamp_zero_one")
            || enabled_ext_set.contains("VK_EXT_depth_clamp_zero_one"))
            && caps.supports_depth_clamp_zero_one_feature;
        let mut dcz_feats =
            vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default().depth_clamp_zero_one(true);
        let nscm_active = enabled_ext_set.contains("VK_EXT_non_seamless_cube_map")
            && caps.supports_non_seamless_cube_map_feature;
        let mut nscm_feats =
            vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default().non_seamless_cube_map(true);
        let drua_active = enabled_ext_set.contains("VK_EXT_dynamic_rendering_unused_attachments")
            && caps.supports_dynamic_rendering_unused_attachments_feature;
        let mut drua_feats =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                .dynamic_rendering_unused_attachments(true);
        let afll_active = enabled_ext_set.contains("VK_EXT_attachment_feedback_loop_layout")
            && caps.supports_attachment_feedback_loop_layout_feature;
        let mut afll_feats =
            vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default()
                .attachment_feedback_loop_layout(true);
        let ef = caps.ext_features;
        let i2d3d_active = enabled_ext_set.contains("VK_EXT_image_2d_view_of_3d")
            && (ef.image_2d_view_of_3d || ef.sampler_2d_view_of_3d);
        let mut i2d3d_feats = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default()
            .image2_d_view_of3_d(ef.image_2d_view_of_3d)
            .sampler2_d_view_of3_d(ef.sampler_2d_view_of_3d);
        let min_lod_active = enabled_ext_set.contains("VK_EXT_image_view_min_lod")
            && caps.supports_image_view_min_lod_feature;
        let mut min_lod_feats =
            vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        let bcs_active = enabled_ext_set.contains("VK_EXT_border_color_swizzle")
            && caps.supports_border_color_swizzle_feature;
        let mut bcs_feats = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
            .border_color_swizzle(true)
            .border_color_swizzle_from_image(caps.supports_border_color_swizzle_from_image);
        let m6_active = enabled_ext_set.contains("VK_KHR_maintenance6")
            && caps.supports_maintenance6_feature;
        let mut m6_feats = vk::PhysicalDeviceMaintenance6FeaturesKHR::default().maintenance6(true);
        let drlr_active = enabled_ext_set.contains("VK_KHR_dynamic_rendering_local_read")
            && caps.supports_dynamic_rendering_local_read_feature;
        let mut drlr_feats = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
            .dynamic_rendering_local_read(true);
        let ptlr_active = enabled_ext_set.contains("VK_EXT_primitive_topology_list_restart")
            && caps.supports_primitive_topology_list_restart_feature;
        let mut ptlr_feats = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default()
            .primitive_topology_list_restart(true);
        let f4444_active = enabled_ext_set.contains("VK_EXT_4444_formats")
            && (caps.supports_4444_formats_a4r4g4b4 || caps.supports_4444_formats_a4b4g4r4);
        let mut f4444_feats = vk::PhysicalDevice4444FormatsFeaturesEXT::default()
            .format_a4r4g4b4(caps.supports_4444_formats_a4r4g4b4)
            .format_a4b4g4r4(caps.supports_4444_formats_a4b4g4r4);
        let tf_active = enabled_ext_set.contains("VK_EXT_transform_feedback")
            && caps.supports_transform_feedback;
        let mut tf_feats = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
            .transform_feedback(true)
            .geometry_streams(caps.supports_geometry_streams);
        let mutable_desc_active = (enabled_ext_set.contains("VK_EXT_mutable_descriptor_type")
            || enabled_ext_set.contains("VK_VALVE_mutable_descriptor_type"))
            && caps.supports_mutable_descriptor_type_feature;
        let mut mutable_desc_feats =
            vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default()
                .mutable_descriptor_type(true);

        let eds2_active = enabled_ext_set.contains("VK_EXT_extended_dynamic_state2")
            && (ef.eds2 || ef.eds2_logic_op || ef.eds2_patch_control_points);
        let mut eds2_feats = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
            .extended_dynamic_state2(ef.eds2)
            .extended_dynamic_state2_logic_op(ef.eds2_logic_op)
            .extended_dynamic_state2_patch_control_points(ef.eds2_patch_control_points);

        let eds3_active =
            enabled_ext_set.contains("VK_EXT_extended_dynamic_state3") && ef.eds3_mask != 0;
        let active_eds3_mask = if eds3_active { ef.eds3_mask } else { 0 };
        let mut eds3_feats = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode((active_eds3_mask & eds3_bit::POLYGON_MODE) != 0)
            .extended_dynamic_state3_rasterization_samples(
                (active_eds3_mask & eds3_bit::RASTERIZATION_SAMPLES) != 0,
            )
            .extended_dynamic_state3_sample_mask((active_eds3_mask & eds3_bit::SAMPLE_MASK) != 0)
            .extended_dynamic_state3_alpha_to_coverage_enable(
                (active_eds3_mask & eds3_bit::ALPHA_TO_COVERAGE_ENABLE) != 0,
            )
            .extended_dynamic_state3_alpha_to_one_enable(
                (active_eds3_mask & eds3_bit::ALPHA_TO_ONE_ENABLE) != 0,
            )
            .extended_dynamic_state3_logic_op_enable(
                (active_eds3_mask & eds3_bit::LOGIC_OP_ENABLE) != 0,
            )
            .extended_dynamic_state3_color_blend_enable(
                (active_eds3_mask & eds3_bit::COLOR_BLEND_ENABLE) != 0,
            )
            .extended_dynamic_state3_color_blend_equation(
                (active_eds3_mask & eds3_bit::COLOR_BLEND_EQUATION) != 0,
            )
            .extended_dynamic_state3_color_write_mask(
                (active_eds3_mask & eds3_bit::COLOR_WRITE_MASK) != 0,
            )
            .extended_dynamic_state3_depth_clamp_enable(
                (active_eds3_mask & eds3_bit::DEPTH_CLAMP_ENABLE) != 0,
            )
            .extended_dynamic_state3_depth_clip_enable(
                (active_eds3_mask & eds3_bit::DEPTH_CLIP_ENABLE) != 0,
            )
            .extended_dynamic_state3_provoking_vertex_mode(
                (active_eds3_mask & eds3_bit::PROVOKING_VERTEX_MODE) != 0,
            )
            .extended_dynamic_state3_line_rasterization_mode(
                (active_eds3_mask & eds3_bit::LINE_RASTERIZATION_MODE) != 0,
            )
            .extended_dynamic_state3_line_stipple_enable(
                (active_eds3_mask & eds3_bit::LINE_STIPPLE_ENABLE) != 0,
            )
            .extended_dynamic_state3_depth_clip_negative_one_to_one(
                (active_eds3_mask & eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) != 0,
            )
            .extended_dynamic_state3_tessellation_domain_origin(
                (active_eds3_mask & eds3_bit::TESSELLATION_DOMAIN_ORIGIN) != 0,
            )
            .extended_dynamic_state3_rasterization_stream(
                (active_eds3_mask & eds3_bit::RASTERIZATION_STREAM) != 0,
            );

        let m5_active = enabled_ext_set.contains("VK_KHR_maintenance5") && ef.maintenance5;
        let mut m5_feats = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);

        let vad_active = (enabled_ext_set.contains("VK_KHR_vertex_attribute_divisor")
            || enabled_ext_set.contains("VK_EXT_vertex_attribute_divisor"))
            && (ef.vertex_attribute_instance_rate_divisor
                || ef.vertex_attribute_instance_rate_zero_divisor);
        let mut vad_feats = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default()
            .vertex_attribute_instance_rate_divisor(ef.vertex_attribute_instance_rate_divisor)
            .vertex_attribute_instance_rate_zero_divisor(
                ef.vertex_attribute_instance_rate_zero_divisor,
            );

        let line_rast_active = (enabled_ext_set.contains("VK_KHR_line_rasterization")
            || enabled_ext_set.contains("VK_EXT_line_rasterization"))
            && (ef.rectangular_lines
                || ef.bresenham_lines
                || ef.smooth_lines
                || ef.stippled_rectangular_lines
                || ef.stippled_bresenham_lines
                || ef.stippled_smooth_lines);
        let mut line_rast_feats = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default()
            .rectangular_lines(ef.rectangular_lines)
            .bresenham_lines(ef.bresenham_lines)
            .smooth_lines(ef.smooth_lines)
            .stippled_rectangular_lines(ef.stippled_rectangular_lines)
            .stippled_bresenham_lines(ef.stippled_bresenham_lines)
            .stippled_smooth_lines(ef.stippled_smooth_lines);

        let dce_active = enabled_ext_set.contains("VK_EXT_depth_clip_enable") && ef.depth_clip_enable;
        let mut dce_feats =
            vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);

        let pv_active = enabled_ext_set.contains("VK_EXT_provoking_vertex")
            && (ef.provoking_vertex_last || ef.transform_feedback_preserves_provoking_vertex);
        let mut pv_feats = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default()
            .provoking_vertex_last(ef.provoking_vertex_last)
            .transform_feedback_preserves_provoking_vertex(
                ef.transform_feedback_preserves_provoking_vertex,
            );

        let fsb_active = enabled_ext_set.contains("VK_KHR_fragment_shader_barycentric")
            && ef.fragment_shader_barycentric;
        let mut fsb_feats = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(true);

        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(f10);
        if supports_1_2 {
            features2 = features2.push_next(&mut f11).push_next(&mut f12);
        }
        if supports_1_3 {
            features2 = features2.push_next(&mut f13);
        }
        if robustness2_active {
            features2 = features2.push_next(&mut rob2);
        }
        if device_fault_active {
            features2 = features2.push_next(&mut fault_feats);
        }
        if color_write_enable_active {
            features2 = features2.push_next(&mut cwe_feats);
        }
        if custom_border_color_active {
            features2 = features2.push_next(&mut cbc_feats);
        }
        if idx_u8_active {
            features2 = features2.push_next(&mut idx_u8_feats);
        }
        if dcc_active {
            features2 = features2.push_next(&mut dcc_feats);
        }
        if dcz_active {
            features2 = features2.push_next(&mut dcz_feats);
        }
        if nscm_active {
            features2 = features2.push_next(&mut nscm_feats);
        }
        if drua_active {
            features2 = features2.push_next(&mut drua_feats);
        }
        if afll_active {
            features2 = features2.push_next(&mut afll_feats);
        }
        if i2d3d_active {
            features2 = features2.push_next(&mut i2d3d_feats);
        }
        if min_lod_active {
            features2 = features2.push_next(&mut min_lod_feats);
        }
        if bcs_active {
            features2 = features2.push_next(&mut bcs_feats);
        }
        if m6_active {
            features2 = features2.push_next(&mut m6_feats);
        }
        if drlr_active {
            features2 = features2.push_next(&mut drlr_feats);
        }
        if ptlr_active {
            features2 = features2.push_next(&mut ptlr_feats);
        }
        if f4444_active {
            features2 = features2.push_next(&mut f4444_feats);
        }
        if tf_active {
            features2 = features2.push_next(&mut tf_feats);
        }
        if mutable_desc_active {
            features2 = features2.push_next(&mut mutable_desc_feats);
        }
        if eds2_active {
            features2 = features2.push_next(&mut eds2_feats);
        }
        if eds3_active {
            features2 = features2.push_next(&mut eds3_feats);
        }
        if m5_active {
            features2 = features2.push_next(&mut m5_feats);
        }
        if vad_active {
            features2 = features2.push_next(&mut vad_feats);
        }
        if line_rast_active {
            features2 = features2.push_next(&mut line_rast_feats);
        }
        if dce_active {
            features2 = features2.push_next(&mut dce_feats);
        }
        if pv_active {
            features2 = features2.push_next(&mut pv_feats);
        }
        if fsb_active {
            features2 = features2.push_next(&mut fsb_feats);
        }

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut features2);

        // SAFETY: All feature/extension pointers live on the stack for `create_device`.
        let device = Arc::new(unsafe { instance.create_device(caps.physical_device, &dev_ci, None)? });

        let push_descriptor_ext = enabled_ext_set
            .contains("VK_KHR_push_descriptor")
            .then(|| ash::khr::push_descriptor::Device::new(instance, &device));
        let eds2_ext = eds2_active
            .then(|| ash::ext::extended_dynamic_state2::Device::new(instance, &device));
        let eds3_ext = eds3_active
            .then(|| ash::ext::extended_dynamic_state3::Device::new(instance, &device));
        let color_write_enable_ext = color_write_enable_active
            .then(|| ash::ext::color_write_enable::Device::new(instance, &device));
        let maintenance5_ext = m5_active
            .then(|| ash::khr::maintenance5::Device::new(instance, &device));
        let transform_feedback_ext = tf_active
            .then(|| ash::ext::transform_feedback::Device::new(instance, &device));
        let line_rasterization_ext = if line_rast_active {
            if enabled_ext_set.contains("VK_KHR_line_rasterization") {
                Some(LineRasterizationDevice::Khr(
                    ash::khr::line_rasterization::Device::new(instance, &device),
                ))
            } else if enabled_ext_set.contains("VK_EXT_line_rasterization") {
                Some(LineRasterizationDevice::Ext(
                    ash::ext::line_rasterization::Device::new(instance, &device),
                ))
            } else {
                None
            }
        } else {
            None
        };
        let device_fault_ext = device_fault_active
            .then(|| ash::ext::device_fault::Device::new(instance, &device));

        // Create per-queue 64-slot recycled command buffer rings + internal timeline semaphores.
        // Clean up all partially created Vulkan objects and `device` on any error path!
        let mut queues: HashMap<(u32, u32), QueueState> = HashMap::new();
        let mut queue_init_err: Option<vk::Result> = None;
        'outer_q: for &(qfi, cnt) in &created_families {
            // Require GRAPHICS or COMPUTE so we NEVER inject illegal `vkCmdResetQueryPool` into
            // transfer-only DMA / Copy Engine queues (VUID-vkCmdResetQueryPool-commandBuffer-cmdpool).
            let ts_supported = caps.queue_families.get(qfi as usize).is_some_and(|qf| {
                qf.timestamp_valid_bits > 0
                    && qf
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            });
            for qi in 0..cnt {
                // SAFETY: `(qfi, qi)` was requested in `q_infos`.
                let queue = unsafe { device.get_device_queue(qfi, qi) };
                let pool_ci = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfi)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    );
                // SAFETY: `device` is valid.
                let cmd_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
                    Ok(p) => p,
                    Err(e) => {
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };
                let alloc_ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(CMD_RING_SLOTS as u32);
                // SAFETY: `cmd_pool` belongs to `device`.
                let cbs = match unsafe { device.allocate_command_buffers(&alloc_ci) } {
                    Ok(c) => c,
                    Err(e) => {
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                        }
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };
                let cmd_ring = cbs.into_iter().map(|cb| (cb, 0u64)).collect();

                let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let sem_ci = if caps.supports_timeline_semaphore {
                    vk::SemaphoreCreateInfo::default().push_next(&mut sem_type)
                } else {
                    vk::SemaphoreCreateInfo::default()
                };
                // SAFETY: `device` is valid.
                let recycle_sem = match unsafe { device.create_semaphore(&sem_ci, None) } {
                    Ok(s) => s,
                    Err(e) => {
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                        }
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };

                // H2: Allocate `2 * CMD_RING_SLOTS` per-slot timestamps gated on `timestamp_valid_bits > 0`.
                let ts_query_pool = if ts_supported {
                    let ts_ci = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count((CMD_RING_SLOTS * 2) as u32);
                    // SAFETY: `device` is valid.
                    unsafe { device.create_query_pool(&ts_ci, None) }
                        .unwrap_or(vk::QueryPool::null())
                } else {
                    vk::QueryPool::null()
                };

                queues.insert(
                    (qfi, qi),
                    QueueState {
                        queue,
                        cmd_pool,
                        recycle_sem,
                        cmd_ring,
                        next_slot: 0,
                        next_retire_val: 1,
                        ts_query_pool,
                        ts_slot_busy: Arc::new(core::array::from_fn(|_| AtomicBool::new(false))),
                    },
                );
            }
        }
        if let Some(e) = queue_init_err {
            for (_, qs) in queues.drain() {
                unsafe {
                    if qs.ts_query_pool != vk::QueryPool::null() {
                        device.destroy_query_pool(qs.ts_query_pool, None);
                    }
                    device.destroy_semaphore(qs.recycle_sem, None);
                    device.destroy_command_pool(qs.cmd_pool, None);
                }
            }
            unsafe {
                device.destroy_device(None);
            }
            return Err(e);
        }

        // Probe & pre-import COHERENT_SHM super-slabs if SHM is attached.
        let (coherent_shm, shm_keepalive) = match shm_attachment {
            Some((region, heap_off, heap_size)) => {
                let keepalive = region.clone();
                let importer = CoherentShmImporter::try_probe_and_import(
                    instance,
                    &device,
                    &caps,
                    region,
                    heap_off,
                    heap_size,
                    bda_active,
                );
                (importer, Some(keepalive))
            }
            None => (None, None),
        };

        let (host_device_local_mem_type, host_visible_cached_mem_type) =
            select_host_memory_types(&caps.memory_properties);
        let host_visible_cached_is_coherent = caps
            .memory_properties
            .memory_types
            .get(host_visible_cached_mem_type as usize)
            .is_some_and(|mt| {
                mt.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });
        let non_coherent_atom_size =
            if caps.raw_limits_bytes.len() == core::mem::size_of::<vk::PhysicalDeviceLimits>() {
                // SAFETY: Exact byte size of `vk::PhysicalDeviceLimits`; unaligned read avoids alignment assumptions.
                let lim = unsafe {
                    core::ptr::read_unaligned(
                        caps.raw_limits_bytes
                            .as_ptr()
                            .cast::<vk::PhysicalDeviceLimits>(),
                    )
                };
                lim.non_coherent_atom_size.max(1)
            } else {
                256
            };

        // Probe BufferMemoryReqTable at size = 1 AND size = 4097 (Spec 03 §2.1.3 & F12).
        let buffer_req_table = probe_buffer_memory_req_table(
            &device,
            &caps,
            supports_1_3,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            coherent_shm.as_ref().map(|c| c.host_memory_type_index),
            coherent_shm.as_ref().is_some_and(|c| c.is_host_cached),
            coherent_shm.as_ref().is_some_and(|c| c.bda_compatible),
        );

        // Initialize VM-private read-only host VkPipelineCache from host-validated PipelineCas.
        let initial_cache_data = pipeline_cas.read_initial_data();
        let pc_ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_data);
        // SAFETY: `initial_cache_data` was generated exclusively by the trusted host driver.
        let shared_pipeline_cache = unsafe { device.create_pipeline_cache(&pc_ci, None) }
            .unwrap_or(vk::PipelineCache::null());

        let max_host_device_memory = caps
            .max_memory_allocation_count
            .min(handle_caps::MAX_HOST_DEVICE_MEMORY as u32);
        // H7: Use canonical `handle_caps::MAX_DEVICE_MEMORY` (16_384) for memory slab cap.
        let mem_slab_cap = handle_caps::MAX_DEVICE_MEMORY as u32;

        let supports_sync2 = supports_1_3 && caps.supports_synchronization2;
        let supports_timeline_sem = supports_1_2 && caps.supports_timeline_semaphore;
        let supports_dynamic_rendering = supports_1_3 && caps.supports_dynamic_rendering;

        let retire_poller = supports_timeline_sem.then(|| {
            RetirePoller::spawn(
                vm_id.clone(),
                Arc::clone(&device),
                shm_keepalive.clone(),
                Arc::clone(&scheduler),
                caps.timestamp_period,
            )
        });

        Ok(Self {
            vm_id,
            device_slot,
            vk_instance,
            caps,
            device,
            push_descriptor_ext,
            eds2_ext,
            eds3_ext,
            color_write_enable_ext,
            maintenance5_ext,
            transform_feedback_ext,
            line_rasterization_ext,
            device_fault_ext,
            active_eds2_logic_op: eds2_active && ef.eds2_logic_op,
            active_eds2_patch_control_points: eds2_active && ef.eds2_patch_control_points,
            active_eds3_mask,
            active_maintenance6: m6_active,
            active_vertex_divisor: vad_active,
            active_depth_clip_control: dcc_active,
            active_depth_clip_enable: dce_active,
            active_geometry_streams: tf_active && ef.geometry_streams,
            active_provoking_vertex: pv_active,
            active_image_view_min_lod: min_lod_active,
            active_border_color_swizzle: bcs_active,
            bda_active,
            robustness2_active,
            supports_1_3,
            supports_sync2,
            supports_timeline_sem,
            supports_dynamic_rendering,
            device_lost: false,
            destroyed: false,
            async_error_count: 0,
            retire_poller,
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            present_ipc: Arc::new(present_ipc),
            coherent_shm,
            shm_keepalive,
            buffer_req_table,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            host_visible_cached_is_coherent,
            non_coherent_atom_size,
            host_device_memory_count: 0,
            max_host_device_memory,
            primary_queue_family,
            queues,
            scratch: ReplayScratch::default(),
            shared_pipeline_cache,
            wsi_pool: Arc::new(Mutex::new(WsiSyncSlotPool::default())),
            memories: GenSlab::new(HandleType::DeviceMemory, device_slot, mem_slab_cap),
            buffers: GenSlab::new(
                HandleType::Buffer,
                device_slot,
                handle_caps::MAX_BUFFERS as u32,
            ),
            buffer_views: GenSlab::new(
                HandleType::BufferView,
                device_slot,
                handle_caps::MAX_BUFFER_VIEWS as u32,
            ),
            images: GenSlab::new(
                HandleType::Image,
                device_slot,
                handle_caps::MAX_IMAGES as u32,
            ),
            image_views: GenSlab::new(
                HandleType::ImageView,
                device_slot,
                handle_caps::MAX_IMAGE_VIEWS as u32,
            ),
            samplers: GenSlab::new(
                HandleType::Sampler,
                device_slot,
                handle_caps::MAX_SAMPLERS as u32,
            ),
            ycbcr_conversions: GenSlab::new(HandleType::SamplerYcbcrConversion, device_slot, 1024),
            shader_modules: GenSlab::new(
                HandleType::ShaderModule,
                device_slot,
                handle_caps::MAX_SHADER_MODULES as u32,
            ),
            descriptor_set_layouts: GenSlab::new(
                HandleType::DescriptorSetLayout,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_SET_LAYOUTS as u32,
            ),
            descriptor_pools: GenSlab::new(
                HandleType::DescriptorPool,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_POOLS as u32,
            ),
            descriptor_sets: GenSlab::new(
                HandleType::DescriptorSet,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_SETS as u32,
            ),
            pipeline_layouts: GenSlab::new(
                HandleType::PipelineLayout,
                device_slot,
                handle_caps::MAX_PIPELINE_LAYOUTS as u32,
            ),
            pipeline_caches: GenSlab::new(HandleType::PipelineCache, device_slot, 1024),
            pipelines: GenSlab::new(
                HandleType::Pipeline,
                device_slot,
                handle_caps::MAX_PIPELINES as u32,
            ),
            render_passes: GenSlab::new(
                HandleType::RenderPass,
                device_slot,
                handle_caps::MAX_RENDER_PASSES as u32,
            ),
            framebuffers: GenSlab::new(
                HandleType::Framebuffer,
                device_slot,
                handle_caps::MAX_FRAMEBUFFERS as u32,
            ),
            fences: GenSlab::new(
                HandleType::Fence,
                device_slot,
                handle_caps::MAX_FENCES as u32,
            ),
            semaphores: GenSlab::new(
                HandleType::Semaphore,
                device_slot,
                handle_caps::MAX_SEMAPHORES as u32,
            ),
            events: GenSlab::new(HandleType::Event, device_slot, 4096),
            query_pools: GenSlab::new(
                HandleType::QueryPool,
                device_slot,
                handle_caps::MAX_QUERY_POOLS as u32,
            ),
            swapchains: GenSlab::new(
                HandleType::Swapchain,
                device_slot,
                handle_caps::MAX_SWAPCHAINS as u32,
            ),
        })
    }

    pub fn create_device_response(&self) -> CreateDeviceResp {
        CreateDeviceResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            coherent_shm_active: self.coherent_shm.is_some(),
            super_slab_size: self
                .coherent_shm
                .as_ref()
                .map_or(0, |c| c.super_slab_size),
            super_slab_count: self
                .coherent_shm
                .as_ref()
                .map_or(0, CoherentShmImporter::super_slab_count),
            bda_active: self.bda_active,
            buffer_req_table: self.buffer_req_table.clone(),
        }
    }

    pub fn coherent_shm_active(&self) -> bool {
        self.coherent_shm.is_some()
    }

    pub fn coherent_shm_cached(&self) -> bool {
        self.coherent_shm.as_ref().is_some_and(|c| c.is_host_cached)
    }

    pub fn bda_active(&self) -> bool {
        self.bda_active
    }

    pub fn robustness2_active(&self) -> bool {
        self.robustness2_active
    }

    pub fn device_slot(&self) -> u8 {
        self.device_slot
    }

    pub fn ash_device(&self) -> &ash::Device {
        &self.device
    }

    pub fn primary_queue_family(&self) -> u32 {
        self.primary_queue_family
    }

    pub fn is_device_lost(&self) -> bool {
        self.device_lost
    }

    pub(crate) fn device_lost_outcome(&self, wants_reply: bool) -> DispatchOutcome {
        if wants_reply {
            DispatchOutcome::err_reply(
                vk::Result::ERROR_DEVICE_LOST.as_raw(),
                HeliosErrorCode::DeviceLost,
                "device is lost",
            )
        } else {
            DispatchOutcome::none()
        }
    }

    /// Marks the device lost (e.g. on TDR / `VK_ERROR_DEVICE_LOST`), logs `VK_EXT_device_fault`
    /// diagnostics if supported, and latches `HostStatusBlock`.
    pub fn mark_device_lost(
        &mut self,
        cmd_seq: u64,
        queue_id: u16,
        opcode: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> (u16, Vec<u8>) {
        self.device_lost = true;
        if let Some(ref fault_ext) = self.device_fault_ext {
            let mut counts = vk::DeviceFaultCountsEXT::default();
            // SAFETY: `counts` is a valid stack struct and `VK_EXT_device_fault` is enabled.
            let r1 = unsafe {
                (fault_ext.fp().get_device_fault_info_ext)(
                    self.device.handle(),
                    &mut counts,
                    core::ptr::null_mut(),
                )
            };
            if r1 == vk::Result::SUCCESS || r1 == vk::Result::INCOMPLETE {
                let mut addr_infos =
                    vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
                let mut vendor_infos =
                    vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
                let mut vendor_bin = vec![0u8; (counts.vendor_binary_size as usize).min(64 * 1024)];
                if vendor_bin.len() < counts.vendor_binary_size as usize {
                    counts.vendor_binary_size = 0;
                }
                let mut info = vk::DeviceFaultInfoEXT::default();
                if !addr_infos.is_empty() {
                    info.p_address_infos = addr_infos.as_mut_ptr();
                }
                if !vendor_infos.is_empty() {
                    info.p_vendor_infos = vendor_infos.as_mut_ptr();
                }
                if counts.vendor_binary_size > 0 && !vendor_bin.is_empty() {
                    info.p_vendor_binary_data = vendor_bin.as_mut_ptr().cast();
                }
                // SAFETY: All non-null pointers in `info` point to properly sized Vec buffers matching `counts`.
                let _ = unsafe {
                    (fault_ext.fp().get_device_fault_info_ext)(
                        self.device.handle(),
                        &mut counts,
                        &mut info,
                    )
                };
                // SAFETY: Vulkan guarantees `info.description` is a NUL-terminated fixed C string.
                let desc = unsafe { CStr::from_ptr(info.description.as_ptr()) }.to_string_lossy();
                log::error!(
                    "VM '{}' VK_EXT_device_fault: desc='{}' addr_infos={} vendor_infos={}",
                    self.vm_id,
                    desc,
                    counts.address_info_count,
                    counts.vendor_info_count
                );
                for (ai, a) in addr_infos.iter().take(8).enumerate() {
                    log::error!(
                        "  fault_addr[{ai}]: type={:?} addr=0x{:x} precision={}",
                        a.address_type,
                        a.reported_address,
                        a.address_precision
                    );
                }
                for (vi, v) in vendor_infos.iter().take(8).enumerate() {
                    // SAFETY: `v.description` is a fixed NUL-terminated Vulkan string.
                    let vdesc = unsafe { CStr::from_ptr(v.description.as_ptr()) }.to_string_lossy();
                    log::error!(
                        "  fault_vendor[{vi}]: code=0x{:x} data=0x{:x} desc='{}'",
                        v.vendor_fault_code,
                        v.vendor_fault_data,
                        vdesc
                    );
                }
            }
        }
        let is_first = self.async_error_count == 0;
        self.async_error_count = self.async_error_count.saturating_add(1);
        log::error!(
            "helios-host mark_device_lost vm={} op=0x{:04x} seq={} queue={} count={}",
            self.vm_id,
            opcode,
            cmd_seq,
            queue_id,
            self.async_error_count
        );
        if let Some(sb) = status_block {
            sb.mirror_async_error(
                vk::Result::ERROR_DEVICE_LOST.as_raw(),
                cmd_seq,
                queue_id,
                opcode,
                is_first,
                self.async_error_count,
            );
            sb.set_device_lost();
        }
        let evt = AsyncErrorEventPayload {
            cmd_seq,
            failed_handle: 0,
            vk_result: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            queue_id,
            opcode,
            severity: ASYNC_ERR_SEVERITY_DEVICE_LOST,
            _pad: [0; 7],
        };
        (op::OP_EVT_DEVICE_LOST, bytemuck::bytes_of(&evt).to_vec())
    }

    /// Helper for live GPU compute / graphics integration tests to install a compute pipeline
    /// + descriptor set directly against a `VmVkDevice`'s `GenSlab` tables.
    #[allow(clippy::too_many_arguments)]
    pub fn install_test_compute_pipeline(
        &mut self,
        shader_handle: HeliosHandle,
        dsl_handle: HeliosHandle,
        pl_handle: HeliosHandle,
        pipe_handle: HeliosHandle,
        dp_handle: HeliosHandle,
        ds_handle: HeliosHandle,
        storage_buf_handle: HeliosHandle,
    ) -> Result<(), vk::Result> {
        let shader = self
            .shader_modules
            .get(shader_handle)
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?
            .vk_module;
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        let dsl_ci =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        // SAFETY: `dsl_ci` borrows valid stack data.
        let dsl = unsafe { self.device.create_descriptor_set_layout(&dsl_ci, None)? };
        self.descriptor_set_layouts
            .insert(dsl_handle, dsl)
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

        let pl_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&dsl));
        // SAFETY: `dsl` belongs to `self.device`.
        let pl = unsafe { self.device.create_pipeline_layout(&pl_ci, None)? };
        self.pipeline_layouts
            .insert(pl_handle, pl)
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

        let entry = CString::new("main").expect("valid CStr");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(&entry);
        let cp_ci = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pl);
        // SAFETY: `shader` and `pl` belong to `self.device`.
        let pipes = unsafe {
            self.device
                .create_compute_pipelines(self.shared_pipeline_cache, &[cp_ci], None)
                .map_err(|(_, e)| e)?
        };
        self.pipelines
            .insert(pipe_handle, pipes[0])
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 4,
        };
        let dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4)
            .pool_sizes(std::slice::from_ref(&pool_size));
        // SAFETY: `dp_ci` is valid.
        let dp = unsafe { self.device.create_descriptor_pool(&dp_ci, None)? };
        self.descriptor_pools
            .insert(
                dp_handle,
                HostDescriptorPoolEntry {
                    flags: vk::DescriptorPoolCreateFlags::empty(),
                    max_sets: 4,
                    pool_sizes: vec![pool_size],
                    mutable_type_lists: Vec::new(),
                    pools: vec![dp],
                    owned_sets: HashSet::new(),
                },
            )
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

        let (ds, actual_pool) = self.allocate_descriptor_set_with_chaining_opt_var(dp_handle, dsl, None)?;
        self.descriptor_sets
            .insert(
                ds_handle,
                DescriptorSetEntry {
                    vk_set: ds,
                    pool_handle: dp_handle,
                    actual_vk_pool: actual_pool,
                },
            )
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;
        if let Ok(pool_entry) = self.descriptor_pools.get_mut(dp_handle) {
            pool_entry.owned_sets.insert(ds_handle);
        }

        let buf = self
            .buffers
            .get(storage_buf_handle)
            .ok()
            .and_then(|b| b.vk_buffer)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let buf_info = vk::DescriptorBufferInfo::default()
            .buffer(buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&buf_info));
        // SAFETY: `ds` and `buf` belong to `self.device`.
        unsafe {
            self.device.update_descriptor_sets(&[write], &[]);
        }
        Ok(())
    }

    /// Allocates one descriptor set from `pool_handle`, transparently chaining an internal
    /// overflow `VkDescriptorPool` if the host driver reports fragmentation (`Spec 03 §1.2`).
    pub fn allocate_descriptor_set_with_chaining(
        &mut self,
        pool_handle: HeliosHandle,
        layout: vk::DescriptorSetLayout,
    ) -> Result<vk::DescriptorSet, vk::Result> {
        self.allocate_descriptor_set_with_chaining_opt_var(pool_handle, layout, None)
            .map(|(ds, _)| ds)
    }

    pub(crate) fn allocate_descriptor_set_with_chaining_opt_var(
        &mut self,
        pool_handle: HeliosHandle,
        layout: vk::DescriptorSetLayout,
        variable_descriptor_count: Option<u32>,
    ) -> Result<(vk::DescriptorSet, vk::DescriptorPool), vk::Result> {
        let entry = self
            .descriptor_pools
            .get_mut(pool_handle)
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let active_idx = entry
            .pools
            .len()
            .checked_sub(1)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let active_pool = entry.pools[active_idx];
        let var_counts = [variable_descriptor_count.unwrap_or(0)];
        let use_var = variable_descriptor_count.is_some()
            && self
                .caps
                .supported_features12
                .descriptor_binding_variable_descriptor_count;

        let try_alloc_from = |pool: vk::DescriptorPool| -> Result<vk::DescriptorSet, vk::Result> {
            let mut var_ci = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default()
                .descriptor_counts(&var_counts);
            let mut ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(std::slice::from_ref(&layout));
            if use_var {
                ai = ai.push_next(&mut var_ci);
            }
            // SAFETY: `pool` and `layout` belong to `self.device`.
            let mut sets = unsafe { self.device.allocate_descriptor_sets(&ai)? };
            Ok(sets.remove(0))
        };

        match try_alloc_from(active_pool) {
            Ok(set) => Ok((set, active_pool)),
            Err(vk::Result::ERROR_FRAGMENTED_POOL | vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                // Retry any earlier pools that may have space after `vkFreeDescriptorSets`
                // or `vkResetDescriptorPool`.
                for &pool in entry.pools[..active_idx].iter().rev() {
                    if let Ok(set) = try_alloc_from(pool) {
                        return Ok((set, pool));
                    }
                }
                // Cap chained overflow pools per handle to prevent unbounded memory growth.
                if entry.pools.len() >= 16 {
                    return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
                }
                let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT<'_>> = entry
                    .mutable_type_lists
                    .iter()
                    .map(|ts| vk::MutableDescriptorTypeListEXT::default().descriptor_types(ts))
                    .collect();
                let mut mutable_ci = vk::MutableDescriptorTypeCreateInfoEXT::default()
                    .mutable_descriptor_type_lists(&mutable_lists);
                let mut ci = vk::DescriptorPoolCreateInfo::default()
                    .flags(entry.flags)
                    .max_sets(entry.max_sets.max(16))
                    .pool_sizes(&entry.pool_sizes);
                if !mutable_lists.is_empty() && self.caps.supports_mutable_descriptor_type_feature {
                    ci = ci.push_next(&mut mutable_ci);
                }
                // SAFETY: `ci` borrows valid `entry.pool_sizes` and `mutable_lists`.
                let overflow_pool = unsafe { self.device.create_descriptor_pool(&ci, None)? };
                match try_alloc_from(overflow_pool) {
                    Ok(set) => {
                        entry.pools.push(overflow_pool);
                        Ok((set, overflow_pool))
                    }
                    Err(e) => {
                        // Destroy unused overflow pool immediately instead of leaking it on
                        // incompatible layout / pool size mismatches.
                        // SAFETY: `overflow_pool` was just created and has no allocated sets.
                        unsafe {
                            self.device.destroy_descriptor_pool(overflow_pool, None);
                        }
                        Err(e)
                    }
                }
            }
            Err(e) => Err(e),
        }
    }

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

    fn sync_vk_result(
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

    // -----------------------------------------------------------------------
    // Memory, Buffers & Images
    // -----------------------------------------------------------------------

    fn handle_allocate_memory(
        &mut self,
        req: AllocateMemoryReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.allocation_size == 0 || self.host_device_memory_count >= self.max_host_device_memory
        {
            let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
            let _ = self.memories.insert_poisoned(req.memory_handle, err);
            if wants_reply {
                return DispatchOutcome::err_reply(
                    err,
                    HeliosErrorCode::HandleCapExceeded,
                    "host memory allocation cap exceeded",
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_ALLOCATE_MEMORY,
                    req.memory_handle,
                    err,
                    status_block,
                )),
            };
        }

        let is_device_local = req.memory_type_index == 0;
        let host_mem_type = if is_device_local {
            self.host_device_local_mem_type
        } else {
            self.host_visible_cached_mem_type
        };

        // Charge unified HeliosVramLedger for DEVICE_LOCAL allocations.
        let mut pressure_evt = None;
        if is_device_local {
            match self
                .vram_ledger
                .try_reserve(&self.vm_id, req.allocation_size, status_block)
            {
                Ok(outcome) => {
                    if let Some(pe) = outcome.pressure_event {
                        pressure_evt =
                            Some((op::OP_EVT_VRAM_PRESSURE, bytemuck::bytes_of(&pe).to_vec()));
                    }
                }
                Err(
                    VramError::HardQuotaExceeded { .. }
                    | VramError::HostPoolExhausted { .. }
                    | VramError::UnknownVm(_),
                ) => {
                    let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                    let _ = self.memories.insert_poisoned(req.memory_handle, err);
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            err,
                            HeliosErrorCode::VramQuotaExceeded,
                            "VM VRAM quota exceeded or unknown VM",
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: Some(self.record_async_poison(
                            seq_id,
                            queue_id,
                            op::OP_VK_ALLOCATE_MEMORY,
                            req.memory_handle,
                            err,
                            status_block,
                        )),
                    };
                }
            }
        }

        // M2: Mask guest allocate_flags strictly to allowed bits (`DEVICE_ADDRESS` iff BDA active)
        // and wire `dedicated_image` / `dedicated_buffer` via `VkMemoryDedicatedAllocateInfo`.
        let allowed_mask = if self.bda_active {
            vk::MemoryAllocateFlags::DEVICE_ADDRESS
        } else {
            vk::MemoryAllocateFlags::empty()
        };
        let sanitized_flags = vk::MemoryAllocateFlags::from_raw(req.allocate_flags) & allowed_mask;
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(sanitized_flags);

        let ded_img = if !req.dedicated_image.is_null() {
            self.images.get(req.dedicated_image).ok().map(|i| i.vk_image)
        } else {
            None
        };
        let ded_buf = if !req.dedicated_buffer.is_null() {
            self.buffers
                .get(req.dedicated_buffer)
                .ok()
                .and_then(|b| b.vk_buffer)
        } else {
            None
        };
        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default();
        if let Some(img) = ded_img {
            dedicated_info = dedicated_info.image(img);
        } else if let Some(buf) = ded_buf {
            dedicated_info = dedicated_info.buffer(buf);
        }

        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.allocation_size)
            .memory_type_index(host_mem_type);
        if !sanitized_flags.is_empty() {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }
        if ded_img.is_some() || ded_buf.is_some() {
            alloc_info = alloc_info.push_next(&mut dedicated_info);
        }

        // SAFETY: `alloc_info` references valid stack structs.
        match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(vk_memory) => {
                // Zero-initialize fallback `HOST_VISIBLE` allocations on the host GPU so they
                // match the guest `HostShadow` zero-initialized invariant across ALL allocation
                // sizes (including > 64 KiB DXVK staging/constant chunks). Without this, untouched
                // or all-zero 4 KiB pages skipped by dirty-page hashing would read uninitialized
                // host RAM/VRAM garbage (UI glitches and shader hangs / Xid 109).
                if !is_device_local {
                    if let Ok(len_usize) = usize::try_from(req.allocation_size) {
                        // SAFETY: `vk_memory` is `HOST_VISIBLE` and `req.allocation_size > 0`.
                        unsafe {
                            if let Ok(ptr) = self.device.map_memory(
                                vk_memory,
                                0,
                                req.allocation_size,
                                vk::MemoryMapFlags::empty(),
                            ) {
                                core::ptr::write_bytes(ptr.cast::<u8>(), 0, len_usize);
                                if !self.host_visible_cached_is_coherent {
                                    let range = vk::MappedMemoryRange::default()
                                        .memory(vk_memory)
                                        .offset(0)
                                        .size(vk::WHOLE_SIZE);
                                    let _ = self.device.flush_mapped_memory_ranges(&[range]);
                                }
                                self.device.unmap_memory(vk_memory);
                            }
                        }
                    }
                }
                let backing = MemoryBacking::HostAllocated {
                    vk_memory,
                    size: req.allocation_size,
                    is_device_local,
                    is_host_visible: !is_device_local,
                };
                if let Err(e) = self.memories.insert(req.memory_handle, backing) {
                    // SAFETY: Clean up newly allocated memory on slab insertion failure.
                    unsafe {
                        self.device.free_memory(vk_memory, None);
                    }
                    if is_device_local {
                        self.vram_ledger
                            .release(&self.vm_id, req.allocation_size, status_block);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("memory handle insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                self.host_device_memory_count += 1;
                let mut out = self.ok_if_sync(wants_reply);
                out.async_event = pressure_evt;
                out
            }
            Err(e) => {
                if is_device_local {
                    self.vram_ledger
                        .release(&self.vm_id, req.allocation_size, status_block);
                }
                let _ = self.memories.insert_poisoned(req.memory_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::VramQuotaExceeded,
                        format!("vkAllocateMemory failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_ALLOCATE_MEMORY,
                        req.memory_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }

    fn handle_register_shm_memory(
        &mut self,
        req: RegisterShmMemoryReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let valid_bounds = self
            .coherent_shm
            .as_ref()
            .and_then(|c| c.get_slab(req.super_slab_id))
            .is_some_and(|slab| {
                req.size > 0
                    && req
                        .slab_offset
                        .checked_add(req.size)
                        .is_some_and(|end| end <= slab.size)
            });

        if !valid_bounds {
            let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
            let _ = self.memories.insert_poisoned(req.memory_handle, err);
            if wants_reply {
                return DispatchOutcome::err_reply(
                    err,
                    HeliosErrorCode::InvalidArenaRef,
                    "invalid COHERENT_SHM slab bounds",
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_REGISTER_SHM_MEMORY,
                    req.memory_handle,
                    err,
                    status_block,
                )),
            };
        }

        let backing = MemoryBacking::CoherentShm {
            super_slab_id: req.super_slab_id,
            slab_offset: req.slab_offset,
            size: req.size,
        };
        if let Err(e) = self.memories.insert(req.memory_handle, backing) {
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("SHM memory handle rejected: {e:?}"),
                );
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_free_memory(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if let Ok(Some(backing)) = self.memories.remove(handle) {
            match backing {
                MemoryBacking::HostAllocated {
                    vk_memory,
                    size,
                    is_device_local,
                    ..
                } => {
                    // SAFETY: `vk_memory` belongs to `self.device`.
                    unsafe {
                        self.device.free_memory(vk_memory, None);
                    }
                    self.host_device_memory_count = self.host_device_memory_count.saturating_sub(1);
                    if is_device_local {
                        self.vram_ledger.release(&self.vm_id, size, status_block);
                    }
                }
                MemoryBacking::CoherentShm { .. } => {
                    // Pre-imported super-slab stays pinned until Stage 19 teardown;
                    // removing the handle is O(1) with 0 Vulkan calls!
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_write_memory_range(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        data: &[u8],
        wants_reply: bool,
    ) -> DispatchOutcome {
        let Ok(backing) = self.memories.get(handle) else {
            return self.ok_if_sync(wants_reply);
        };
        if let MemoryBacking::HostAllocated {
            vk_memory,
            size,
            is_host_visible: true,
            ..
        } = *backing
        {
            if offset
                .checked_add(data.len() as u64)
                .is_some_and(|end| end <= size)
                && !data.is_empty()
            {
                let (map_off, map_len, rel_off, flush_sz) = if self.host_visible_cached_is_coherent
                {
                    (offset, data.len() as u64, 0usize, 0u64)
                } else {
                    let atom = self.non_coherent_atom_size.max(1);
                    let aligned_start = (offset / atom) * atom;
                    let end = offset + data.len() as u64;
                    let aligned_end = end.div_ceil(atom).saturating_mul(atom);
                    let clamped_end = aligned_end.min(size);
                    let fsz = if clamped_end >= size {
                        vk::WHOLE_SIZE
                    } else {
                        clamped_end - aligned_start
                    };
                    (
                        aligned_start,
                        clamped_end - aligned_start,
                        (offset - aligned_start) as usize,
                        fsz,
                    )
                };
                // SAFETY: `vk_memory` is `HOST_VISIBLE` and `[map_off..map_off+map_len]` is in bounds.
                unsafe {
                    if let Ok(ptr) = self.device.map_memory(
                        vk_memory,
                        map_off,
                        map_len,
                        vk::MemoryMapFlags::empty(),
                    ) {
                        core::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            ptr.cast::<u8>().add(rel_off),
                            data.len(),
                        );
                        if !self.host_visible_cached_is_coherent {
                            let range = vk::MappedMemoryRange::default()
                                .memory(vk_memory)
                                .offset(map_off)
                                .size(flush_sz);
                            let _ = self.device.flush_mapped_memory_ranges(&[range]);
                        }
                        self.device.unmap_memory(vk_memory);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_read_memory_range(&mut self, req: ReadMemoryRangeReq) -> DispatchOutcome {
        let Ok(backing) = self.memories.get(req.memory_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                format!("unknown memory handle 0x{:x}", req.memory_handle.raw()),
            );
        };
        let MemoryBacking::HostAllocated {
            vk_memory,
            size,
            is_host_visible: true,
            ..
        } = *backing
        else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "memory handle is not fallback host-visible",
            );
        };
        let Some(end) = req.offset.checked_add(req.size) else {
            return self.malformed(true);
        };
        if end > size || req.size > 15 * 1024 * 1024 {
            return self.malformed(true);
        }
        let mut data = vec![0u8; req.size as usize];
        if !data.is_empty() {
            let (map_off, map_len, rel_off, inv_sz) = if self.host_visible_cached_is_coherent {
                (req.offset, req.size, 0usize, 0u64)
            } else {
                let atom = self.non_coherent_atom_size.max(1);
                let aligned_start = (req.offset / atom) * atom;
                let aligned_end = end.div_ceil(atom).saturating_mul(atom);
                let clamped_end = aligned_end.min(size);
                let isz = if clamped_end >= size {
                    vk::WHOLE_SIZE
                } else {
                    clamped_end - aligned_start
                };
                (
                    aligned_start,
                    clamped_end - aligned_start,
                    (req.offset - aligned_start) as usize,
                    isz,
                )
            };
            // SAFETY: `[map_off..map_off+map_len]` is verified in bounds of `vk_memory`.
            unsafe {
                match self.device.map_memory(
                    vk_memory,
                    map_off,
                    map_len,
                    vk::MemoryMapFlags::empty(),
                ) {
                    Ok(ptr) => {
                        if !self.host_visible_cached_is_coherent {
                            let range = vk::MappedMemoryRange::default()
                                .memory(vk_memory)
                                .offset(map_off)
                                .size(inv_sz);
                            let _ = self.device.invalidate_mapped_memory_ranges(&[range]);
                        }
                        core::ptr::copy_nonoverlapping(
                            ptr.cast::<u8>().add(rel_off),
                            data.as_mut_ptr(),
                            data.len(),
                        );
                        self.device.unmap_memory(vk_memory);
                    }
                    Err(e) => {
                        return DispatchOutcome::err_reply(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("vkMapMemory failed: {e:?}"),
                        );
                    }
                }
            }
        }
        let mut w = BinWriter::new();
        let resp = ReadMemoryRangeResp {
            vk_result: 0,
            data,
        };
        let _ = resp.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    /// Sanitizes guest `sharing_mode` + `queue_family_indices`: only uses `SHARING_MODE_CONCURRENT`
    /// when at least 2 distinct valid host queue family indices are provided; otherwise forces
    /// `SHARING_MODE_EXCLUSIVE` (`VUID-VkBufferCreateInfo-sharingMode-00914`,
    /// `VUID-VkImageCreateInfo-sharingMode-00942`).
    fn sanitize_sharing_mode(
        &self,
        sharing_mode: u32,
        raw_qfis: &[u32],
    ) -> (vk::SharingMode, Vec<u32>) {
        if sharing_mode == vk::SharingMode::CONCURRENT.as_raw() as u32 {
            let mut unique: Vec<u32> = Vec::with_capacity(raw_qfis.len().min(16));
            for &q in raw_qfis {
                if self
                    .caps
                    .queue_families
                    .get(q as usize)
                    .is_some_and(|qf| qf.queue_count > 0)
                    && !unique.contains(&q)
                {
                    unique.push(q);
                }
            }
            if unique.len() >= 2 {
                return (vk::SharingMode::CONCURRENT, unique);
            }
        }
        (vk::SharingMode::EXCLUSIVE, Vec::new())
    }

    fn handle_create_buffer(
        &mut self,
        req: CreateBufferReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Lazy VkBuffer materialization at BindBufferMemory2 (Spec 03 §2.1.3).
        // Mask out `VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT` since `VK_EXT_conditional_rendering`
        // is not enabled on the host device (prevents `VUID-VkBufferCreateInfo-None-09499`).
        let sanitized_usage = req.usage & !vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT.as_raw();
        let entry = BufferEntry {
            flags: req.flags,
            size: req.size,
            usage: sanitized_usage,
            sharing_mode: req.sharing_mode,
            queue_family_indices: req.queue_family_indices,
            vk_buffer: None,
            bound_to_shm: false,
        };
        if let Err(e) = self.buffers.insert(req.buffer_handle, entry) {
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateBuffer slab insert failed: {e:?}"),
                );
            }
            return DispatchOutcome {
                reply: None,
                async_event: Some(self.record_async_poison(
                    seq_id,
                    queue_id,
                    op::OP_VK_CREATE_BUFFER,
                    req.buffer_handle,
                    e.vk_result(),
                    status_block,
                )),
            };
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_destroy_buffer(&mut self, handle: HeliosHandle, wants_reply: bool) -> DispatchOutcome {
        if let Ok(Some(b)) = self.buffers.remove(handle) {
            if let Some(vk_buf) = b.vk_buffer {
                // SAFETY: `vk_buf` belongs to `self.device`.
                unsafe {
                    self.device.destroy_buffer(vk_buf, None);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn map_host_mem_type_bits_to_guest(&self, host_bits: u32, allow_shm: bool) -> u32 {
        map_host_bits_to_guest_bits(
            host_bits,
            self.host_device_local_mem_type,
            self.host_visible_cached_mem_type,
            self.coherent_shm.as_ref().map(|c| c.host_memory_type_index),
            self.coherent_shm.as_ref().is_some_and(|c| c.is_host_cached),
            allow_shm && self.coherent_shm.is_some(),
        )
    }

    fn handle_get_buffer_mem_reqs(&mut self, handle: HeliosHandle) -> DispatchOutcome {
        let Ok(entry) = self.buffers.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown buffer handle",
            );
        };
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(entry.sharing_mode, &entry.queue_family_indices);
        let mut bci = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::from_raw(entry.flags))
            .size(entry.size.max(1))
            .usage(vk::BufferUsageFlags::from_raw(entry.usage))
            .sharing_mode(sharing_mode);
        if sharing_mode == vk::SharingMode::CONCURRENT {
            bci = bci.queue_family_indices(&qfis);
        }
        let mr = if self.supports_1_3 {
            let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `info` borrows valid stack `BufferCreateInfo` and Vulkan 1.3 is active.
            unsafe {
                self.device
                    .get_device_buffer_memory_requirements(&info, &mut reqs2);
            }
            reqs2.memory_requirements
        } else {
            // SAFETY: Temporary buffer creation & destruction fallback on Vulkan < 1.3.
            match unsafe { self.device.create_buffer(&bci, None) } {
                Ok(tmp) => {
                    let reqs = unsafe { self.device.get_buffer_memory_requirements(tmp) };
                    unsafe {
                        self.device.destroy_buffer(tmp, None);
                    }
                    reqs
                }
                Err(e) => {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("GetBufferMemoryRequirements fallback failed: {e:?}"),
                    );
                }
            }
        };
        let is_bda =
            (entry.usage & vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw()) != 0;
        let allow_shm =
            !is_bda || self.coherent_shm.as_ref().is_some_and(|c| c.bda_compatible);
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, allow_shm);
        let mut w = BinWriter::new();
        MemoryRequirementsResp {
            vk_result: 0,
            size: mr.size,
            alignment: mr.alignment,
            memory_type_bits: mem_bits,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_bind_buffer_memory2(
        &mut self,
        req: BindMemoryBatchReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            // H7: Reject double-bind and validate checked offsets against backing allocation bounds!
            let buf_size = match self.buffers.get(bind.resource_handle) {
                Ok(b) => {
                    if b.vk_buffer.is_some() {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "buffer is already bound to memory",
                            status_block,
                        );
                    }
                    b.size
                }
                Err(_) => continue,
            };

            let mem_info = match self.memories.get(bind.memory_handle) {
                Ok(MemoryBacking::HostAllocated {
                    vk_memory, size, ..
                }) => {
                    let in_bounds = bind
                        .memory_offset
                        .checked_add(buf_size)
                        .is_some_and(|end| end <= *size);
                    if !in_bounds {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidArenaRef,
                            "BindBufferMemory offset + size exceeds allocation bounds",
                            status_block,
                        );
                    }
                    (*vk_memory, bind.memory_offset, false)
                }
                Ok(MemoryBacking::CoherentShm {
                    super_slab_id,
                    slab_offset,
                    size,
                }) => {
                    let Some(slab) = self
                        .coherent_shm
                        .as_ref()
                        .and_then(|c| c.get_slab(*super_slab_id))
                    else {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        continue;
                    };
                    let real_offset = slab_offset.checked_add(bind.memory_offset);
                    let in_alloc = bind
                        .memory_offset
                        .checked_add(buf_size)
                        .is_some_and(|end| end <= *size);
                    let in_slab = real_offset
                        .and_then(|ro| ro.checked_add(buf_size))
                        .is_some_and(|end| end <= slab.size);
                    let Some(ro) = real_offset.filter(|_| in_alloc && in_slab) else {
                        let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                        let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            err,
                            HeliosErrorCode::InvalidArenaRef,
                            "BindBufferMemory COHERENT_SHM offset + size out of bounds",
                            status_block,
                        );
                    };
                    (slab.vk_memory, ro, true)
                }
                Err(SlabError::Poisoned(err)) => {
                    let _ = self.buffers.insert_poisoned(bind.resource_handle, err);
                    continue;
                }
                Err(e) => {
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("BindBufferMemory unknown memory: {e:?}"),
                        );
                    }
                    continue;
                }
            };

            let (vk_mem, real_offset, is_shm) = mem_info;
            let (buf_flags, buf_size_eff, buf_usage, sharing_mode, qfis) =
                match self.buffers.get(bind.resource_handle) {
                    Ok(b) => {
                        let (sm, qfis) =
                            self.sanitize_sharing_mode(b.sharing_mode, &b.queue_family_indices);
                        (b.flags, b.size.max(1), b.usage, sm, qfis)
                    }
                    Err(_) => continue,
                };

            // Materialize host VkBuffer WITH VkExternalMemoryBufferCreateInfo iff bound to COHERENT_SHM!
            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut bci = vk::BufferCreateInfo::default()
                .flags(vk::BufferCreateFlags::from_raw(buf_flags))
                .size(buf_size_eff)
                .usage(vk::BufferUsageFlags::from_raw(buf_usage))
                .sharing_mode(sharing_mode);
            if sharing_mode == vk::SharingMode::CONCURRENT {
                bci = bci.queue_family_indices(&qfis);
            }
            if is_shm {
                bci = bci.push_next(&mut ext_buf_ci);
            }

            // SAFETY: `bci` (and optional `ext_buf_ci`/`qfis`) live on the stack for `create_buffer`.
            let vk_buf = match unsafe { self.device.create_buffer(&bci, None) } {
                Ok(b) => b,
                Err(e) => {
                    let _ = self.buffers.insert_poisoned(bind.resource_handle, e.as_raw());
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("lazy vkCreateBuffer failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: Some(self.record_async_poison(
                            seq_id,
                            queue_id,
                            op::OP_VK_BIND_BUFFER_MEMORY2,
                            bind.resource_handle,
                            e.as_raw(),
                            status_block,
                        )),
                    };
                }
            };

            // SAFETY: `vk_buf` and `vk_mem` belong to `self.device`, and external handle types match.
            if let Err(e) = unsafe { self.device.bind_buffer_memory(vk_buf, vk_mem, real_offset) } {
                // SAFETY: Destroy un-bound buffer on error.
                unsafe {
                    self.device.destroy_buffer(vk_buf, None);
                }
                let _ = self.buffers.insert_poisoned(bind.resource_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkBindBufferMemory failed: {e:?}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_BUFFER_MEMORY2,
                        bind.resource_handle,
                        e.as_raw(),
                        status_block,
                    )),
                };
            }

            if let Ok(buf_entry) = self.buffers.get_mut(bind.resource_handle) {
                buf_entry.vk_buffer = Some(vk_buf);
                buf_entry.bound_to_shm = is_shm;
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_get_buffer_device_address(&self, handle: HeliosHandle) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let Some(vk_buf) = self.buffers.get(handle).ok().and_then(|b| b.vk_buffer) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "buffer not bound or unknown",
            );
        };
        let info = vk::BufferDeviceAddressInfo::default().buffer(vk_buf);
        // SAFETY: `vk_buf` is bound and BDA was enabled on `self.device`.
        let addr = unsafe { self.device.get_buffer_device_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_get_buffer_opaque_capture_address(&self, handle: HeliosHandle) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let Some(vk_buf) = self.buffers.get(handle).ok().and_then(|b| b.vk_buffer) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "buffer not bound or unknown",
            );
        };
        let info = vk::BufferDeviceAddressInfo::default().buffer(vk_buf);
        // SAFETY: `vk_buf` is bound and BDA was enabled on `self.device`.
        let addr = unsafe { self.device.get_buffer_opaque_capture_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_get_device_memory_opaque_capture_address(
        &self,
        handle: HeliosHandle,
    ) -> DispatchOutcome {
        if !self.bda_active {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "BDA disabled by sandbox policy",
            );
        }
        let vk_mem = match self.memories.get(handle) {
            Ok(MemoryBacking::HostAllocated { vk_memory, .. }) => *vk_memory,
            Ok(MemoryBacking::CoherentShm { super_slab_id, .. }) => {
                match self
                    .coherent_shm
                    .as_ref()
                    .and_then(|c| c.get_slab(*super_slab_id))
                {
                    Some(slab) => slab.vk_memory,
                    None => {
                        return DispatchOutcome::err_reply(
                            vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                            HeliosErrorCode::InvalidHandle,
                            "unknown SHM slab for opaque capture address",
                        );
                    }
                }
            }
            Err(_) => {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown device memory handle",
                );
            }
        };
        let info = vk::DeviceMemoryOpaqueCaptureAddressInfo::default().memory(vk_mem);
        // SAFETY: `vk_mem` belongs to `self.device` and BDA is active.
        let addr = unsafe { self.device.get_device_memory_opaque_capture_address(&info) };
        let mut w = BinWriter::new();
        GetBufferDeviceAddressResp {
            vk_result: 0,
            device_address: addr,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_get_device_image_mem_reqs(&self, req: CreateImageReq) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.sharing_mode, &req.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci =
            vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.flags))
            .image_type(vk::ImageType::from_raw(req.image_type))
            .format(vk::Format::from_raw(req.format))
            .extent(vk::Extent3D {
                width: req.width.max(1),
                height: req.height.max(1),
                depth: req.depth.max(1),
            })
            .mip_levels(req.mip_levels.max(1))
            .array_layers(req.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }
        let mr = if self.supports_1_3 {
            let info = vk::DeviceImageMemoryRequirements::default().create_info(&ici);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `info` borrows valid stack `ici` and Vulkan 1.3 is active.
            unsafe {
                self.device
                    .get_device_image_memory_requirements(&info, &mut reqs2);
            }
            reqs2.memory_requirements
        } else {
            // SAFETY: Temporary image fallback on Vulkan < 1.3.
            match unsafe { self.device.create_image(&ici, None) } {
                Ok(tmp) => {
                    let reqs = unsafe { self.device.get_image_memory_requirements(tmp) };
                    unsafe {
                        self.device.destroy_image(tmp, None);
                    }
                    reqs
                }
                Err(e) => {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("GetDeviceImageMemoryRequirements failed: {e:?}"),
                    );
                }
            }
        };
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, false);
        let mut w = BinWriter::new();
        MemoryRequirementsResp {
            vk_result: 0,
            size: mr.size,
            alignment: mr.alignment,
            memory_type_bits: mem_bits,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_get_device_image_subresource_layout(
        &self,
        req: GetDeviceImageSubresourceLayoutReq,
    ) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.image.sharing_mode, &req.image.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .image
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci =
            vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.image.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.image.flags))
            .image_type(vk::ImageType::from_raw(req.image.image_type))
            .format(vk::Format::from_raw(req.image.format))
            .extent(vk::Extent3D {
                width: req.image.width.max(1),
                height: req.image.height.max(1),
                depth: req.image.depth.max(1),
            })
            .mip_levels(req.image.mip_levels.max(1))
            .array_layers(req.image.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.image.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.image.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.image.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.image.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.image.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }
        let subres = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::from_raw(req.aspect_mask),
            mip_level: req.mip_level,
            array_layer: req.array_layer,
        };
        // SAFETY: Create a temporary image, query exact driver subresource layout, destroy immediately.
        let layout = match unsafe { self.device.create_image(&ici, None) } {
            Ok(tmp) => {
                let l = unsafe { self.device.get_image_subresource_layout(tmp, subres) };
                unsafe {
                    self.device.destroy_image(tmp, None);
                }
                l
            }
            Err(e) => {
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("GetDeviceImageSubresourceLayout failed: {e:?}"),
                );
            }
        };
        let mut w = BinWriter::new();
        ImageSubresourceLayoutResp {
            vk_result: 0,
            offset: layout.offset,
            size: layout.size,
            row_pitch: layout.row_pitch,
            array_pitch: layout.array_pitch,
            depth_pitch: layout.depth_pitch,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_create_image(
        &mut self,
        req: CreateImageReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (sharing_mode, qfis) =
            self.sanitize_sharing_mode(req.sharing_mode, &req.queue_family_indices);
        let view_formats: Vec<vk::Format> = req
            .view_formats
            .iter()
            .map(|&f| vk::Format::from_raw(f))
            .collect();
        let mut fmt_list_ci =
            vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage_ci = vk::ImageStencilUsageCreateInfo::default()
            .stencil_usage(vk::ImageUsageFlags::from_raw(req.stencil_usage));
        let mut ici = vk::ImageCreateInfo::default()
            .flags(vk::ImageCreateFlags::from_raw(req.flags))
            .image_type(vk::ImageType::from_raw(req.image_type))
            .format(vk::Format::from_raw(req.format))
            .extent(vk::Extent3D {
                width: req.width.max(1),
                height: req.height.max(1),
                depth: req.depth.max(1),
            })
            .mip_levels(req.mip_levels.max(1))
            .array_layers(req.array_layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(req.samples.max(1)))
            .tiling(vk::ImageTiling::from_raw(req.tiling))
            .usage(vk::ImageUsageFlags::from_raw(req.usage))
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::from_raw(req.initial_layout));
        if sharing_mode == vk::SharingMode::CONCURRENT {
            ici = ici.queue_family_indices(&qfis);
        }
        if !view_formats.is_empty() {
            ici = ici.push_next(&mut fmt_list_ci);
        }
        if req.stencil_usage != 0 {
            ici = ici.push_next(&mut stencil_usage_ci);
        }
        // SAFETY: `ici` is valid.
        match unsafe { self.device.create_image(&ici, None) } {
            Ok(vk_image) => {
                if let Err(e) = self.images.insert(
                    req.image_handle,
                    ImageEntry {
                        vk_image,
                        owned_by_swapchain: false,
                        bound: false,
                    },
                ) {
                    // SAFETY: Free unused image on slab insert error.
                    unsafe {
                        self.device.destroy_image(vk_image, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateImage slab insert failed: {e:?}"),
                        );
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.images.insert_poisoned(req.image_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateImage failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_IMAGE,
                        req.image_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }

    fn handle_destroy_image(&mut self, handle: HeliosHandle, wants_reply: bool) -> DispatchOutcome {
        if let Ok(Some(img)) = self.images.remove(handle) {
            if !img.owned_by_swapchain {
                // SAFETY: `img.vk_image` belongs to `self.device` and is not swapchain-owned.
                unsafe {
                    self.device.destroy_image(img.vk_image, None);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_get_image_mem_reqs(&self, handle: HeliosHandle) -> DispatchOutcome {
        let Ok(img) = self.images.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown image handle",
            );
        };
        // SAFETY: `img.vk_image` belongs to `self.device`.
        let mr = unsafe { self.device.get_image_memory_requirements(img.vk_image) };
        let mem_bits = self.map_host_mem_type_bits_to_guest(mr.memory_type_bits, false);
        let mut w = BinWriter::new();
        MemoryRequirementsResp {
            vk_result: 0,
            size: mr.size,
            alignment: mr.alignment,
            memory_type_bits: mem_bits,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_bind_image_memory2(
        &mut self,
        req: BindMemoryBatchReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            let (vk_mem, mem_size) = match self.memories.get(bind.memory_handle) {
                Ok(MemoryBacking::HostAllocated {
                    vk_memory, size, ..
                }) => (*vk_memory, *size),
                Ok(MemoryBacking::CoherentShm { .. }) => {
                    log::warn!(
                        "helios-host BindImageMemory2 rejected COHERENT_SHM memory handle=0x{:x} for image=0x{:x} (images cannot bind to external host-pointer SHM slabs)",
                        bind.memory_handle.raw(),
                        bind.resource_handle.raw()
                    );
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    if let Ok(Some(img)) = self.images.remove(bind.resource_handle) {
                        if !img.owned_by_swapchain {
                            // SAFETY: Destroy unbound non-swapchain image before poisoning slot.
                            unsafe {
                                self.device.destroy_image(img.vk_image, None);
                            }
                        }
                    }
                    let _ = self.images.insert_poisoned(bind.resource_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "VkImage cannot be bound to COHERENT_SHM memory",
                        status_block,
                    );
                }
                Err(SlabError::Poisoned(err)) => {
                    if let Ok(Some(img)) = self.images.remove(bind.resource_handle) {
                        if !img.owned_by_swapchain {
                            // SAFETY: Destroy unbound non-swapchain image before propagating poison.
                            unsafe {
                                self.device.destroy_image(img.vk_image, None);
                            }
                        }
                    }
                    let _ = self.images.insert_poisoned(bind.resource_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "BindImageMemory2 referenced poisoned memory handle",
                        status_block,
                    );
                }
                Err(e) => {
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("BindImageMemory2 unknown memory handle: {e:?}"),
                        status_block,
                    );
                }
            };
            if bind.memory_offset >= mem_size {
                let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_BIND_IMAGE_MEMORY2,
                    bind.resource_handle,
                    err,
                    HeliosErrorCode::InvalidArenaRef,
                    "BindImageMemory offset exceeds allocation size",
                    status_block,
                );
            }
            let Ok(img) = self.images.get_mut(bind.resource_handle) else {
                continue;
            };
            if img.bound {
                let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    op::OP_VK_BIND_IMAGE_MEMORY2,
                    bind.resource_handle,
                    err,
                    HeliosErrorCode::InvalidHandle,
                    "image is already bound to memory",
                    status_block,
                );
            }
            let vk_image = img.vk_image;
            // SAFETY: `vk_image` and `vk_mem` belong to `self.device`.
            if let Err(e) = unsafe {
                self.device
                    .bind_image_memory(vk_image, vk_mem, bind.memory_offset)
            } {
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkBindImageMemory failed: {e:?}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_BIND_IMAGE_MEMORY2,
                        bind.resource_handle,
                        e.as_raw(),
                        status_block,
                    )),
                };
            }
            if let Ok(img) = self.images.get_mut(bind.resource_handle) {
                img.bound = true;
            }
        }
        self.ok_if_sync(wants_reply)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_create_shader_module(
        &mut self,
        req: CreateShaderModuleReq,
        bulk_data: Option<&[u8]>,
        by_hash: bool,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let validated = if by_hash {
            self.spirv_cas
                .get(&req.blake3_hash)
                .ok_or(crate::cache::SpirvValidationError::NotCached)
        } else {
            let bytes = bulk_data.unwrap_or(&req.spirv_bytes);
            self.spirv_cas.insert_and_validate(req.blake3_hash, bytes)
        };

        let validated = match validated {
            Ok(v) => v,
            Err(e) => {
                let err = vk::Result::ERROR_INVALID_SHADER_NV.as_raw();
                let _ = self.shader_modules.insert_poisoned(req.shader_handle, err);
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        err,
                        HeliosErrorCode::SpirvValidationFailed,
                        format!("SPIR-V validation failed: {e}"),
                    );
                }
                return DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SHADER_MODULE,
                        req.shader_handle,
                        err,
                        status_block,
                    )),
                };
            }
        };

        let sm_ci = vk::ShaderModuleCreateInfo::default().code(&validated.words);
        // SAFETY: `validated.words` is a validated non-empty SPIR-V word slice.
        match unsafe { self.device.create_shader_module(&sm_ci, None) } {
            Ok(vk_module) => {
                if let Err(e) = self.shader_modules.insert(
                    req.shader_handle,
                    ShaderEntry {
                        vk_module,
                        blake3_hash: validated.blake3_hash,
                    },
                ) {
                    // SAFETY: Clean up shader module on handle table rejection.
                    unsafe {
                        self.device.destroy_shader_module(vk_module, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateShaderModule slab insert failed: {e:?}"),
                        );
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .shader_modules
                    .insert_poisoned(req.shader_handle, e.as_raw());
                if wants_reply {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateShaderModule failed: {e:?}"),
                    );
                }
                DispatchOutcome {
                    reply: None,
                    async_event: Some(self.record_async_poison(
                        seq_id,
                        queue_id,
                        op::OP_VK_CREATE_SHADER_MODULE,
                        req.shader_handle,
                        e.as_raw(),
                        status_block,
                    )),
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Sync Objects (Monotonic `fence_epoch: u64` + Timeline Semaphores)
    // -----------------------------------------------------------------------

    fn handle_create_fence(
        &mut self,
        req: CreateFenceReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut fci = vk::FenceCreateInfo::default();
        if req.signaled {
            fci = fci.flags(vk::FenceCreateFlags::SIGNALED);
        }
        // SAFETY: `fci` is valid.
        match unsafe { self.device.create_fence(&fci, None) } {
            Ok(vk_fence) => {
                let sync_slot_idx =
                    ((req.sync_slot_idx as usize) < SYNC_SLOT_COUNT).then_some(req.sync_slot_idx);
                if let Err(e) = self.fences.insert(
                    req.fence_handle,
                    FenceEntry {
                        vk_fence,
                        sync_slot_idx,
                        pending_epoch: u64::from(req.signaled),
                    },
                ) {
                    // SAFETY: Clean up fence on slab insert failure (M2).
                    unsafe {
                        self.device.destroy_fence(vk_fence, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateFence slab insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                    sb.reset_sync_slot(slot, u64::from(req.signaled));
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self.fences.insert_poisoned(req.fence_handle, e.as_raw());
                if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateFence failed: {e:?}"),
                    )
                } else {
                    DispatchOutcome::none()
                }
            }
        }
    }

    fn handle_reset_fences(
        &mut self,
        req: ResetFencesReq,
        wants_reply: bool,
    ) -> DispatchOutcome {
        let mut vk_fences = Vec::with_capacity(req.fences.len());
        for h in req.fences {
            if let Ok(f) = self.fences.get(h) {
                vk_fences.push(f.vk_fence);
            }
        }
        if !vk_fences.is_empty() {
            // SAFETY: All fences belong to `self.device`.
            let _ = unsafe { self.device.reset_fences(&vk_fences) };
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_wait_for_fences(
        &mut self,
        req: WaitForFencesReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut vk_fences = Vec::with_capacity(req.fences.len());
        let mut handles_used = Vec::with_capacity(req.fences.len());
        for h in &req.fences {
            if let Ok(f) = self.fences.get(*h) {
                vk_fences.push(f.vk_fence);
                handles_used.push(*h);
            }
        }
        let res = if vk_fences.is_empty() {
            Ok(())
        } else {
            // SAFETY: All fences belong to `self.device`.
            unsafe {
                self.device
                    .wait_for_fences(&vk_fences, req.wait_all, req.timeout_ns)
            }
        };
        if res.is_ok() {
            // Mirror signaled monotonic fence_epoch into HostStatusBlock.sync_slots!
            if let Some(sb) = status_block {
                for h in handles_used {
                    if let Ok(f) = self.fences.get(h) {
                        if let Some(slot) = f.sync_slot_idx {
                            // SAFETY: `f.vk_fence` belongs to `self.device`.
                            if unsafe { self.device.get_fence_status(f.vk_fence) }.unwrap_or(false)
                            {
                                sb.write_sync_slot(slot, f.pending_epoch);
                            }
                        }
                    }
                }
            }
        }
        let vk_code = match res {
            Ok(()) => vk::Result::SUCCESS.as_raw(),
            Err(e) => e.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_code }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_get_fence_status(
        &self,
        handle: HeliosHandle,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Ok(f) = self.fences.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown fence handle",
            );
        };
        // SAFETY: `f.vk_fence` belongs to `self.device`.
        let signaled = unsafe { self.device.get_fence_status(f.vk_fence) };
        let vk_res = match signaled {
            Ok(true) => {
                if let (Some(slot), Some(sb)) = (f.sync_slot_idx, status_block) {
                    sb.write_sync_slot(slot, f.pending_epoch);
                }
                vk::Result::SUCCESS.as_raw()
            }
            Ok(false) => vk::Result::NOT_READY.as_raw(),
            Err(e) => e.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_create_semaphore(
        &mut self,
        req: CreateSemaphoreReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let mut type_ci = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(req.initial_value);
        let mut sci = vk::SemaphoreCreateInfo::default();
        if req.is_timeline && self.supports_timeline_sem {
            sci = sci.push_next(&mut type_ci);
        }
        // SAFETY: `sci` references valid stack data.
        match unsafe { self.device.create_semaphore(&sci, None) } {
            Ok(vk_semaphore) => {
                let sync_slot_idx =
                    ((req.sync_slot_idx as usize) < SYNC_SLOT_COUNT).then_some(req.sync_slot_idx);
                if let Err(e) = self.semaphores.insert(
                    req.semaphore_handle,
                    SemaphoreEntry {
                        vk_semaphore,
                        is_timeline: req.is_timeline,
                        sync_slot_idx,
                    },
                ) {
                    // SAFETY: Clean up semaphore on slab insert failure (M2).
                    unsafe {
                        self.device.destroy_semaphore(vk_semaphore, None);
                    }
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateSemaphore slab insert failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
                if req.is_timeline {
                    if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                        sb.reset_sync_slot(slot, req.initial_value);
                    }
                }
                self.ok_if_sync(wants_reply)
            }
            Err(e) => {
                let _ = self
                    .semaphores
                    .insert_poisoned(req.semaphore_handle, e.as_raw());
                if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateSemaphore failed: {e:?}"),
                    )
                } else {
                    DispatchOutcome::none()
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // QueueSubmit2 + Zero-Alloc HCMD Replay + DRR Timestamp Accounting
    // -----------------------------------------------------------------------

    fn resolve_queue_key(&self, qfi: u32, qi: u32) -> (u32, u32) {
        if self.queues.contains_key(&(qfi, qi)) {
            (qfi, qi)
        } else if self.queues.contains_key(&(qfi, 0)) {
            (qfi, 0)
        } else {
            (self.primary_queue_family, 0)
        }
    }

    fn resolve_queue_handle(&self, qfi: u32, qi: u32) -> vk::Queue {
        let key = self.resolve_queue_key(qfi, qi);
        self.queues[&key].queue
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_queue_submit2(
        &mut self,
        req: QueueSubmit2Req,
        bulk_data: Option<&[u8]>,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        // H5: If caller already performed lock-free DRR admission/sleep outside `VmSession` mutex,
        // reuse `pre_admitted_drr_ns`; otherwise run admission directly (single-device tests).
        let provisional_ns = match pre_admitted_drr_ns {
            Some(ns) => ns,
            None => {
                let (decision, prov) = self.scheduler.admit_submission(&self.vm_id);
                if let AdmitDecision::Throttle(delay) = decision {
                    std::thread::sleep(delay);
                }
                prov
            }
        };

        struct ReclaimedSlot {
            slot_idx: usize,
            cmd_buf: vk::CommandBuffer,
            retire_val: u64,
            queue_handle: vk::Queue,
            recycle_sem: vk::Semaphore,
            ts_pool: vk::QueryPool,
            ts_slot_busy: Arc<[AtomicBool; CMD_RING_SLOTS]>,
        }
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let reclaim_res: Result<ReclaimedSlot, vk::Result> = {
            let qs = self.queues.get_mut(&qkey).expect("primary queue exists");
            // Reclaim command buffer ring slot using internal timeline semaphore.
            let slot_idx = qs.next_slot % qs.cmd_ring.len();
            let (cb, prev_retire) = qs.cmd_ring[slot_idx];
            let mut wait_err: Option<vk::Result> = None;
            if prev_retire > 0 && self.supports_timeline_sem {
                // SAFETY: `qs.recycle_sem` belongs to `self.device`.
                match unsafe { self.device.get_semaphore_counter_value(qs.recycle_sem) } {
                    Ok(completed) if completed >= prev_retire => {}
                    Ok(_) => {
                        let wi = vk::SemaphoreWaitInfo::default()
                            .semaphores(std::slice::from_ref(&qs.recycle_sem))
                            .values(std::slice::from_ref(&prev_retire));
                        // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                        match unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) } {
                            Ok(()) => {}
                            Err(vk::Result::TIMEOUT) => {
                                // Retry once before aborting; NEVER reset an in-flight CB!
                                // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                                if let Err(e2) =
                                    unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) }
                                {
                                    wait_err = Some(e2);
                                }
                            }
                            Err(e) => {
                                wait_err = Some(e);
                            }
                        }
                    }
                    Err(e) => {
                        wait_err = Some(e);
                    }
                }
            }
            if let Some(e) = wait_err {
                Err(e)
            } else {
                // SAFETY: `cb` is retired and pool has `RESET_COMMAND_BUFFER`.
                if let Err(e) = unsafe {
                    self.device
                        .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                } {
                    Err(e)
                } else {
                    let rv = qs.next_retire_val;
                    qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                    qs.cmd_ring[slot_idx] = (cb, rv);
                    qs.next_slot = qs.next_slot.wrapping_add(1);
                    Ok(ReclaimedSlot {
                        slot_idx,
                        cmd_buf: cb,
                        retire_val: rv,
                        queue_handle: qs.queue,
                        recycle_sem: qs.recycle_sem,
                        ts_pool: qs.ts_query_pool,
                        ts_slot_busy: Arc::clone(&qs.ts_slot_busy),
                    })
                }
            }
        };

        let ReclaimedSlot {
            slot_idx,
            cmd_buf,
            retire_val,
            queue_handle,
            recycle_sem,
            ts_pool,
            ts_slot_busy,
        } = match reclaim_res {
                Ok(v) => v,
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    let evt = self.mark_device_lost(
                        seq_id,
                        queue_id,
                        op::OP_VK_QUEUE_SUBMIT2,
                        status_block,
                    );
                    let mut out = if wants_reply {
                        DispatchOutcome::err_reply(
                            vk::Result::ERROR_DEVICE_LOST.as_raw(),
                            HeliosErrorCode::DeviceLost,
                            "cmd_ring reclaim DEVICE_LOST",
                        )
                    } else {
                        DispatchOutcome::none()
                    };
                    out.async_event = Some(evt);
                    return out;
                }
                Err(e) => {
                    log::warn!(
                        "helios-host cmd_ring reclaim failed vm={} seq={}: {e:?}",
                        self.vm_id,
                        seq_id
                    );
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("cmd_ring reclaim failed: {e:?}"),
                        );
                    }
                    return DispatchOutcome::none();
                }
            };

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd_buf` was just reset.
        if let Err(e) = unsafe { self.device.begin_command_buffer(cmd_buf, &begin_info) } {
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            return self.sync_vk_result(
                Err(e),
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_SUBMIT2,
                status_block,
            );
        }

        // H2: Per-slot timestamp query pair `[ts_base, ts_base + 1]` guarded by `ts_slot_busy` so
        // `cmd_reset_query_pool` NEVER races with `RetirePoller` reading results for the same slot!
        let ts_base = (slot_idx as u32) * 2;
        let record_ts = ts_pool != vk::QueryPool::null()
            && self.supports_sync2
            && ts_slot_busy[slot_idx]
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok();
        if record_ts {
            // SAFETY: `ts_pool` has `2 * CMD_RING_SLOTS` timestamp queries and `ts_slot_busy[slot_idx]` is owned by us.
            unsafe {
                self.device
                    .cmd_reset_query_pool(cmd_buf, ts_pool, ts_base, 2);
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    ts_pool,
                    ts_base,
                );
            }
        }

        // Replay either bulk-arena HCMD stream or inline cmd_streams with zero per-command heap allocs,
        // propagating any malformed stream errors cleanly instead of silently submitting corrupted commands!
        let mut replay_err: Option<String> = None;
        if let Some(bulk_stream) = bulk_data {
            if let Err(e) = self.replay_hcmd_stream(cmd_buf, bulk_stream) {
                replay_err = Some(e);
            }
        }
        if replay_err.is_none() {
            for stream in &req.cmd_streams {
                if let Err(e) = self.replay_hcmd_stream(cmd_buf, stream) {
                    replay_err = Some(e);
                    break;
                }
            }
        }
        if let Some(msg) = replay_err {
            log::warn!("helios-host HCMD replay failed vm={} seq={}: {msg}", self.vm_id, seq_id);
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            // SAFETY: End/reset partially recorded command buffer before returning error.
            unsafe {
                let _ = self.device.end_command_buffer(cmd_buf);
            }
            if wants_reply {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    format!("HCMD replay failed: {msg}"),
                );
            }
            return DispatchOutcome::none();
        }

        if record_ts {
            // SAFETY: `ts_pool` has `2 * CMD_RING_SLOTS` timestamp queries.
            unsafe {
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    ts_pool,
                    ts_base + 1,
                );
            }
        }

        // SAFETY: `cmd_buf` is recording.
        if let Err(e) = unsafe { self.device.end_command_buffer(cmd_buf) } {
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            return self.sync_vk_result(
                Err(e),
                seq_id,
                queue_id,
                op::OP_VK_QUEUE_SUBMIT2,
                status_block,
            );
        }

        // Resolve optional fence + stamp monotonic fence_signal_epoch!
        let (vk_fence, fence_slot, fence_epoch) = if !req.fence_handle.is_null() {
            match self.fences.get_mut(req.fence_handle) {
                Ok(f) => {
                    f.pending_epoch = req.fence_signal_epoch;
                    (f.vk_fence, f.sync_slot_idx, req.fence_signal_epoch)
                }
                Err(_) => (vk::Fence::null(), None, 0),
            }
        } else {
            (vk::Fence::null(), None, 0)
        };

        // Resolve wait / signal semaphores into reusable ReplayScratch.
        self.scratch.wait_sem_infos.clear();
        for w in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(w.semaphore_handle) {
                self.scratch.wait_sem_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .value(w.value)
                        .stage_mask(vk::PipelineStageFlags2::from_raw(w.stage_mask)),
                );
            }
        }
        self.scratch.signal_sem_infos.clear();
        let mut timeline_updates: Vec<(u16, u64)> = Vec::new();
        for s_req in &req.signal_semaphores {
            if let Ok(s) = self.semaphores.get(s_req.semaphore_handle) {
                self.scratch.signal_sem_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .value(s_req.value)
                        .stage_mask(vk::PipelineStageFlags2::from_raw(s_req.stage_mask)),
                );
                if s.is_timeline {
                    if let Some(slot) = s.sync_slot_idx {
                        timeline_updates.push((slot, s_req.value));
                    }
                }
            }
        }
        if self.supports_timeline_sem {
            self.scratch.signal_sem_infos.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(recycle_sem)
                    .value(retire_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }

        let submit_res = if self.supports_sync2 {
            let cb_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd_buf);
            let submit_info = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&self.scratch.wait_sem_infos)
                .command_buffer_infos(std::slice::from_ref(&cb_info))
                .signal_semaphore_infos(&self.scratch.signal_sem_infos);
            // SAFETY: All handles belong to `self.device` and structs stay live for `queue_submit2`.
            unsafe {
                self.device
                    .queue_submit2(queue_handle, &[submit_info], vk_fence)
            }
        } else {
            // Legacy Vulkan 1.1/1.2 fallback: preserve wait/signal semaphores, wait stages,
            // and timeline semaphore values (including `recycle_sem`)!
            let wait_sems: Vec<vk::Semaphore> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| w.semaphore)
                .collect();
            let wait_stages: Vec<vk::PipelineStageFlags> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| {
                    let s1 = stage2_bits_to_stage1(w.stage_mask);
                    if s1.is_empty() {
                        vk::PipelineStageFlags::ALL_COMMANDS
                    } else {
                        s1
                    }
                })
                .collect();
            let wait_vals: Vec<u64> = self
                .scratch
                .wait_sem_infos
                .iter()
                .map(|w| w.value)
                .collect();
            let sig_sems: Vec<vk::Semaphore> = self
                .scratch
                .signal_sem_infos
                .iter()
                .map(|s| s.semaphore)
                .collect();
            let sig_vals: Vec<u64> = self
                .scratch
                .signal_sem_infos
                .iter()
                .map(|s| s.value)
                .collect();
            let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_vals)
                .signal_semaphore_values(&sig_vals);
            let mut submit_info = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&cmd_buf))
                .signal_semaphores(&sig_sems);
            if self.supports_timeline_sem {
                submit_info = submit_info.push_next(&mut tl_info);
            }
            // SAFETY: All handles and slices belong to `self.device` and live through `queue_submit`.
            unsafe {
                self.device
                    .queue_submit(queue_handle, &[submit_info], vk_fence)
            }
        };

        if let Err(e) = submit_res {
            log::warn!("helios-host queue_submit2 failed vm={} seq={}: {e:?}", self.vm_id, seq_id);
            if let Some(qs) = self.queues.get_mut(&qkey) {
                qs.cmd_ring[slot_idx].1 = 0;
            }
            if record_ts {
                ts_slot_busy[slot_idx].store(false, Ordering::Release);
            }
            if e == vk::Result::ERROR_DEVICE_LOST {
                let evt = self.mark_device_lost(
                    seq_id,
                    queue_id,
                    op::OP_VK_QUEUE_SUBMIT2,
                    status_block,
                );
                let mut out = if wants_reply {
                    DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::DeviceLost,
                        "vkQueueSubmit2 DEVICE_LOST",
                    )
                } else {
                    DispatchOutcome::none()
                };
                out.async_event = Some(evt);
                return out;
            }
            if wants_reply {
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkQueueSubmit2 failed: {e:?}"),
                );
            }
            return DispatchOutcome::none();
        }

        // H2: Fast 50 µs inline poll for sub-50µs jobs; hand off longer GPU jobs to async `RetirePoller`
        // so `HostStatusBlock::sync_slots` and `DrrScheduler` ALWAYS complete without blocking dispatch!
        let mut ts_handed_off = false;
        if (fence_slot.is_some() || !timeline_updates.is_empty() || record_ts)
            && self.supports_timeline_sem
        {
            let wi = vk::SemaphoreWaitInfo::default()
                .semaphores(std::slice::from_ref(&recycle_sem))
                .values(std::slice::from_ref(&retire_val));
            // SAFETY: `recycle_sem` is a valid timeline semaphore on `self.device`.
            if unsafe { self.device.wait_semaphores(&wi, 50_000) }.is_ok() {
                if let Some(sb) = status_block {
                    if let Some(slot) = fence_slot {
                        sb.write_sync_slot(slot, fence_epoch);
                    }
                    for &(slot, val) in &timeline_updates {
                        sb.write_sync_slot(slot, val);
                    }
                }
                if record_ts {
                    let mut ticks = [0u64; 2];
                    // SAFETY: `ts_pool` completed via `recycle_sem` and owns `[ts_base..ts_base+2]`.
                    if unsafe {
                        self.device.get_query_pool_results(
                            ts_pool,
                            ts_base,
                            &mut ticks,
                            vk::QueryResultFlags::TYPE_64,
                        )
                    }
                    .is_ok()
                    {
                        let delta = ticks[1].saturating_sub(ticks[0]);
                        let gpu_ns = (delta as f64 * self.caps.timestamp_period as f64) as u64;
                        self.scheduler
                            .record_gpu_time(&self.vm_id, provisional_ns, gpu_ns);
                    }
                    ts_slot_busy[slot_idx].store(false, Ordering::Release);
                }
            } else if let Some(ref poller) = self.retire_poller {
                ts_handed_off = record_ts;
                poller.enqueue(PendingRetire {
                    recycle_sem,
                    retire_val,
                    fence_slot: fence_slot.map(|s| (s, fence_epoch)),
                    timeline_updates,
                    ts_query: record_ts.then_some((
                        ts_pool,
                        ts_base,
                        Arc::clone(&ts_slot_busy),
                        slot_idx,
                    )),
                    provisional_ns,
                });
            }
        }
        if record_ts && !ts_handed_off && (!self.supports_timeline_sem || self.retire_poller.is_none()) {
            ts_slot_busy[slot_idx].store(false, Ordering::Release);
        }

        self.ok_if_sync(wants_reply)
    }

    /// Attaches the owning `VmSession`'s shared WSI sync-slot & surface-ID pool so concurrent
    /// guest processes never collide on `HostStatusBlock::sync_slots[384..480]`.
    pub fn set_wsi_pool(&mut self, pool: Arc<Mutex<WsiSyncSlotPool>>) {
        self.wsi_pool = pool;
    }

    // -----------------------------------------------------------------------
    // WSI & Zero-Copy Present (`0x0801..=0x0805`)
    // -----------------------------------------------------------------------

    fn alloc_wsi_sync_slot_pair(&mut self) -> Option<(u16, u16)> {
        self.wsi_pool.lock().alloc_pair()
    }

    fn alloc_surface_id(&mut self) -> u64 {
        self.wsi_pool.lock().alloc_surface_id()
    }

    fn free_wsi_sync_slot_pair(&mut self, pair: (u16, u16)) {
        self.wsi_pool.lock().free_pair(pair);
    }

    fn handle_wsi_create_swapchain(
        &mut self,
        req: WsiCreateSwapchainReq,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if req.width == 0
            || req.height == 0
            || req.width > MAX_SWAPCHAIN_DIM
            || req.height > MAX_SWAPCHAIN_DIM
            || req.image_handles.is_empty()
            || req.image_handles.len() > MAX_SWAPCHAIN_IMAGES
        {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::MalformedPayload,
                "invalid swapchain dimensions or image count",
            );
        }

        let surface_id = self.alloc_surface_id();
        let (timeline_sync_slot, present_id_sync_slot) = self
            .alloc_wsi_sync_slot_pair()
            .unwrap_or((u16::MAX, u16::MAX));
        let want_dma_buf = req.helios_present_mode == PresentMode::DirectZeroCopy
            && self.caps.vendor != crate::capabilities::GpuVendor::Nvidia
            && self.caps.supports_external_memory_dma_buf
            && self.caps.supports_external_memory_fd
            && self.present_ipc.is_connected();
        let export_mem = req.helios_present_mode == PresentMode::DirectZeroCopy
            && self.caps.supports_external_memory_fd
            && self.present_ipc.is_connected();
        let mut use_dma_buf = want_dma_buf;
        let mut export_handle_type = if use_dma_buf {
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
        } else {
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
        };

        // Create per-swapchain timeline semaphore (optionally exportable via OPAQUE_FD).
        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let mut ext_sem_ci = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let mut sem_ci = vk::SemaphoreCreateInfo::default();
        if self.supports_timeline_sem {
            sem_ci = sem_ci.push_next(&mut sem_type);
        }
        if export_mem && self.caps.supports_external_semaphore_fd {
            sem_ci = sem_ci.push_next(&mut ext_sem_ci);
        }
        // SAFETY: `sem_ci` references valid stack data.
        let timeline_sem = match unsafe { self.device.create_semaphore(&sem_ci, None) } {
            Ok(s) => s,
            Err(e) => {
                self.free_wsi_sync_slot_pair((timeline_sync_slot, present_id_sync_slot));
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain timeline semaphore failed: {e:?}"),
                );
            }
        };

        let exported_sem_fd = if export_mem && self.caps.supports_external_semaphore_fd {
            let ext_sem = ash::khr::external_semaphore_fd::Device::new(
                self.vk_instance.instance(),
                &self.device,
            );
            let info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(timeline_sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
            // SAFETY: `timeline_sem` was created with `OPAQUE_FD` export handle type.
            unsafe { ext_sem.get_semaphore_fd(&info) }.ok()
        } else {
            None
        };

        // M2: Rollback helper destroys any partially created images/memory/FDs/semaphore on error!
        let mut images: Vec<SwapchainImageEntry> = Vec::with_capacity(req.image_handles.len());
        let bpp = HostSwapchainEntry::bytes_per_pixel(req.vk_format);
        let tight_stride = req.width.saturating_mul(bpp);

        let mut fail_err: Option<(i32, HeliosErrorCode, String)> = None;
        for (slot_idx, &img_handle) in req.image_handles.iter().enumerate() {
            // For non-NVIDIA DMA-BUF export, use LINEAR tiling + queried subresource row_pitch so
            // cross-vendor compositors/encoders receive an exact stride + DRM_FORMAT_MOD_LINEAR (0)
            // instead of driver-private OPTIMAL tiling metadata. Fall back to OPAQUE_FD + OPTIMAL
            // if LINEAR image creation isn't supported for this format/usage.
            let mut img_tiling = if use_dma_buf {
                vk::ImageTiling::LINEAR
            } else {
                vk::ImageTiling::OPTIMAL
            };
            let mut ext_img_ci =
                vk::ExternalMemoryImageCreateInfo::default().handle_types(export_handle_type);
            let mut ici = vk::ImageCreateInfo::default()
                .flags(vk::ImageCreateFlags::MUTABLE_FORMAT)
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::from_raw(req.vk_format))
                .extent(vk::Extent3D {
                    width: req.width,
                    height: req.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(img_tiling)
                .usage(
                    vk::ImageUsageFlags::from_raw(req.image_usage)
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if export_mem {
                ici = ici.push_next(&mut ext_img_ci);
            }

            // SAFETY: `ici` is valid.
            let vk_image = match unsafe { self.device.create_image(&ici, None) } {
                Ok(img) => img,
                Err(e) if use_dma_buf && slot_idx == 0 => {
                    // Retry with OPTIMAL + OPAQUE_FD if LINEAR DMA-BUF is unsupported.
                    use_dma_buf = false;
                    export_handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
                    img_tiling = vk::ImageTiling::OPTIMAL;
                    let mut fallback_ext = vk::ExternalMemoryImageCreateInfo::default()
                        .handle_types(export_handle_type);
                    let mut fallback_ici = vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(vk::Format::from_raw(req.vk_format))
                        .extent(vk::Extent3D {
                            width: req.width,
                            height: req.height,
                            depth: 1,
                        })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(img_tiling)
                        .usage(
                            vk::ImageUsageFlags::from_raw(req.image_usage)
                                | vk::ImageUsageFlags::TRANSFER_SRC
                                | vk::ImageUsageFlags::TRANSFER_DST
                                | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                        )
                        .initial_layout(vk::ImageLayout::UNDEFINED);
                    if export_mem {
                        fallback_ici = fallback_ici.push_next(&mut fallback_ext);
                    }
                    // SAFETY: `fallback_ici` is valid.
                    match unsafe { self.device.create_image(&fallback_ici, None) } {
                        Ok(img) => img,
                        Err(e2) => {
                            fail_err = Some((
                                e2.as_raw(),
                                HeliosErrorCode::InternalError,
                                format!("swapchain image create failed (linear={e:?}, optimal={e2:?})"),
                            ));
                            break;
                        }
                    }
                }
                Err(e) => {
                    fail_err = Some((
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("swapchain image create failed: {e:?}"),
                    ));
                    break;
                }
            };
            // SAFETY: `vk_image` belongs to `self.device`.
            let mr = unsafe { self.device.get_image_memory_requirements(vk_image) };
            let export_stride = if img_tiling == vk::ImageTiling::LINEAR {
                let sub = vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    array_layer: 0,
                };
                // SAFETY: `vk_image` was created with `LINEAR` tiling.
                let layout = unsafe { self.device.get_image_subresource_layout(vk_image, sub) };
                (layout.row_pitch as u32).max(tight_stride)
            } else {
                tight_stride
            };
            if let Err(e) = self
                .vram_ledger
                .try_reserve(&self.vm_id, mr.size, status_block)
            {
                // SAFETY: Clean up image on VRAM quota rejection.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                }
                fail_err = Some((
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                    HeliosErrorCode::VramQuotaExceeded,
                    format!("swapchain VRAM quota exceeded: {e}"),
                ));
                break;
            }

            let mut export_alloc =
                vk::ExportMemoryAllocateInfo::default().handle_types(export_handle_type);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
            let mem_type = if (mr.memory_type_bits & (1u32 << self.host_device_local_mem_type)) != 0 {
                self.host_device_local_mem_type
            } else {
                mr.memory_type_bits.trailing_zeros().min(31)
            };
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(mr.size)
                .memory_type_index(mem_type);
            if export_mem {
                ai = ai.push_next(&mut export_alloc).push_next(&mut dedicated);
            }

            // SAFETY: `ai` references valid stack data.
            let vk_memory = match unsafe { self.device.allocate_memory(&ai, None) } {
                Ok(m) => m,
                Err(e) => {
                    self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                    // SAFETY: Clean up image on allocation error.
                    unsafe {
                        self.device.destroy_image(vk_image, None);
                    }
                    fail_err = Some((
                        e.as_raw(),
                        HeliosErrorCode::VramQuotaExceeded,
                        format!("swapchain memory alloc failed: {e:?}"),
                    ));
                    break;
                }
            };
            // SAFETY: `vk_image` and `vk_memory` belong to `self.device`.
            if let Err(e) = unsafe { self.device.bind_image_memory(vk_image, vk_memory, 0) } {
                self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                // SAFETY: Clean up on bind failure.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                    self.device.free_memory(vk_memory, None);
                }
                fail_err = Some((
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain bind failed: {e:?}"),
                ));
                break;
            }

            let exported_mem_fd = if export_mem {
                let ext_mem = ash::khr::external_memory_fd::Device::new(
                    self.vk_instance.instance(),
                    &self.device,
                );
                let info = vk::MemoryGetFdInfoKHR::default()
                    .memory(vk_memory)
                    .handle_type(export_handle_type);
                // SAFETY: `vk_memory` was created with matching `export_handle_type`.
                unsafe { ext_mem.get_memory_fd(&info) }.ok()
            } else {
                None
            };

            if let Some(mfd) = exported_mem_fd {
                let reg_msg = build_register_swapchain_msg(
                    &self.vm_id,
                    surface_id,
                    slot_idx as u32,
                    req.width,
                    req.height,
                    req.vk_format,
                    export_stride,
                    mr.size,
                    mem_type,
                    self.caps.gpu_index,
                    exported_sem_fd.is_some(),
                    0, // DRM_FORMAT_MOD_LINEAR when use_dma_buf is true
                    use_dma_buf,
                );
                let _ = self
                    .present_ipc
                    .register_swapchain_image(&reg_msg, mfd, exported_sem_fd);
            }

            if let Err(e) = self.images.insert(
                img_handle,
                ImageEntry {
                    vk_image,
                    owned_by_swapchain: true,
                    bound: true,
                },
            ) {
                #[cfg(unix)]
                if let Some(fd) = exported_mem_fd {
                    // SAFETY: `fd` was just exported and is not stored anywhere.
                    unsafe {
                        libc::close(fd);
                    }
                }
                self.vram_ledger.release(&self.vm_id, mr.size, status_block);
                // SAFETY: Clean up image and memory on slab insert failure.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                    self.device.free_memory(vk_memory, None);
                }
                fail_err = Some((
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("swapchain image handle rejected: {e:?}"),
                ));
                break;
            }
            images.push(SwapchainImageEntry {
                image_handle: img_handle,
                vk_image,
                vk_memory,
                memory_size: mr.size,
                exported_mem_fd,
                initialized: false,
            });
        }

        if let Some((vk_res, code, msg)) = fail_err {
            let partial = HostSwapchainEntry {
                surface_id,
                width: req.width,
                height: req.height,
                vk_format: req.vk_format,
                mode: req.helios_present_mode,
                timeline_sync_slot,
                present_id_sync_slot,
                timeline_sem,
                exported_sem_fd,
                timeline_counter: 0,
                last_completed_present_id: 0,
                images,
                stream_staging_buf: vk::Buffer::null(),
                stream_staging_mem: vk::DeviceMemory::null(),
                stream_staging_size: 0,
            };
            self.destroy_swapchain_entry(partial, status_block);
            return DispatchOutcome::err_reply(vk_res, code, msg);
        }

        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.reset_sync_slot(timeline_sync_slot, 0);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.reset_sync_slot(present_id_sync_slot, 0);
            }
        }

        let image_count = images.len() as u32;
        let sc = HostSwapchainEntry {
            surface_id,
            width: req.width,
            height: req.height,
            vk_format: req.vk_format,
            mode: req.helios_present_mode,
            timeline_sync_slot,
            present_id_sync_slot,
            timeline_sem,
            exported_sem_fd,
            timeline_counter: 0,
            last_completed_present_id: 0,
            images,
            stream_staging_buf: vk::Buffer::null(),
            stream_staging_mem: vk::DeviceMemory::null(),
            stream_staging_size: 0,
        };
        if let Err((e, sc)) = self.swapchains.try_insert(req.swapchain_handle, sc) {
            self.destroy_swapchain_entry(sc, status_block);
            return DispatchOutcome::err_reply(
                e.vk_result(),
                HeliosErrorCode::InvalidHandle,
                format!("swapchain handle rejected: {e:?}"),
            );
        }

        let mut w = BinWriter::new();
        WsiCreateSwapchainResp {
            vk_result: 0,
            timeline_sync_slot,
            present_id_sync_slot,
            image_count,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_wsi_destroy_swapchain(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        if let Ok(Some(sc)) = self.swapchains.remove(handle) {
            self.destroy_swapchain_entry(sc, status_block);
        }
        self.ok_if_sync(wants_reply)
    }

    fn destroy_swapchain_entry(
        &mut self,
        sc: HostSwapchainEntry,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        self.free_wsi_sync_slot_pair((sc.timeline_sync_slot, sc.present_id_sync_slot));
        self.present_ipc
            .unregister_surface(crate::present::hash_vm_id(&self.vm_id), sc.surface_id);
        if sc.stream_staging_buf != vk::Buffer::null() {
            // SAFETY: Staging buffer/memory belong to `self.device`.
            unsafe {
                self.device.destroy_buffer(sc.stream_staging_buf, None);
                self.device.free_memory(sc.stream_staging_mem, None);
            }
        }
        for img in sc.images {
            let _ = self.images.remove(img.image_handle);
            #[cfg(unix)]
            if let Some(fd) = img.exported_mem_fd {
                // SAFETY: `fd` was exported by `get_memory_fd` and owned by this entry.
                unsafe {
                    libc::close(fd);
                }
            }
            // SAFETY: Image and memory belong to `self.device`.
            unsafe {
                self.device.destroy_image(img.vk_image, None);
                self.device.free_memory(img.vk_memory, None);
            }
            self.vram_ledger
                .release(&self.vm_id, img.memory_size, status_block);
        }
        #[cfg(unix)]
        if let Some(fd) = sc.exported_sem_fd {
            // SAFETY: `fd` was exported by `get_semaphore_fd` and owned by this entry.
            unsafe {
                libc::close(fd);
            }
        }
        // SAFETY: `sc.timeline_sem` belongs to `self.device`.
        unsafe {
            self.device.destroy_semaphore(sc.timeline_sem, None);
        }
    }

    fn handle_wsi_acquire_sync(
        &mut self,
        req: WsiAcquireSyncReq,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        // Signal acquire binary semaphore & fence cleanly via an empty queue_submit on primary queue.
        let vk_sem = if !req.semaphore_handle.is_null() {
            self.semaphores
                .get(req.semaphore_handle)
                .ok()
                .map(|s| s.vk_semaphore)
        } else {
            None
        };
        let (vk_fence, fence_slot) = if !req.fence_handle.is_null() {
            match self.fences.get_mut(req.fence_handle) {
                Ok(f) => {
                    f.pending_epoch = req.fence_epoch;
                    (f.vk_fence, f.sync_slot_idx)
                }
                Err(_) => (vk::Fence::null(), None),
            }
        } else {
            (vk::Fence::null(), None)
        };

        let q = self.resolve_queue_handle(self.primary_queue_family, 0);
        if vk_sem.is_some() || vk_fence != vk::Fence::null() {
            let sems: Vec<vk::Semaphore> = vk_sem.into_iter().collect();
            let si = vk::SubmitInfo::default().signal_semaphores(&sems);
            // SAFETY: `q`, `sems`, and `vk_fence` belong to `self.device`.
            let _ = unsafe { self.device.queue_submit(q, &[si], vk_fence) };
            if vk_fence != vk::Fence::null() {
                // SAFETY: `vk_fence` belongs to `self.device`.
                if unsafe { self.device.wait_for_fences(&[vk_fence], true, 1_000_000_000) }.is_ok()
                {
                    if let (Some(slot), Some(sb)) = (fence_slot, status_block) {
                        sb.write_sync_slot(slot, req.fence_epoch);
                    }
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    fn handle_wsi_present(
        &mut self,
        req: WsiPresentReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (
            surface_id,
            width,
            height,
            vk_format,
            vk_image,
            timeline_sync_slot,
            present_id_sync_slot,
            render_done_val,
            encode_done_val,
            timeline_sem,
            active_mode,
        ) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown swapchain handle",
                );
            };
            let Some(img) = sc.images.get_mut(req.image_index as usize) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    "swapchain image index out of bounds",
                );
            };
            img.initialized = true;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            // Honor downgrade if host HPRS previously requested fallback staging (H1).
            let effective_mode = if sc.mode != PresentMode::DirectZeroCopy
                && req.mode == PresentMode::DirectZeroCopy
            {
                sc.mode
            } else {
                req.mode
            };
            (
                sc.surface_id,
                sc.width,
                sc.height,
                sc.vk_format,
                img.vk_image,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k - 1,
                2 * k,
                sc.timeline_sem,
                effective_mode,
            )
        };

        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(stride) = width.checked_mul(bpp) else {
            return self.malformed(true);
        };
        let Some(frame_bytes) = (stride as u64).checked_mul(height as u64) else {
            return self.malformed(true);
        };
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let q_handle = self.queues[&qkey].queue;

        // H1: Resolve all guest `wait_semaphores` before executing present or readback copy!
        let mut wait_sems: Vec<vk::Semaphore> = Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_stages: Vec<vk::PipelineStageFlags> =
            Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_sem_infos2: Vec<vk::SemaphoreSubmitInfo<'static>> =
            Vec::with_capacity(req.wait_semaphores.len());
        for &wh in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(wh) {
                wait_sems.push(s.vk_semaphore);
                wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
                wait_sem_infos2.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
        }

        let mut stream_pixels = Vec::new();
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);

        match active_mode {
            PresentMode::DirectZeroCopy => {
                // Signal render_done_val on swapchain timeline semaphore AFTER waiting on `wait_semaphores`!
                if self.supports_sync2 && self.supports_timeline_sem {
                    let sig = vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline_sem)
                        .value(render_done_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    let si = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait_sem_infos2)
                        .signal_semaphore_infos(std::slice::from_ref(&sig));
                    // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
                    let _ = unsafe { self.device.queue_submit2(q_handle, &[si], vk::Fence::null()) };
                } else if !wait_sems.is_empty() {
                    let si = vk::SubmitInfo::default()
                        .wait_semaphores(&wait_sems)
                        .wait_dst_stage_mask(&wait_stages);
                    // SAFETY: `q_handle` and `wait_sems` belong to `self.device`.
                    let _ = unsafe { self.device.queue_submit(q_handle, &[si], vk::Fence::null()) };
                }
                if self.present_ipc.is_connected() {
                    let msg = build_present_slot_msg(
                        crate::present::hash_vm_id(&self.vm_id),
                        surface_id,
                        req.present_id,
                        req.image_index,
                        req.flags,
                        render_done_val,
                        encode_done_val,
                        req.guest_submit_ns,
                    );
                    // H1: Inspect `PresentAck` for live pacing telemetry and staging fallback downgrade!
                    if let Ok(Some(ack)) = self.present_ipc.send_present_slot(&msg) {
                        let now_ns = monotonic_ns();
                        let complete_ns = if ack.encode_complete_ns != 0 {
                            ack.encode_complete_ns
                        } else {
                            now_ns
                        };
                        let encode_us = complete_ns
                            .saturating_sub(req.guest_submit_ns)
                            .min(100_000_000)
                            / 1000;
                        ack_pacing = (
                            complete_ns,
                            ack.encoder_queue_depth,
                            if ack.target_refresh_mhz != 0 {
                                ack.target_refresh_mhz
                            } else {
                                60_000
                            },
                            encode_us as u32,
                            ack.reserved,
                        );
                        if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                            if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                                sc.mode = if !req.readback_buffer_handle.is_null() {
                                    PresentMode::ReadbackShm
                                } else {
                                    PresentMode::ReadbackStream
                                };
                            }
                        }
                    }
                }
            }
            PresentMode::ReadbackShm => {
                // Zero host memcpy: vkCmdCopyImageToBuffer(bufferRowLength=0) directly into guest's
                // COHERENT_SHM VkBuffer handle (Spec 04 §2.6 & H1 buffer size validation)!
                let Some((dst_buf, buf_size)) = self
                    .buffers
                    .get(req.readback_buffer_handle)
                    .ok()
                    .and_then(|b| b.vk_buffer.map(|vb| (vb, b.size)))
                else {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        HeliosErrorCode::InvalidHandle,
                        "ReadbackShm requires bound COHERENT_SHM readback_buffer_handle",
                    );
                };
                if buf_size < frame_bytes {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                        HeliosErrorCode::InvalidArenaRef,
                        format!(
                            "ReadbackShm buffer too small: buf_size={buf_size} < frame_bytes={frame_bytes}"
                        ),
                    );
                }
                if let Err(e) = self.copy_image_to_buffer_sync(
                    qkey,
                    vk_image,
                    dst_buf,
                    width,
                    height,
                    &wait_sems,
                    &wait_stages,
                ) {
                    let mut out = DispatchOutcome::err_reply(
                        e.as_raw(),
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            HeliosErrorCode::DeviceLost
                        } else {
                            HeliosErrorCode::InternalError
                        },
                        format!("ReadbackShm copy failed: {e:?}"),
                    );
                    if e == vk::Result::ERROR_DEVICE_LOST {
                        out.async_event = Some(self.mark_device_lost(
                            seq_id,
                            queue_id,
                            op::OP_WSI_PRESENT,
                            status_block,
                        ));
                    }
                    return out;
                }
            }
            PresentMode::ReadbackStream => {
                // Fallback tight-stride staging copy for AF_VSOCK/TCP+TLS without COHERENT_SHM.
                match self.readback_image_to_vec(
                    req.swapchain_handle,
                    qkey,
                    vk_image,
                    width,
                    height,
                    frame_bytes,
                    &wait_sems,
                    &wait_stages,
                ) {
                    Ok(px) => stream_pixels = px,
                    Err(e) => {
                        let mut out = DispatchOutcome::err_reply(
                            e.as_raw(),
                            if e == vk::Result::ERROR_DEVICE_LOST {
                                HeliosErrorCode::DeviceLost
                            } else {
                                HeliosErrorCode::InternalError
                            },
                            format!("ReadbackStream copy failed: {e:?}"),
                        );
                        if e == vk::Result::ERROR_DEVICE_LOST {
                            out.async_event = Some(self.mark_device_lost(
                                seq_id,
                                queue_id,
                                op::OP_WSI_PRESENT,
                                status_block,
                            ));
                        }
                        return out;
                    }
                }
            }
        }

        // Update per-swapchain sync slots + global CL2 present pacing telemetry!
        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(timeline_sync_slot, encode_done_val);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(present_id_sync_slot, req.present_id);
            }
            sb.mirror_present_pacing(
                req.present_id,
                ack_pacing.0,
                ack_pacing.1,
                ack_pacing.2,
                ack_pacing.3,
                ack_pacing.4,
                0,
            );
        }

        if wants_reply || active_mode != PresentMode::DirectZeroCopy {
            let mut w = BinWriter::new();
            let resp = WsiPresentResp {
                vk_result: 0,
                width,
                height,
                stride,
                stream_pixels,
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_image_to_buffer_sync(
        &mut self,
        qkey: (u32, u32),
        src_image: vk::Image,
        dst_buf: vk::Buffer,
        width: u32,
        height: u32,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
    ) -> Result<(), vk::Result> {
        // H1: Reclaim ring slot via `recycle_sem` BEFORE resetting command buffer!
        let (cb, q) = {
            let qs = self.queues.get_mut(&qkey).expect("queue exists");
            let slot_idx = qs.next_slot % qs.cmd_ring.len();
            let (cb, prev_retire) = qs.cmd_ring[slot_idx];
            if prev_retire > 0 && self.supports_timeline_sem {
                // SAFETY: `qs.recycle_sem` belongs to `self.device`.
                let completed = unsafe { self.device.get_semaphore_counter_value(qs.recycle_sem) }?;
                if completed < prev_retire {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(std::slice::from_ref(&qs.recycle_sem))
                        .values(std::slice::from_ref(&prev_retire));
                    // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                    match unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) } {
                        Ok(()) => {}
                        Err(vk::Result::TIMEOUT) => {
                            // Retry once before aborting so we never reset an in-flight CB.
                            unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) }?;
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
            qs.cmd_ring[slot_idx] = (cb, 0);
            qs.next_slot = qs.next_slot.wrapping_add(1);
            (cb, qs.queue)
        };
        // SAFETY: `cb` is retired and belongs to a pool with `RESET_COMMAND_BUFFER`.
        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cb, &bi)?;

            // H1: Transition from `PRESENT_SRC_KHR` (NOT `UNDEFINED`!) to preserve rendered pixels.
            let to_src = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .image(src_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_src],
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0) // tight stride!
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            self.device.cmd_copy_image_to_buffer(
                cb,
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_buf,
                &[region],
            );

            let to_present = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ)
                .image(src_image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
            self.device.end_command_buffer(cb)?;

            let mut si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            if !wait_sems.is_empty() {
                si = si
                    .wait_semaphores(wait_sems)
                    .wait_dst_stage_mask(wait_stages);
            }
            self.device.queue_submit(q, &[si], vk::Fence::null())?;
            self.device.queue_wait_idle(q)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn readback_image_to_vec(
        &mut self,
        sc_handle: HeliosHandle,
        qkey: (u32, u32),
        vk_image: vk::Image,
        width: u32,
        height: u32,
        frame_bytes: u64,
        wait_sems: &[vk::Semaphore],
        wait_stages: &[vk::PipelineStageFlags],
    ) -> Result<Vec<u8>, vk::Result> {
        // Ensure lazy HOST_CACHED staging buffer exists for ReadbackStream.
        let (staging_buf, staging_mem) = {
            let sc = self
                .swapchains
                .get_mut(sc_handle)
                .map_err(|_| vk::Result::ERROR_OUT_OF_DATE_KHR)?;
            if sc.stream_staging_buf == vk::Buffer::null() || sc.stream_staging_size < frame_bytes {
                if sc.stream_staging_buf != vk::Buffer::null() {
                    // SAFETY: Old staging buffer belongs to `self.device`.
                    unsafe {
                        self.device.destroy_buffer(sc.stream_staging_buf, None);
                        self.device.free_memory(sc.stream_staging_mem, None);
                    }
                    sc.stream_staging_buf = vk::Buffer::null();
                    sc.stream_staging_mem = vk::DeviceMemory::null();
                    sc.stream_staging_size = 0;
                }
                let bci = vk::BufferCreateInfo::default()
                    .size(frame_bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST);
                // SAFETY: `bci` is valid.
                let buf = unsafe { self.device.create_buffer(&bci, None)? };
                // SAFETY: `buf` belongs to `self.device`.
                let mr = unsafe { self.device.get_buffer_memory_requirements(buf) };
                let mem_type = if (mr.memory_type_bits & (1u32 << self.host_visible_cached_mem_type)) != 0 {
                    self.host_visible_cached_mem_type
                } else {
                    mr.memory_type_bits.trailing_zeros().min(31)
                };
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(mr.size)
                    .memory_type_index(mem_type);
                // SAFETY: `ai` is valid.
                let mem = match unsafe { self.device.allocate_memory(&ai, None) } {
                    Ok(m) => m,
                    Err(e) => {
                        // SAFETY: Clean up `buf` on allocation failure.
                        unsafe {
                            self.device.destroy_buffer(buf, None);
                        }
                        return Err(e);
                    }
                };
                // SAFETY: `buf` and `mem` belong to `self.device`.
                if let Err(e) = unsafe { self.device.bind_buffer_memory(buf, mem, 0) } {
                    // SAFETY: Clean up `buf` and `mem` on bind failure.
                    unsafe {
                        self.device.destroy_buffer(buf, None);
                        self.device.free_memory(mem, None);
                    }
                    return Err(e);
                }
                sc.stream_staging_buf = buf;
                sc.stream_staging_mem = mem;
                sc.stream_staging_size = frame_bytes;
            }
            (sc.stream_staging_buf, sc.stream_staging_mem)
        };

        self.copy_image_to_buffer_sync(
            qkey,
            vk_image,
            staging_buf,
            width,
            height,
            wait_sems,
            wait_stages,
        )?;

        let mut out = vec![0u8; frame_bytes as usize];
        // SAFETY: `staging_mem` is HOST_VISIBLE and sized >= `frame_bytes`.
        unsafe {
            let ptr = self.device.map_memory(
                staging_mem,
                0,
                frame_bytes,
                vk::MemoryMapFlags::empty(),
            )?;
            core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), out.len());
            self.device.unmap_memory(staging_mem);
        }
        Ok(out)
    }

    fn handle_wsi_wait_for_present(&self, req: WsiWaitForPresentReq) -> DispatchOutcome {
        let vk_res = match self.swapchains.get(req.swapchain_handle) {
            Ok(sc) if sc.last_completed_present_id >= req.present_id => 0,
            Ok(_) => vk::Result::TIMEOUT.as_raw(),
            Err(_) => vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
        };
        let mut w = BinWriter::new();
        VkResultResp { vk_result: vk_res }.encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    // -----------------------------------------------------------------------
    // Canonical 22-Stage Deterministic Reverse-Order Teardown (Spec 03 §5.1)
    // -----------------------------------------------------------------------

    /// Dispatches a packet against a per-device `Mutex<VmVkDevice>`, automatically releasing
    /// `dev_mutex` across blocking GPU waits (`vkWaitForFences`, `vkWaitSemaphores`,
    /// `vkQueueWaitIdle`, `vkDeviceWaitIdle`), blocking present IPC (`PresentIpcClient::send_present_slot`),
    /// and pipeline compilation (`vkCreateGraphicsPipelines`, `vkCreateComputePipelines`) so
    /// sibling queues on the same `VkDevice` NEVER deadlock or stall!
    ///
    /// Caller MUST hold `OwnedVmDevice.alive.read()` (plus `sync_destroy_lock.read()` for wait
    /// ops and `pipeline_dep_lock.read()` for pipeline creation) for the duration of this call.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_with_mutex(
        dev_mutex: &Mutex<VmVkDevice>,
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
        match opcode {
            op::OP_VK_WAIT_FOR_FENCES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = WaitForFencesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(true);
                };
                let (vk_dev, vk_fences, handles_used) = {
                    let dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    let mut vk_fences = Vec::with_capacity(req.fences.len());
                    let mut handles_used = Vec::with_capacity(req.fences.len());
                    for h in &req.fences {
                        if let Ok(f) = dev.fences.get(*h) {
                            vk_fences.push(f.vk_fence);
                            handles_used.push(*h);
                        }
                    }
                    (Arc::clone(&dev.device), vk_fences, handles_used)
                };
                let res = if vk_fences.is_empty() {
                    Ok(())
                } else {
                    // SAFETY: All fences belong to `vk_dev` and caller holds `sync_destroy_lock.read()`.
                    unsafe { vk_dev.wait_for_fences(&vk_fences, req.wait_all, req.timeout_ns) }
                };
                if res.is_ok() {
                    if let Some(sb) = status_block {
                        let dev = dev_mutex.lock();
                        for h in handles_used {
                            if let Ok(f) = dev.fences.get(h) {
                                if let Some(slot) = f.sync_slot_idx {
                                    // SAFETY: `f.vk_fence` belongs to `dev.device`.
                                    if unsafe { dev.device.get_fence_status(f.vk_fence) }
                                        .unwrap_or(false)
                                    {
                                        sb.write_sync_slot(slot, f.pending_epoch);
                                    }
                                }
                            }
                        }
                    }
                }
                let vk_code = match res {
                    Ok(()) => vk::Result::SUCCESS.as_raw(),
                    Err(e) => e.as_raw(),
                };
                let mut w = BinWriter::new();
                VkResultResp { vk_result: vk_code }.encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            op::OP_VK_WAIT_SEMAPHORES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = WaitSemaphoresReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(true);
                };
                let (vk_dev, vk_sems, vals, handles) = {
                    let dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    if !dev.supports_timeline_sem {
                        let mut w = BinWriter::new();
                        VkResultResp {
                            vk_result: vk::Result::ERROR_FEATURE_NOT_PRESENT.as_raw(),
                        }
                        .encode(&mut w);
                        return DispatchOutcome::ok_reply(w.into_vec());
                    }
                    if req.semaphores.len() != req.values.len() {
                        return dev.malformed(true);
                    }
                    let mut vk_sems = Vec::with_capacity(req.semaphores.len());
                    let mut vals = Vec::with_capacity(req.values.len());
                    let mut handles = Vec::with_capacity(req.semaphores.len());
                    for (&sh, &v) in req.semaphores.iter().zip(req.values.iter()) {
                        let Ok(sem) = dev.semaphores.get(sh) else {
                            continue;
                        };
                        if !sem.is_timeline {
                            return DispatchOutcome::err_reply(
                                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                                HeliosErrorCode::InvalidHandle,
                                "WaitSemaphores requires timeline semaphores",
                            );
                        }
                        vk_sems.push(sem.vk_semaphore);
                        vals.push(v);
                        handles.push(sh);
                    }
                    (Arc::clone(&dev.device), vk_sems, vals, handles)
                };
                let res = if vk_sems.is_empty() {
                    Ok(())
                } else {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .flags(vk::SemaphoreWaitFlags::from_raw(req.flags))
                        .semaphores(&vk_sems)
                        .values(&vals);
                    // SAFETY: All timeline semaphores belong to `vk_dev` and caller holds `sync_destroy_lock.read()`.
                    unsafe { vk_dev.wait_semaphores(&wi, req.timeout_ns) }
                };
                if let Some(sb) = status_block {
                    let dev = dev_mutex.lock();
                    for sh in handles {
                        if let Ok(sem) = dev.semaphores.get(sh) {
                            if let Some(slot) = sem.sync_slot_idx {
                                // SAFETY: `sem.vk_semaphore` belongs to `dev.device`.
                                if let Ok(cur) = unsafe {
                                    dev.device.get_semaphore_counter_value(sem.vk_semaphore)
                                } {
                                    sb.write_sync_slot(slot, cur);
                                }
                            }
                        }
                    }
                }
                let mut w = BinWriter::new();
                VkResultResp {
                    vk_result: res.err().map_or(0, |e| e.as_raw()),
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            op::OP_VK_QUEUE_WAIT_IDLE => {
                let mut r = BinReader::new(payload);
                // Submit a zero-work timeline signal on the target queue under `dev_mutex`, then
                // drop `dev_mutex` and wait on the thread-safe timeline semaphore! This guarantees
                // both Vulkan external-sync compliance on VkQueue AND zero deadlock with other queues.
                let wait_target = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    let qfi = r.read_u32().unwrap_or(dev.primary_queue_family);
                    let qi = r.read_u32().unwrap_or(0);
                    let qkey = dev.resolve_queue_key(qfi, qi);
                    if dev.supports_timeline_sem {
                        let qs = dev.queues.get_mut(&qkey).expect("queue exists");
                        let q = qs.queue;
                        let sem = qs.recycle_sem;
                        let rv = qs.next_retire_val;
                        qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                        let submit_res = if dev.supports_sync2 {
                            let sig = vk::SemaphoreSubmitInfo::default()
                                .semaphore(sem)
                                .value(rv)
                                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                            let si = vk::SubmitInfo2::default()
                                .signal_semaphore_infos(std::slice::from_ref(&sig));
                            // SAFETY: `q` and `sem` belong to `dev.device`.
                            unsafe { dev.device.queue_submit2(q, &[si], vk::Fence::null()) }
                        } else {
                            let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                                .signal_semaphore_values(std::slice::from_ref(&rv));
                            let si = vk::SubmitInfo::default()
                                .signal_semaphores(std::slice::from_ref(&sem))
                                .push_next(&mut tl);
                            // SAFETY: `q` and `sem` belong to `dev.device`.
                            unsafe { dev.device.queue_submit(q, &[si], vk::Fence::null()) }
                        };
                        match submit_res {
                            Ok(()) => Some((Arc::clone(&dev.device), sem, rv)),
                            Err(e) => {
                                return dev.sync_vk_result(
                                    Err(e),
                                    seq_id,
                                    queue_id,
                                    opcode,
                                    status_block,
                                );
                            }
                        }
                    } else {
                        // Legacy non-timeline fallback: execute directly under lock.
                        let q = dev.queues[&qkey].queue;
                        // SAFETY: `q` belongs to `dev.device`.
                        let res = unsafe { dev.device.queue_wait_idle(q) };
                        return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                    }
                };
                if let Some((vk_dev, sem, rv)) = wait_target {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(std::slice::from_ref(&sem))
                        .values(std::slice::from_ref(&rv));
                    // SAFETY: `sem` belongs to `vk_dev` and caller holds `alive.read()`.
                    let res = unsafe { vk_dev.wait_semaphores(&wi, u64::MAX) };
                    let mut dev = dev_mutex.lock();
                    return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                }
                DispatchOutcome::none()
            }
            op::OP_VK_DEVICE_WAIT_IDLE => {
                // Signal every queue's timeline semaphore under `dev_mutex`, then wait unlocked!
                let wait_targets = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(true);
                    }
                    if dev.supports_timeline_sem && !dev.queues.is_empty() {
                        let supports_sync2 = dev.supports_sync2;
                        let vk_dev = Arc::clone(&dev.device);
                        let mut sems = Vec::with_capacity(dev.queues.len());
                        let mut vals = Vec::with_capacity(dev.queues.len());
                        let mut submit_err: Option<vk::Result> = None;
                        for qs in dev.queues.values_mut() {
                            let q = qs.queue;
                            let sem = qs.recycle_sem;
                            let rv = qs.next_retire_val;
                            qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
                            let res = if supports_sync2 {
                                let sig = vk::SemaphoreSubmitInfo::default()
                                    .semaphore(sem)
                                    .value(rv)
                                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                                let si = vk::SubmitInfo2::default()
                                    .signal_semaphore_infos(std::slice::from_ref(&sig));
                                // SAFETY: `q` and `sem` belong to `vk_dev`.
                                unsafe { vk_dev.queue_submit2(q, &[si], vk::Fence::null()) }
                            } else {
                                let mut tl = vk::TimelineSemaphoreSubmitInfo::default()
                                    .signal_semaphore_values(std::slice::from_ref(&rv));
                                let si = vk::SubmitInfo::default()
                                    .signal_semaphores(std::slice::from_ref(&sem))
                                    .push_next(&mut tl);
                                // SAFETY: `q` and `sem` belong to `vk_dev`.
                                unsafe { vk_dev.queue_submit(q, &[si], vk::Fence::null()) }
                            };
                            if let Err(e) = res {
                                submit_err = Some(e);
                                break;
                            }
                            sems.push(sem);
                            vals.push(rv);
                        }
                        if let Some(e) = submit_err {
                            return dev.sync_vk_result(
                                Err(e),
                                seq_id,
                                queue_id,
                                opcode,
                                status_block,
                            );
                        }
                        Some((vk_dev, sems, vals))
                    } else {
                        // SAFETY: `dev.device` is valid.
                        let res = unsafe { dev.device.device_wait_idle() };
                        return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                    }
                };
                if let Some((vk_dev, sems, vals)) = wait_targets {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sems)
                        .values(&vals);
                    // SAFETY: All `sems` belong to `vk_dev` and caller holds `alive.read()`.
                    let res = unsafe { vk_dev.wait_semaphores(&wi, u64::MAX) };
                    let mut dev = dev_mutex.lock();
                    return dev.sync_vk_result(res, seq_id, queue_id, opcode, status_block);
                }
                DispatchOutcome::none()
            }
            op::OP_WSI_PRESENT => {
                let mut r = BinReader::new(payload);
                let Ok(req) = WsiPresentReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                // For DirectZeroCopy with a live PresentIpcClient, submit GPU work under lock,
                // release `dev_mutex` across the blocking `send_present_slot` IPC roundtrip, then
                // re-lock to update pacing & sync slots!
                let ipc_stage = {
                    let mut dev = dev_mutex.lock();
                    if dev.device_lost {
                        return dev.device_lost_outcome(wants_reply);
                    }
                    let is_direct_ipc = dev.present_ipc.is_connected()
                        && dev.swapchains.get(req.swapchain_handle).is_ok_and(|sc| {
                            let eff = if sc.mode != PresentMode::DirectZeroCopy
                                && req.mode == PresentMode::DirectZeroCopy
                            {
                                sc.mode
                            } else {
                                req.mode
                            };
                            eff == PresentMode::DirectZeroCopy
                        });
                    if !is_direct_ipc {
                        return dev.handle_wsi_present(
                            req,
                            wants_reply,
                            seq_id,
                            queue_id,
                            status_block,
                        );
                    }
                    dev.prepare_direct_wsi_present(&req)
                };
                match ipc_stage {
                    Err(early) => early,
                    Ok((ipc_client, msg, meta)) => {
                        // Blocking Unix socket send/recv runs OUTSIDE `dev_mutex`!
                        let ack_opt = ipc_client.send_present_slot(&msg).ok().flatten();
                        let mut dev = dev_mutex.lock();
                        dev.finish_direct_wsi_present(&req, meta, ack_opt, wants_reply, status_block)
                    }
                }
            }
            op::OP_VK_CREATE_COMPUTE_PIPELINES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = CreateComputePipelinesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                Self::handle_create_compute_pipelines_with_mutex(
                    dev_mutex,
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            op::OP_VK_CREATE_GRAPHICS_PIPELINES => {
                let mut r = BinReader::new(payload);
                let Ok(req) = CreateGraphicsPipelinesReq::decode(&mut r) else {
                    return dev_mutex.lock().malformed(wants_reply);
                };
                Self::handle_create_graphics_pipelines_with_mutex(
                    dev_mutex,
                    req,
                    wants_reply,
                    seq_id,
                    queue_id,
                    status_block,
                )
            }
            _ => dev_mutex.lock().dispatch_packet_with_drr(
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

    #[allow(clippy::type_complexity)]
    fn prepare_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
    ) -> Result<
        (
            Arc<PresentIpcClient>,
            helios_shm::layout::PresentSlot,
            (u32, u32, u32, u16, u16, u64),
        ),
        DispatchOutcome,
    > {
        let (
            surface_id,
            width,
            height,
            vk_format,
            timeline_sync_slot,
            present_id_sync_slot,
            render_done_val,
            encode_done_val,
            timeline_sem,
        ) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return Err(DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown swapchain handle",
                ));
            };
            let Some(img) = sc.images.get_mut(req.image_index as usize) else {
                return Err(DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    "swapchain image index out of bounds",
                ));
            };
            img.initialized = true;
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
            (
                sc.surface_id,
                sc.width,
                sc.height,
                sc.vk_format,
                sc.timeline_sync_slot,
                sc.present_id_sync_slot,
                2 * k - 1,
                2 * k,
                sc.timeline_sem,
            )
        };
        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let Some(stride) = width.checked_mul(bpp) else {
            return Err(self.malformed(true));
        };
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let q_handle = self.queues[&qkey].queue;

        let mut wait_sems: Vec<vk::Semaphore> = Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_stages: Vec<vk::PipelineStageFlags> =
            Vec::with_capacity(req.wait_semaphores.len());
        let mut wait_sem_infos2: Vec<vk::SemaphoreSubmitInfo<'static>> =
            Vec::with_capacity(req.wait_semaphores.len());
        for &wh in &req.wait_semaphores {
            if let Ok(s) = self.semaphores.get(wh) {
                wait_sems.push(s.vk_semaphore);
                wait_stages.push(vk::PipelineStageFlags::ALL_COMMANDS);
                wait_sem_infos2.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(s.vk_semaphore)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
        }

        if self.supports_sync2 && self.supports_timeline_sem {
            let sig = vk::SemaphoreSubmitInfo::default()
                .semaphore(timeline_sem)
                .value(render_done_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let si = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&wait_sem_infos2)
                .signal_semaphore_infos(std::slice::from_ref(&sig));
            // SAFETY: `q_handle`, `wait_sem_infos2`, and `timeline_sem` belong to `self.device`.
            let _ = unsafe { self.device.queue_submit2(q_handle, &[si], vk::Fence::null()) };
        } else if !wait_sems.is_empty() {
            let si = vk::SubmitInfo::default()
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
            // SAFETY: `q_handle` and `wait_sems` belong to `self.device`.
            let _ = unsafe { self.device.queue_submit(q_handle, &[si], vk::Fence::null()) };
        }

        let msg = build_present_slot_msg(
            crate::present::hash_vm_id(&self.vm_id),
            surface_id,
            req.present_id,
            req.image_index,
            req.flags,
            render_done_val,
            encode_done_val,
            req.guest_submit_ns,
        );
        Ok((
            Arc::clone(&self.present_ipc),
            msg,
            (
                width,
                height,
                stride,
                timeline_sync_slot,
                present_id_sync_slot,
                encode_done_val,
            ),
        ))
    }

    fn finish_direct_wsi_present(
        &mut self,
        req: &WsiPresentReq,
        meta: (u32, u32, u32, u16, u16, u64),
        ack_opt: Option<helios_shm::layout::PresentAck>,
        wants_reply: bool,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (width, height, stride, timeline_sync_slot, present_id_sync_slot, encode_done_val) =
            meta;
        let mut ack_pacing = (monotonic_ns(), 0u32, 60_000u32, 500u32, 0u32);
        if let Some(ack) = ack_opt {
            let now_ns = monotonic_ns();
            let complete_ns = if ack.encode_complete_ns != 0 {
                ack.encode_complete_ns
            } else {
                now_ns
            };
            let encode_us = complete_ns
                .saturating_sub(req.guest_submit_ns)
                .min(100_000_000)
                / 1000;
            ack_pacing = (
                complete_ns,
                ack.encoder_queue_depth,
                if ack.target_refresh_mhz != 0 {
                    ack.target_refresh_mhz
                } else {
                    60_000
                },
                encode_us as u32,
                ack.reserved,
            );
            if ack.status == PRESENT_ACK_STATUS_FALLBACK_STAGING {
                if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
                    sc.mode = if !req.readback_buffer_handle.is_null() {
                        PresentMode::ReadbackShm
                    } else {
                        PresentMode::ReadbackStream
                    };
                }
            }
        }

        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            if (timeline_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(timeline_sync_slot, encode_done_val);
            }
            if (present_id_sync_slot as usize) < SYNC_SLOT_COUNT {
                sb.write_sync_slot(present_id_sync_slot, req.present_id);
            }
            sb.mirror_present_pacing(
                req.present_id,
                ack_pacing.0,
                ack_pacing.1,
                ack_pacing.2,
                ack_pacing.3,
                ack_pacing.4,
                0,
            );
        }

        if wants_reply {
            let mut w = BinWriter::new();
            let resp = WsiPresentResp {
                vk_result: 0,
                width,
                height,
                stride,
                stream_pixels: Vec::new(),
            };
            let _ = resp.encode(&mut w);
            DispatchOutcome::ok_reply(w.into_vec())
        } else {
            DispatchOutcome::none()
        }
    }

    /// Executes the exact 22-stage reverse-order Vulkan teardown. Idempotent.
    ///
    /// - Stage 0 stops and joins the async `RetirePoller` thread BEFORE any semaphores/pools are freed!
    /// - Stage 1 skips `device_wait_idle()` when `self.device_lost == true` (Spec 03 §5.1 / Spec 05 §2.4).
    /// - Stage 19 frees all pre-imported `COHERENT_SHM` super-slab `VkDeviceMemory` handles
    ///   **BEFORE** Stage 22 drops `shm_keepalive` (`VUID-vkFreeMemory-memory-00677`)!
    pub fn destroy(&mut self, status_block: Option<StatusBlockRef<'_>>) {
        if self.destroyed {
            return;
        }
        // Stage 0: Mark destroyed and stop/join background RetirePoller before touching Vulkan handles.
        self.destroyed = true;
        if let Some(ref mut poller) = self.retire_poller {
            poller.stop_and_join();
        }
        self.retire_poller = None;

        // Stage 1: Wait for host GPU idle ONLY if device is not already lost.
        if !self.device_lost {
            // SAFETY: `self.device` is healthy and valid.
            let _ = unsafe { self.device.device_wait_idle() };
        }

        // Persist updated host-generated pipeline cache back to PipelineCas (host-only, trusted).
        if self.shared_pipeline_cache != vk::PipelineCache::null() && !self.device_lost {
            // SAFETY: `self.shared_pipeline_cache` belongs to `self.device`.
            if let Ok(blob) = unsafe { self.device.get_pipeline_cache_data(self.shared_pipeline_cache) } {
                let _ = self.pipeline_cas.store_host_generated_blob(&blob);
            }
        }

        // Stage 2: Free per-queue command buffers, internal timeline semaphores & timestamp pools.
        for qs in self.queues.values_mut() {
            let cbs: Vec<vk::CommandBuffer> = qs.cmd_ring.drain(..).map(|(cb, _)| cb).collect();
            if !cbs.is_empty() {
                // SAFETY: `cbs` came from `qs.cmd_pool`.
                unsafe {
                    self.device.free_command_buffers(qs.cmd_pool, &cbs);
                }
            }
            // SAFETY: `qs.recycle_sem` belongs to `self.device`.
            unsafe {
                self.device.destroy_semaphore(qs.recycle_sem, None);
            }
            if qs.ts_query_pool != vk::QueryPool::null() {
                // SAFETY: `qs.ts_query_pool` belongs to `self.device`.
                unsafe {
                    self.device.destroy_query_pool(qs.ts_query_pool, None);
                }
                qs.ts_query_pool = vk::QueryPool::null();
            }
        }

        // Stage 3: Framebuffers.
        for fb in self.framebuffers.drain_live() {
            // SAFETY: `fb` belongs to `self.device`.
            unsafe {
                self.device.destroy_framebuffer(fb, None);
            }
        }

        // Stage 4: Render passes.
        for rp in self.render_passes.drain_live() {
            // SAFETY: `rp` belongs to `self.device`.
            unsafe {
                self.device.destroy_render_pass(rp, None);
            }
        }

        // Stage 5: Pipelines (including GPL libraries).
        for p in self.pipelines.drain_live() {
            // SAFETY: `p` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline(p, None);
            }
        }

        // Stage 6: Pipeline layouts.
        for pl in self.pipeline_layouts.drain_live() {
            // SAFETY: `pl` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline_layout(pl, None);
            }
        }

        // Stage 7: Pipeline caches (VM-private).
        for pc in self.pipeline_caches.drain_live() {
            // SAFETY: `pc` belongs to `self.device`.
            unsafe {
                self.device.destroy_pipeline_cache(pc, None);
            }
        }
        if self.shared_pipeline_cache != vk::PipelineCache::null() {
            // SAFETY: `self.shared_pipeline_cache` belongs to `self.device`.
            unsafe {
                self.device
                    .destroy_pipeline_cache(self.shared_pipeline_cache, None);
            }
            self.shared_pipeline_cache = vk::PipelineCache::null();
        }

        // Stage 8: Descriptor sets & descriptor pools (incl. chained overflow pools).
        let _ = self.descriptor_sets.drain_live();
        for dp_entry in self.descriptor_pools.drain_live() {
            for pool in dp_entry.pools {
                // SAFETY: `pool` belongs to `self.device`.
                unsafe {
                    self.device.destroy_descriptor_pool(pool, None);
                }
            }
        }

        // Stage 9: Descriptor set layouts.
        for dsl in self.descriptor_set_layouts.drain_live() {
            // SAFETY: `dsl` belongs to `self.device`.
            unsafe {
                self.device.destroy_descriptor_set_layout(dsl, None);
            }
        }

        // Stage 10: Shader modules.
        for sh in self.shader_modules.drain_live() {
            // SAFETY: `sh.vk_module` belongs to `self.device`.
            unsafe {
                self.device.destroy_shader_module(sh.vk_module, None);
            }
        }

        // Stage 11: Samplers.
        for s in self.samplers.drain_live() {
            // SAFETY: `s` belongs to `self.device`.
            unsafe {
                self.device.destroy_sampler(s, None);
            }
        }

        // Stage 12: Sampler YCbCr conversions.
        for y in self.ycbcr_conversions.drain_live() {
            // SAFETY: `y` belongs to `self.device`.
            unsafe {
                self.device.destroy_sampler_ycbcr_conversion(y, None);
            }
        }

        // Stage 13: Image views (strictly BEFORE swapchains & images!).
        for iv in self.image_views.drain_live() {
            // SAFETY: `iv` belongs to `self.device`.
            unsafe {
                self.device.destroy_image_view(iv, None);
            }
        }

        // Stage 14: Buffer views (strictly BEFORE buffers!).
        for bv in self.buffer_views.drain_live() {
            // SAFETY: `bv` belongs to `self.device`.
            unsafe {
                self.device.destroy_buffer_view(bv, None);
            }
        }

        // Stage 15: Swapchains (unregister HPRS, close exported FDs, destroy images & memory).
        let scs = self.swapchains.drain_live();
        for sc in scs {
            self.destroy_swapchain_entry(sc, status_block);
        }

        // Stage 16: Standalone images.
        for img in self.images.drain_live() {
            if !img.owned_by_swapchain {
                // SAFETY: `img.vk_image` belongs to `self.device`.
                unsafe {
                    self.device.destroy_image(img.vk_image, None);
                }
            }
        }

        // Stage 17: Buffers (materialized host VkBuffers; deferred descriptors simply drop).
        for buf in self.buffers.drain_live() {
            if let Some(vb) = buf.vk_buffer {
                // SAFETY: `vb` belongs to `self.device`.
                unsafe {
                    self.device.destroy_buffer(vb, None);
                }
            }
        }

        // Stage 18: Query pools, events, semaphores, fences.
        for qp in self.query_pools.drain_live() {
            // SAFETY: `qp.vk_pool` belongs to `self.device`.
            unsafe {
                self.device.destroy_query_pool(qp.vk_pool, None);
            }
        }
        for ev in self.events.drain_live() {
            // SAFETY: `ev` belongs to `self.device`.
            unsafe {
                self.device.destroy_event(ev, None);
            }
        }
        for sem in self.semaphores.drain_live() {
            // SAFETY: `sem.vk_semaphore` belongs to `self.device`.
            unsafe {
                self.device.destroy_semaphore(sem.vk_semaphore, None);
            }
        }
        for f in self.fences.drain_live() {
            // SAFETY: `f.vk_fence` belongs to `self.device`.
            unsafe {
                self.device.destroy_fence(f.vk_fence, None);
            }
        }

        // Stage 19: Device memory (regular + ALL pre-imported COHERENT_SHM super-slabs BEFORE munmap!).
        for backing in self.memories.drain_live() {
            if let MemoryBacking::HostAllocated {
                vk_memory,
                size,
                is_device_local,
                ..
            } = backing
            {
                // SAFETY: `vk_memory` belongs to `self.device`.
                unsafe {
                    self.device.free_memory(vk_memory, None);
                }
                if is_device_local {
                    self.vram_ledger.release(&self.vm_id, size, status_block);
                }
            }
        }
        self.host_device_memory_count = 0;
        if let Some(ref mut importer) = self.coherent_shm {
            // CRITICAL (`VUID-vkFreeMemory-memory-00677`): free imported host-pointer memory
            // BEFORE dropping `self.coherent_shm` / `self.shm_keepalive` at Stage 22!
            importer.destroy_all(&self.device);
        }

        // Stage 20: Per-queue command pools.
        for (_, qs) in self.queues.drain() {
            // SAFETY: `qs.cmd_pool` belongs to `self.device`.
            unsafe {
                self.device.destroy_command_pool(qs.cmd_pool, None);
            }
        }

        // Stage 21: Logical VkDevice.
        // SAFETY: Every child object created from `self.device` has been destroyed in Stages 2..20.
        unsafe {
            self.device.destroy_device(None);
        }

        // Stage 22: Drop COHERENT_SHM keepalive (now safe to munmap!) & keep ledger clean.
        self.coherent_shm = None;
        self.shm_keepalive = None;
    }
}

impl Drop for VmVkDevice {
    fn drop(&mut self) {
        self.destroy(None);
    }
}

// ---------------------------------------------------------------------------
// Host Memory Type Selection & Dual-Size (1 & 4097) BufferMemoryReqTable Probe
// ---------------------------------------------------------------------------

fn stage2_bits_to_stage1(s2: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    let raw = s2.as_raw();
    let mut out = vk::PipelineStageFlags::from_raw((raw & 0x0001_FFFF) as u32);
    if s2.contains(vk::PipelineStageFlags2::COPY)
        || s2.contains(vk::PipelineStageFlags2::RESOLVE)
        || s2.contains(vk::PipelineStageFlags2::BLIT)
        || s2.contains(vk::PipelineStageFlags2::CLEAR)
    {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    if s2.contains(vk::PipelineStageFlags2::INDEX_INPUT)
        || s2.contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT)
    {
        out |= vk::PipelineStageFlags::VERTEX_INPUT;
    }
    if s2.contains(vk::PipelineStageFlags2::ALL_TRANSFER) {
        out |= vk::PipelineStageFlags::TRANSFER;
    }
    out
}

fn select_host_memory_types(mem_props: &vk::PhysicalDeviceMemoryProperties) -> (u32, u32) {
    // Prefer pure `DEVICE_LOCAL` (NOT `HOST_VISIBLE`) from the LARGEST heap so AMD RADV does not
    // accidentally pick the 256 MiB BAR heap over full discrete VRAM. Fall back to any
    // `DEVICE_LOCAL` with largest heap (for unified/iGPU/llvmpipe).
    let mut best_pure_dl: Option<(u32, u64)> = None;
    let mut best_any_dl: Option<(u32, u64)> = None;
    // Prefer non-`DEVICE_LOCAL` `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` (system RAM staging)
    // to avoid wasting BAR / VRAM on CPU readback staging buffers.
    let mut best_sys_cached: Option<u32> = None;
    let mut best_any_cached: Option<u32> = None;
    let mut best_sys_coherent: Option<u32> = None;
    let mut best_any_coherent: Option<u32> = None;

    for i in 0..mem_props.memory_type_count {
        let mt = mem_props.memory_types[i as usize];
        let flags = mt.property_flags;
        let heap_idx = mt.heap_index as usize;
        let heap_size = if heap_idx < mem_props.memory_heap_count as usize {
            mem_props.memory_heaps[heap_idx].size
        } else {
            0
        };

        if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && best_pure_dl.is_none_or(|(_, sz)| heap_size > sz)
            {
                best_pure_dl = Some((i, heap_size));
            }
            if best_any_dl.is_none_or(|(_, sz)| heap_size > sz) {
                best_any_dl = Some((i, heap_size));
            }
        }

        let is_cached = flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        );
        let is_coherent = flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let is_dl = flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);

        if is_cached {
            if !is_dl && best_sys_cached.is_none() {
                best_sys_cached = Some(i);
            }
            if best_any_cached.is_none() {
                best_any_cached = Some(i);
            }
        } else if is_coherent {
            if !is_dl && best_sys_coherent.is_none() {
                best_sys_coherent = Some(i);
            }
            if best_any_coherent.is_none() {
                best_any_coherent = Some(i);
            }
        }
    }

    let dl = best_pure_dl.or(best_any_dl).map_or(0, |(idx, _)| idx);
    let hc = best_sys_cached
        .or(best_any_cached)
        .or(best_sys_coherent)
        .or(best_any_coherent)
        .unwrap_or(0);
    (dl, hc)
}

/// Maps a host `VkMemoryRequirements::memoryTypeBits` mask onto Helios's synthetic guest memory
/// type bitmask (`0 = DEVICE_LOCAL`, `1 = COHERENT_SHM` or `HOST_COHERENT`, `2 = HOST_CACHED`,
/// `3 = fallback HOST_CACHED` when SHM is cached).
pub(crate) fn map_host_bits_to_guest_bits(
    host_bits: u32,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    coherent_shm_mem_type: Option<u32>,
    coherent_shm_cached: bool,
    allow_coherent_shm: bool,
) -> u32 {
    let mut guest_bits = 0u32;
    let dl_ok = (host_bits & (1u32 << host_device_local_mem_type)) != 0;
    let hc_ok = (host_bits & (1u32 << host_visible_cached_mem_type)) != 0;
    if dl_ok {
        guest_bits |= 1 << 0;
    }
    if let Some(shm_mt) = coherent_shm_mem_type {
        let shm_ok = allow_coherent_shm && (host_bits & (1u32 << shm_mt)) != 0;
        if shm_ok {
            guest_bits |= 1 << 1;
            if coherent_shm_cached {
                guest_bits |= 1 << 2;
            }
        }
        if hc_ok {
            if coherent_shm_cached {
                guest_bits |= 1 << 3;
            } else {
                guest_bits |= 1 << 2;
            }
        }
    } else if hc_ok {
        guest_bits |= (1 << 1) | (1 << 2);
    }
    if guest_bits == 0 {
        // Never advertise 0 (violates Vulkan spec); fall back to DEVICE_LOCAL + non-SHM staging
        // so VkImage allocations are never steered onto COHERENT_SHM type 2 when SHM is cached!
        let fallback_staging_type = if coherent_shm_mem_type.is_some() && coherent_shm_cached {
            3
        } else {
            2
        };
        guest_bits = (1 << 0) | (1 << fallback_staging_type);
    }
    guest_bits
}

/// Probes canonical buffer usage classes at BOTH `size = 1` AND `size = 4097` (Spec 03 §2.1.3 & F12),
/// incorporating `robustUniformBufferAccessSizeAlignment` and `robustStorageBufferAccessSizeAlignment`,
/// and marking any non-linearly-padded usage class as `sync_fallback = true`.
#[allow(clippy::too_many_arguments)]
fn probe_buffer_memory_req_table(
    device: &ash::Device,
    caps: &HostGpuCapabilities,
    supports_1_3: bool,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    coherent_shm_mem_type: Option<u32>,
    coherent_shm_cached: bool,
    coherent_shm_bda: bool,
) -> BufferMemoryReqTable {
    let coherent_shm_active = coherent_shm_mem_type.is_some();
    let classes: &[vk::BufferUsageFlags] = &[
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER,
        vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::BufferUsageFlags::INDEX_BUFFER,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::BufferUsageFlags::INDIRECT_BUFFER,
        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    ];

    let mut entries = Vec::with_capacity(classes.len());
    let mut max_coherent_align = 256u64;

    for &usage in classes {
        let is_bda = usage == vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let query_one = |sz: u64, external: bool| -> vk::MemoryRequirements {
            let mut ext_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut bci = vk::BufferCreateInfo::default()
                .size(sz)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            if external {
                bci = bci.push_next(&mut ext_ci);
            }
            if supports_1_3 {
                let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
                let mut reqs2 = vk::MemoryRequirements2::default();
                // SAFETY: `info` borrows valid stack structs and Vulkan 1.3 is active.
                unsafe {
                    device.get_device_buffer_memory_requirements(&info, &mut reqs2);
                }
                reqs2.memory_requirements
            } else {
                // Vulkan 1.1/1.2 fallback: create & destroy a temporary VkBuffer to query requirements.
                // SAFETY: `bci` borrows valid stack structs.
                match unsafe { device.create_buffer(&bci, None) } {
                    Ok(tmp) => {
                        // SAFETY: `tmp` belongs to `device`.
                        let mr = unsafe { device.get_buffer_memory_requirements(tmp) };
                        unsafe {
                            device.destroy_buffer(tmp, None);
                        }
                        mr
                    }
                    Err(_) => vk::MemoryRequirements {
                        size: sz,
                        alignment: 256,
                        memory_type_bits: u32::MAX,
                    },
                }
            }
        };

        let n1 = query_one(1, false);
        let n4097 = query_one(4097, false);
        let (align, gran_1, gran_4097, ext_bits) =
            if coherent_shm_active && (!is_bda || coherent_shm_bda) {
                let e1 = query_one(1, true);
                let e4097 = query_one(4097, true);
                max_coherent_align = max_coherent_align.max(e1.alignment).max(e4097.alignment);
                (
                    n1.alignment
                        .max(e1.alignment)
                        .max(n4097.alignment)
                        .max(e4097.alignment),
                    n1.size.max(e1.size),
                    n4097.size.max(e4097.size),
                    e1.memory_type_bits & e4097.memory_type_bits,
                )
            } else {
                (n1.alignment.max(n4097.alignment), n1.size, n4097.size, 0)
            };

        let mut size_gran = align.max(1);
        if usage == vk::BufferUsageFlags::UNIFORM_BUFFER {
            size_gran = size_gran.max(caps.robust_ubo_access_size_alignment);
        } else if usage == vk::BufferUsageFlags::STORAGE_BUFFER {
            size_gran = size_gran.max(caps.robust_ssbo_access_size_alignment);
        }
        size_gran = size_gran.next_power_of_two();
        let align_pow2 = align.max(1).next_power_of_two();
        let expected_4097 = (4097 + size_gran - 1) & !(size_gran - 1);
        let linear_ok = gran_1 <= size_gran && gran_4097 <= expected_4097;

        let native_bits = n1.memory_type_bits & n4097.memory_type_bits;
        let combined_host_bits = if let Some(shm_mt) = coherent_shm_mem_type {
            let mut b = native_bits & !(1u32 << shm_mt);
            if (!is_bda || coherent_shm_bda) && (ext_bits & (1u32 << shm_mt)) != 0 {
                b |= 1u32 << shm_mt;
            }
            b
        } else {
            native_bits
        };
        let mem_bits = map_host_bits_to_guest_bits(
            combined_host_bits,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            coherent_shm_mem_type,
            coherent_shm_cached,
            !is_bda || coherent_shm_bda,
        );

        entries.push(BufferMemoryReqEntry {
            usage_mask: usage.as_raw(),
            alignment: align_pow2,
            size_granularity: size_gran,
            memory_type_bits: mem_bits,
            sync_fallback: !linear_ok,
        });
    }

    BufferMemoryReqTable {
        entries,
        max_coherent_buffer_alignment: max_coherent_align.next_power_of_two(),
        min_memory_map_alignment: caps.min_memory_map_alignment.max(64),
    }
}

/// Builds a canonical `DriverCachePartition` for a probed GPU.
pub fn partition_for_caps(caps: &HostGpuCapabilities) -> DriverCachePartition {
    let mut rob_mask = 0u64;
    if caps.robust_buffer_access2 {
        rob_mask |= 1 << 0;
    }
    if caps.robust_image_access2 {
        rob_mask |= 1 << 1;
    }
    if caps.null_descriptor {
        rob_mask |= 1 << 2;
    }
    DriverCachePartition {
        vendor_id: caps.vendor_id,
        device_id: caps.device_id,
        driver_version: caps.driver_version,
        pipeline_cache_uuid: caps.pipeline_cache_uuid,
        robustness_mask: rob_mask,
        abi_version: 1,
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn wsi_sync_slot_pool_exhausts_at_48_without_collision_and_recycles() {
        let mut pool = WsiSyncSlotPool::default();
        let mut pairs = Vec::new();
        for _ in 0..48 {
            let pair = pool.alloc_pair().expect("should allocate 48 disjoint pairs");
            assert!(pair.0 >= 384 && pair.0 < 480);
            assert_eq!(pair.1, pair.0 + 1);
            assert!(!pairs.contains(&pair), "slot pair collision detected");
            pairs.push(pair);
        }
        assert_eq!(
            pool.alloc_pair(),
            None,
            "49th swapchain must return None instead of colliding"
        );

        // Recycling frees the pair for reuse without collisions.
        let freed = pairs.pop().unwrap();
        pool.free_pair(freed);
        assert_eq!(pool.alloc_pair(), Some(freed));
        assert_eq!(pool.alloc_pair(), None);
    }

    #[test]
    fn image_memory_bits_never_advertise_coherent_shm_when_disallowed() {
        // NVIDIA RTX A5000 style layout: dl=0, hc=2, coherent_shm=4 (cached=true).
        let host_bits = (1 << 0) | (1 << 2) | (1 << 4);
        let img_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, Some(4), true, false);
        assert_eq!(
            img_bits,
            (1 << 0) | (1 << 3),
            "VkImage with allow_coherent_shm=false must advertise DEVICE_LOCAL (0) + fallback staging (3), never COHERENT_SHM (1/2)"
        );

        let buf_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, Some(4), true, true);
        assert_eq!(buf_bits, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3));

        let no_shm_bits = map_host_bits_to_guest_bits(host_bits, 0, 2, None, false, false);
        assert_eq!(no_shm_bits, (1 << 0) | (1 << 1) | (1 << 2));

        // Fallback when `host_bits` matches neither dl nor hc must NEVER steer onto cached SHM type 2!
        let fallback_cached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), true, false);
        assert_eq!(fallback_cached, (1 << 0) | (1 << 3));

        let fallback_uncached = map_host_bits_to_guest_bits(0, 0, 2, Some(4), false, false);
        assert_eq!(fallback_uncached, (1 << 0) | (1 << 2));
    }

    #[test]
    fn descriptor_pool_owned_sets_evict_from_slab() {
        let mut sets: GenSlab<u64> = GenSlab::new(HandleType::DescriptorSet, 1, 16);
        let h1 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 0);
        let h2 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 1);
        let h3 = HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 2);
        sets.insert(h1, 100).unwrap();
        sets.insert(h2, 200).unwrap();
        sets.insert(h3, 300).unwrap();

        let mut pool_entry = HostDescriptorPoolEntry {
            flags: vk::DescriptorPoolCreateFlags::empty(),
            max_sets: 4,
            pool_sizes: Vec::new(),
            mutable_type_lists: Vec::new(),
            pools: Vec::new(),
            owned_sets: [h1, h2].into_iter().collect(),
        };
        for sh in pool_entry.owned_sets.drain() {
            let _ = sets.remove(sh);
        }
        assert!(sets.get(h1).is_err());
        assert!(sets.get(h2).is_err());
        assert_eq!(sets.get(h3).copied().unwrap(), 300);
    }
}
