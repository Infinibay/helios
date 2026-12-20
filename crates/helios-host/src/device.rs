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
use crate::capabilities::{HostGpuCapabilities, HostVulkanInstance, SandboxMode};
use crate::coherent_shm::CoherentShmImporter;
use crate::present::{
    build_present_slot_msg, build_register_swapchain_msg, monotonic_ns, HostSwapchainEntry,
    PresentIpcClient, SwapchainImageEntry, MAX_SWAPCHAIN_DIM, MAX_SWAPCHAIN_IMAGES,
};
use crate::scheduler::{AdmitDecision, DrrScheduler};
use crate::slab::{GenSlab, SlabError};
use crate::vram_ledger::{HeliosVramLedger, VramError};
use ash::vk;
use helios_proto::cmd_stream::{
    cmd_op, AlignedBuf, CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs, CmdBindPipelineArgs,
    CmdBufferBarrier2Pod, CmdBufferCopyRegion, CmdCopyBufferHeader, CmdDispatchArgs, CmdDrawArgs,
    CmdDrawIndexedArgs, CmdFillBufferArgs, CmdImageBarrier2Pod, CmdMemoryBarrier2Pod,
    CmdPushConstantsHeader, CmdRect2DPod, CmdStreamReader, CmdViewportPod, CmdWriteTimestamp2Args,
};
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
};
use helios_proto::vulkan::{
    AllocateMemoryReq, BindMemoryBatchReq, BufferMemoryReqEntry, BufferMemoryReqTable,
    CreateBufferReq, CreateDeviceResp, CreateFenceReq, CreateImageReq,
    CreateSemaphoreReq, CreateShaderModuleReq, DestroyHandleReq, MemoryRequirementsResp,
    QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp, RegisterShmMemoryReq, ResetFencesReq,
    VkResultResp, WaitForFencesReq, WriteMemoryRangeReq,
};
use helios_shm::{
    HostStatusBlock, ShmRegion, FLAG_ERROR, FLAG_SYNC_REPLY, SYNC_SLOT_COUNT,
};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::Arc;

const CMD_RING_SLOTS: usize = 64;

/// Result of dispatching a single decoded packet against `VmVkDevice`.
pub struct DispatchOutcome {
    /// Reply payload to send on `CompRing`/stream when `FLAG_SYNC_REPLY` was set.
    pub reply: Option<(u16, Vec<u8>)>,
    /// Optional unsolicited Host -> Guest async event (`OP_EVT_*`) for `CompRing[0]`.
    pub async_event: Option<(u16, Vec<u8>)>,
}

impl DispatchOutcome {
    fn none() -> Self {
        Self {
            reply: None,
            async_event: None,
        }
    }

    fn ok_reply(payload: Vec<u8>) -> Self {
        Self {
            reply: Some((0, payload)),
            async_event: None,
        }
    }

    fn err_reply(vk_result: i32, code: HeliosErrorCode, msg: impl Into<String>) -> Self {
        let mut w = BinWriter::new();
        let err = ErrorReplyPayload {
            vk_result,
            helios_err: code as u32,
            message: msg.into(),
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
        _size: u64,
    },
}

struct BufferEntry {
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    vk_buffer: Option<vk::Buffer>,
    bound_to_shm: bool,
}

struct ImageEntry {
    vk_image: vk::Image,
    owned_by_swapchain: bool,
}

struct ShaderEntry {
    vk_module: vk::ShaderModule,
    _blake3_hash: [u8; 32],
}

/// Host descriptor pool with transparent overflow pool chaining (Spec 03 §1.2 Class B).
struct HostDescriptorPoolEntry {
    flags: vk::DescriptorPoolCreateFlags,
    max_sets: u32,
    pool_sizes: Vec<vk::DescriptorPoolSize>,
    pools: Vec<vk::DescriptorPool>,
}

struct DescriptorSetEntry {
    vk_set: vk::DescriptorSet,
    _pool_handle: HeliosHandle,
}

struct FenceEntry {
    vk_fence: vk::Fence,
    sync_slot_idx: Option<u16>,
    pending_epoch: u64,
}

struct SemaphoreEntry {
    vk_semaphore: vk::Semaphore,
    is_timeline: bool,
    sync_slot_idx: Option<u16>,
}

struct QueueState {
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    recycle_sem: vk::Semaphore,
    cmd_ring: Vec<(vk::CommandBuffer, u64)>,
    next_slot: usize,
    next_retire_val: u64,
    /// Optional 2-slot timestamp query pool for DRR GPU time accounting.
    ts_query_pool: vk::QueryPool,
}

/// Pre-allocated scratch buffers cleared between `HCMD` records (0 heap allocs per command).
#[derive(Default)]
struct ReplayScratch {
    aligned_stream: AlignedBuf,
    vk_buffers: Vec<vk::Buffer>,
    vk_offsets: Vec<vk::DeviceSize>,
    vk_desc_sets: Vec<vk::DescriptorSet>,
    mem_barriers: Vec<vk::MemoryBarrier2<'static>>,
    buf_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    img_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    wait_sem_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    signal_sem_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
}

/// Per-VM isolated Vulkan 1.3 device state.
pub struct VmVkDevice {
    vm_id: String,
    device_slot: u8,
    vk_instance: Arc<HostVulkanInstance>,
    caps: HostGpuCapabilities,
    device: ash::Device,
    bda_active: bool,
    robustness2_active: bool,
    supports_sync2: bool,
    supports_timeline_sem: bool,
    supports_dynamic_rendering: bool,
    device_lost: bool,
    destroyed: bool,
    async_error_count: u32,

    // Host shared services
    vram_ledger: Arc<HeliosVramLedger>,
    scheduler: Arc<DrrScheduler>,
    spirv_cas: Arc<SpirvCas>,
    pipeline_cas: Arc<PipelineCas>,
    present_ipc: PresentIpcClient,

    // Pre-imported COHERENT_SHM super-slabs (Stage 19 freed BEFORE Stage 22 SHM drop!)
    coherent_shm: Option<CoherentShmImporter>,
    shm_keepalive: Option<ShmRegion>,
    buffer_req_table: BufferMemoryReqTable,
    host_device_local_mem_type: u32,
    host_visible_cached_mem_type: u32,
    host_device_memory_count: u32,
    max_host_device_memory: u32,

    // Queues & per-queue recycled command pools
    primary_queue_family: u32,
    queues: HashMap<(u32, u32), QueueState>,
    scratch: ReplayScratch,

    // Shared read-only host pipeline cache handle (VM-private wrapper)
    shared_pipeline_cache: vk::PipelineCache,

    // Sync-slot allocator for swapchain timeline / present_id slots (top of 0..480)
    next_wsi_sync_slot: u16,
    next_surface_id: u64,

    // Bounded chunked generational handle tables (canonical caps from 00-SPEC-REVIEW-SIGN-OFF.md)
    memories: GenSlab<MemoryBacking>,
    buffers: GenSlab<BufferEntry>,
    buffer_views: GenSlab<vk::BufferView>,
    images: GenSlab<ImageEntry>,
    image_views: GenSlab<vk::ImageView>,
    samplers: GenSlab<vk::Sampler>,
    ycbcr_conversions: GenSlab<vk::SamplerYcbcrConversion>,
    shader_modules: GenSlab<ShaderEntry>,
    descriptor_set_layouts: GenSlab<vk::DescriptorSetLayout>,
    descriptor_pools: GenSlab<HostDescriptorPoolEntry>,
    descriptor_sets: GenSlab<DescriptorSetEntry>,
    pipeline_layouts: GenSlab<vk::PipelineLayout>,
    pipeline_caches: GenSlab<vk::PipelineCache>,
    pipelines: GenSlab<vk::Pipeline>,
    render_passes: GenSlab<vk::RenderPass>,
    framebuffers: GenSlab<vk::Framebuffer>,
    fences: GenSlab<FenceEntry>,
    semaphores: GenSlab<SemaphoreEntry>,
    events: GenSlab<vk::Event>,
    query_pools: GenSlab<vk::QueryPool>,
    swapchains: GenSlab<HostSwapchainEntry>,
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

        // Collect host device extensions to enable.
        let mut ext_names: Vec<CString> = Vec::new();
        for ext in [
            "VK_KHR_swapchain",
            "VK_EXT_external_memory_host",
            "VK_EXT_robustness2",
            "VK_KHR_external_memory_fd",
            "VK_KHR_external_semaphore_fd",
            "VK_EXT_memory_budget",
        ] {
            if caps.host_extensions.contains(ext) {
                ext_names.push(CString::new(ext).expect("valid CStr"));
            }
        }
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

        // Feature chains: unconditionally enable VK_EXT_robustness2 when supported!
        let f10 = vk::PhysicalDeviceFeatures {
            robust_buffer_access: vk::TRUE,
            ..Default::default()
        };
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        if supports_1_2 {
            f12.timeline_semaphore = vk::Bool32::from(caps.supports_timeline_semaphore);
            f12.buffer_device_address = vk::Bool32::from(bda_active);
            f12.host_query_reset = vk::TRUE;
        }
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        if supports_1_3 {
            f13.synchronization2 = vk::Bool32::from(caps.supports_synchronization2);
            f13.dynamic_rendering = vk::Bool32::from(caps.supports_dynamic_rendering);
            f13.maintenance4 = vk::TRUE;
        }
        let robustness2_active = caps.supports_robustness2;
        let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(caps.robust_buffer_access2)
            .robust_image_access2(caps.robust_image_access2)
            .null_descriptor(caps.null_descriptor);

        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(f10);
        if supports_1_2 {
            features2 = features2.push_next(&mut f12);
        }
        if supports_1_3 {
            features2 = features2.push_next(&mut f13);
        }
        if robustness2_active {
            features2 = features2.push_next(&mut rob2);
        }

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut features2);

        // SAFETY: All feature/extension pointers live on the stack for `create_device`.
        let device = unsafe { instance.create_device(caps.physical_device, &dev_ci, None)? };

        // Create per-queue 64-slot recycled command buffer rings + internal timeline semaphores.
        let mut queues = HashMap::new();
        for &(qfi, cnt) in &created_families {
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
                let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None)? };
                let alloc_ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(CMD_RING_SLOTS as u32);
                // SAFETY: `cmd_pool` belongs to `device`.
                let cbs = unsafe { device.allocate_command_buffers(&alloc_ci)? };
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
                let recycle_sem = unsafe { device.create_semaphore(&sem_ci, None)? };

                let ts_ci = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                // SAFETY: `device` is valid.
                let ts_query_pool = unsafe { device.create_query_pool(&ts_ci, None) }
                    .unwrap_or(vk::QueryPool::null());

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
                    },
                );
            }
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

        // Probe BufferMemoryReqTable at size = 1 AND size = 4097 (Spec 03 §2.1.3 & F12).
        let buffer_req_table = probe_buffer_memory_req_table(
            &device,
            &caps,
            coherent_shm.is_some(),
            coherent_shm.as_ref().is_some_and(|c| c.is_host_cached),
            coherent_shm.as_ref().is_some_and(|c| c.bda_compatible),
        );

        let (host_device_local_mem_type, host_visible_cached_mem_type) =
            select_host_memory_types(&caps.memory_properties);

        // Initialize VM-private read-only host VkPipelineCache from host-validated PipelineCas.
        let initial_cache_data = pipeline_cas.read_initial_data();
        let pc_ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_data);
        // SAFETY: `initial_cache_data` was generated exclusively by the trusted host driver.
        let shared_pipeline_cache = unsafe { device.create_pipeline_cache(&pc_ci, None) }
            .unwrap_or(vk::PipelineCache::null());

        let max_host_device_memory = caps
            .max_memory_allocation_count
            .min(handle_caps::MAX_HOST_DEVICE_MEMORY as u32);
        // Memory GenSlab accommodates both host allocations and COHERENT_SHM suballoc handles.
        let mem_slab_cap = handle_caps::MAX_SHM_SUBALLOC_HANDLES as u32;

        let supports_sync2 = supports_1_3 && caps.supports_synchronization2;
        let supports_timeline_sem = supports_1_2 && caps.supports_timeline_semaphore;
        let supports_dynamic_rendering = supports_1_3 && caps.supports_dynamic_rendering;

        Ok(Self {
            vm_id,
            device_slot,
            vk_instance,
            caps,
            device,
            bda_active,
            robustness2_active,
            supports_sync2,
            supports_timeline_sem,
            supports_dynamic_rendering,
            device_lost: false,
            destroyed: false,
            async_error_count: 0,
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            present_ipc,
            coherent_shm,
            shm_keepalive,
            buffer_req_table,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            host_device_memory_count: 0,
            max_host_device_memory,
            primary_queue_family,
            queues,
            scratch: ReplayScratch::default(),
            shared_pipeline_cache,
            next_wsi_sync_slot: (SYNC_SLOT_COUNT as u16).saturating_sub(2),
            next_surface_id: 1,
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

    /// Marks the device lost (e.g. on TDR / `VK_ERROR_DEVICE_LOST`) and latches `HostStatusBlock`.
    pub fn mark_device_lost(
        &mut self,
        cmd_seq: u64,
        queue_id: u16,
        opcode: u16,
        status_block: Option<&HostStatusBlock>,
    ) -> (u16, Vec<u8>) {
        self.device_lost = true;
        let is_first = self.async_error_count == 0;
        self.async_error_count = self.async_error_count.saturating_add(1);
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
                    pools: vec![dp],
                },
            )
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

        let ds = self.allocate_descriptor_set_with_chaining(dp_handle, dsl)?;
        self.descriptor_sets
            .insert(
                ds_handle,
                DescriptorSetEntry {
                    vk_set: ds,
                    _pool_handle: dp_handle,
                },
            )
            .map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY)?;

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
        let entry = self
            .descriptor_pools
            .get_mut(pool_handle)
            .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let active_pool = *entry
            .pools
            .last()
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
        let ai = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(active_pool)
            .set_layouts(std::slice::from_ref(&layout));
        // SAFETY: `active_pool` and `layout` belong to `self.device`.
        match unsafe { self.device.allocate_descriptor_sets(&ai) } {
            Ok(mut sets) => Ok(sets.remove(0)),
            Err(vk::Result::ERROR_FRAGMENTED_POOL | vk::Result::ERROR_OUT_OF_POOL_MEMORY) => {
                // Cap chained overflow pools per handle to prevent abuse.
                if entry.pools.len() >= 16 {
                    return Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY);
                }
                let ci = vk::DescriptorPoolCreateInfo::default()
                    .flags(entry.flags)
                    .max_sets(entry.max_sets.max(16))
                    .pool_sizes(&entry.pool_sizes);
                // SAFETY: `ci` borrows valid `entry.pool_sizes`.
                let overflow_pool = unsafe { self.device.create_descriptor_pool(&ci, None)? };
                entry.pools.push(overflow_pool);
                let retry_ai = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(overflow_pool)
                    .set_layouts(std::slice::from_ref(&layout));
                // SAFETY: `overflow_pool` and `layout` belong to `self.device`.
                let mut sets = unsafe { self.device.allocate_descriptor_sets(&retry_ai)? };
                Ok(sets.remove(0))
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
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
                let Ok(req) = DestroyHandleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_get_buffer_device_address(req.handle)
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
            op::OP_VK_BIND_IMAGE_MEMORY2 => {
                let Ok(req) = BindMemoryBatchReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_bind_image_memory2(req, wants_reply, seq_id, queue_id, status_block)
            }
            op::OP_VK_CREATE_SHADER_MODULE | op::OP_VK_CREATE_SHADER_MODULE_BY_HASH => {
                let Ok(req) = CreateShaderModuleReq::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                let by_hash = opcode == op::OP_VK_CREATE_SHADER_MODULE_BY_HASH;
                self.handle_create_shader_module(
                    req,
                    bulk_data,
                    by_hash,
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
            op::OP_VK_QUEUE_SUBMIT2 => {
                let Ok(req) = QueueSubmit2Req::decode(&mut r) else {
                    return self.malformed(wants_reply);
                };
                self.handle_queue_submit2(req, bulk_data, wants_reply, seq_id, queue_id, status_block)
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
                self.handle_wsi_present(req, wants_reply, status_block)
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

    fn malformed(&self, wants_reply: bool) -> DispatchOutcome {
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

    fn ok_if_sync(&self, wants_reply: bool) -> DispatchOutcome {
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
        status_block: Option<&HostStatusBlock>,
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

    fn record_async_poison(
        &mut self,
        seq_id: u64,
        queue_id: u16,
        opcode: u16,
        handle: HeliosHandle,
        vk_result: i32,
        status_block: Option<&HostStatusBlock>,
    ) -> (u16, Vec<u8>) {
        let is_first = self.async_error_count == 0;
        self.async_error_count = self.async_error_count.saturating_add(1);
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
        status_block: Option<&HostStatusBlock>,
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
                Err(VramError::HardQuotaExceeded { .. } | VramError::HostPoolExhausted { .. }) => {
                    let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
                    let _ = self.memories.insert_poisoned(req.memory_handle, err);
                    if wants_reply {
                        return DispatchOutcome::err_reply(
                            err,
                            HeliosErrorCode::VramQuotaExceeded,
                            "VM VRAM quota exceeded",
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
                Err(_) => {}
            }
        }

        let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::from_raw(req.allocate_flags));
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.allocation_size)
            .memory_type_index(host_mem_type);
        if req.allocate_flags != 0 && self.bda_active {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        // SAFETY: `alloc_info` references valid stack structs.
        match unsafe { self.device.allocate_memory(&alloc_info, None) } {
            Ok(vk_memory) => {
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
        status_block: Option<&HostStatusBlock>,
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
            _size: req.size,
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
        status_block: Option<&HostStatusBlock>,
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
                // SAFETY: `vk_memory` is `HOST_VISIBLE` and `[offset..offset+len]` is in bounds.
                unsafe {
                    if let Ok(ptr) = self.device.map_memory(
                        vk_memory,
                        offset,
                        data.len() as u64,
                        vk::MemoryMapFlags::empty(),
                    ) {
                        core::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            ptr.cast::<u8>(),
                            data.len(),
                        );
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
                "unknown memory handle",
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
            // SAFETY: `[req.offset..end]` is verified in bounds of `vk_memory`.
            unsafe {
                match self.device.map_memory(
                    vk_memory,
                    req.offset,
                    req.size,
                    vk::MemoryMapFlags::empty(),
                ) {
                    Ok(ptr) => {
                        core::ptr::copy_nonoverlapping(
                            ptr.cast::<u8>(),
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

    fn handle_create_buffer(
        &mut self,
        req: CreateBufferReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        // Lazy VkBuffer materialization at BindBufferMemory2 (Spec 03 §2.1.3).
        let entry = BufferEntry {
            flags: req.flags,
            size: req.size,
            usage: req.usage,
            sharing_mode: req.sharing_mode,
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

    fn handle_get_buffer_mem_reqs(&mut self, handle: HeliosHandle) -> DispatchOutcome {
        let Ok(entry) = self.buffers.get(handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown buffer handle",
            );
        };
        let bci = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::from_raw(entry.flags))
            .size(entry.size.max(1))
            .usage(vk::BufferUsageFlags::from_raw(entry.usage))
            .sharing_mode(vk::SharingMode::from_raw(entry.sharing_mode as i32));
        let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
        let mut reqs2 = vk::MemoryRequirements2::default();
        // SAFETY: `info` borrows valid stack `BufferCreateInfo`.
        unsafe {
            self.device
                .get_device_buffer_memory_requirements(&info, &mut reqs2);
        }
        let mr = reqs2.memory_requirements;
        let mem_bits = if self.coherent_shm.is_some() {
            0b0111
        } else {
            0b0011
        };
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            let mem_info = match self.memories.get(bind.memory_handle) {
                Ok(MemoryBacking::HostAllocated { vk_memory, .. }) => {
                    (*vk_memory, bind.memory_offset, false)
                }
                Ok(MemoryBacking::CoherentShm {
                    super_slab_id,
                    slab_offset,
                    ..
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
                    (slab.vk_memory, *slab_offset + bind.memory_offset, true)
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
            let buf_entry = match self.buffers.get_mut(bind.resource_handle) {
                Ok(b) => b,
                Err(_) => continue,
            };

            // Materialize host VkBuffer WITH VkExternalMemoryBufferCreateInfo iff bound to COHERENT_SHM!
            let mut ext_buf_ci = vk::ExternalMemoryBufferCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
            let mut bci = vk::BufferCreateInfo::default()
                .flags(vk::BufferCreateFlags::from_raw(buf_entry.flags))
                .size(buf_entry.size.max(1))
                .usage(vk::BufferUsageFlags::from_raw(buf_entry.usage))
                .sharing_mode(vk::SharingMode::from_raw(buf_entry.sharing_mode as i32));
            if is_shm {
                bci = bci.push_next(&mut ext_buf_ci);
            }

            // SAFETY: `bci` (and optional `ext_buf_ci`) live on the stack for `create_buffer`.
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

            buf_entry.vk_buffer = Some(vk_buf);
            buf_entry.bound_to_shm = is_shm;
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
        w.write_i32(0);
        w.write_u64(addr);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    fn handle_create_image(
        &mut self,
        req: CreateImageReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        let ici = vk::ImageCreateInfo::default()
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
            .initial_layout(vk::ImageLayout::from_raw(req.initial_layout));
        // SAFETY: `ici` is valid.
        match unsafe { self.device.create_image(&ici, None) } {
            Ok(vk_image) => {
                if let Err(e) = self.images.insert(
                    req.image_handle,
                    ImageEntry {
                        vk_image,
                        owned_by_swapchain: false,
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
        let mut w = BinWriter::new();
        MemoryRequirementsResp {
            vk_result: 0,
            size: mr.size,
            alignment: mr.alignment,
            // Optimal images target Type 0 (DEVICE_LOCAL); fallback Type 3 also permitted.
            memory_type_bits: 0b1001,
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        for bind in req.binds {
            let Ok(MemoryBacking::HostAllocated { vk_memory, .. }) =
                self.memories.get(bind.memory_handle)
            else {
                continue;
            };
            let vk_mem = *vk_memory;
            let Ok(img) = self.images.get(bind.resource_handle) else {
                continue;
            };
            // SAFETY: `img.vk_image` and `vk_mem` belong to `self.device`.
            if let Err(e) = unsafe {
                self.device
                    .bind_image_memory(img.vk_image, vk_mem, bind.memory_offset)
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
        status_block: Option<&HostStatusBlock>,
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
                        _blake3_hash: validated.blake3_hash,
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
        status_block: Option<&HostStatusBlock>,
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
                if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                    sb.write_sync_slot(slot, u64::from(req.signaled));
                }
                let _ = self.fences.insert(
                    req.fence_handle,
                    FenceEntry {
                        vk_fence,
                        sync_slot_idx,
                        pending_epoch: u64::from(req.signaled),
                    },
                );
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
        status_block: Option<&HostStatusBlock>,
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
        status_block: Option<&HostStatusBlock>,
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
        status_block: Option<&HostStatusBlock>,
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
                if req.is_timeline {
                    if let (Some(slot), Some(sb)) = (sync_slot_idx, status_block) {
                        sb.write_sync_slot(slot, req.initial_value);
                    }
                }
                let _ = self.semaphores.insert(
                    req.semaphore_handle,
                    SemaphoreEntry {
                        vk_semaphore,
                        is_timeline: req.is_timeline,
                        sync_slot_idx,
                    },
                );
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

    fn handle_queue_submit2(
        &mut self,
        req: QueueSubmit2Req,
        bulk_data: Option<&[u8]>,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        // Work-conserving DRR admission check (Spec 05 §2.3).
        let (decision, provisional_ns) = self.scheduler.admit_submission(&self.vm_id);
        if let AdmitDecision::Throttle(delay) = decision {
            std::thread::sleep(delay);
        }

        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let (cmd_buf, retire_val, queue_handle, recycle_sem, ts_pool) = {
            let qs = self.queues.get_mut(&qkey).expect("primary queue exists");
            // Reclaim command buffer ring slot using internal timeline semaphore.
            let slot_idx = qs.next_slot % qs.cmd_ring.len();
            let (cb, prev_retire) = qs.cmd_ring[slot_idx];
            if prev_retire > 0 && self.supports_timeline_sem {
                // SAFETY: `qs.recycle_sem` belongs to `self.device`.
                let completed = unsafe { self.device.get_semaphore_counter_value(qs.recycle_sem) }
                    .unwrap_or(prev_retire);
                if completed < prev_retire {
                    let wi = vk::SemaphoreWaitInfo::default()
                        .semaphores(std::slice::from_ref(&qs.recycle_sem))
                        .values(std::slice::from_ref(&prev_retire));
                    // SAFETY: `qs.recycle_sem` is a valid timeline semaphore.
                    let _ = unsafe { self.device.wait_semaphores(&wi, 5_000_000_000) };
                }
            }
            // SAFETY: `cb` is retired and pool has `RESET_COMMAND_BUFFER`.
            let _ = unsafe {
                self.device
                    .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
            };
            let rv = qs.next_retire_val;
            qs.next_retire_val = qs.next_retire_val.wrapping_add(1).max(1);
            qs.cmd_ring[slot_idx] = (cb, rv);
            qs.next_slot = qs.next_slot.wrapping_add(1);
            (cb, rv, qs.queue, qs.recycle_sem, qs.ts_query_pool)
        };

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd_buf` was just reset.
        if let Err(e) = unsafe { self.device.begin_command_buffer(cmd_buf, &begin_info) } {
            return self.sync_vk_result(Err(e), seq_id, queue_id, op::OP_VK_QUEUE_SUBMIT2, status_block);
        }

        let record_ts = ts_pool != vk::QueryPool::null() && self.supports_sync2;
        if record_ts {
            // SAFETY: `ts_pool` has 2 timestamp queries.
            unsafe {
                self.device.cmd_reset_query_pool(cmd_buf, ts_pool, 0, 2);
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    ts_pool,
                    0,
                );
            }
        }

        // Replay either bulk-arena HCMD stream or inline cmd_streams with zero per-command heap allocs!
        if let Some(bulk_stream) = bulk_data {
            let _ = self.replay_hcmd_stream(cmd_buf, bulk_stream);
        }
        for stream in &req.cmd_streams {
            let _ = self.replay_hcmd_stream(cmd_buf, stream);
        }

        if record_ts {
            // SAFETY: `ts_pool` has 2 timestamp queries.
            unsafe {
                self.device.cmd_write_timestamp2(
                    cmd_buf,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    ts_pool,
                    1,
                );
            }
        }

        // SAFETY: `cmd_buf` is recording.
        if let Err(e) = unsafe { self.device.end_command_buffer(cmd_buf) } {
            return self.sync_vk_result(Err(e), seq_id, queue_id, op::OP_VK_QUEUE_SUBMIT2, status_block);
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
            unsafe { self.device.queue_submit2(queue_handle, &[submit_info], vk_fence) }
        } else {
            let submit_info =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd_buf));
            // SAFETY: `cmd_buf` and `vk_fence` belong to `self.device`.
            unsafe { self.device.queue_submit(queue_handle, &[submit_info], vk_fence) }
        };

        if let Err(e) = submit_res {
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

        // If a fence/timeline SHM sync_slot or DRR timestamp is attached and GPU finishes rapidly
        // (or on wait_for_fences), mirror completion into HostStatusBlock.sync_slots.
        if (fence_slot.is_some() || !timeline_updates.is_empty() || record_ts)
            && self.supports_timeline_sem
        {
            let wi = vk::SemaphoreWaitInfo::default()
                .semaphores(std::slice::from_ref(&recycle_sem))
                .values(std::slice::from_ref(&retire_val));
            // Quick 200 us poll: if GPU finished inline (common for small compute/draw), update
            // sync_slots + DRR immediately so guest sees 15 ns 0-RTT completion without blocking long jobs!
            // SAFETY: `recycle_sem` is a valid timeline semaphore on `self.device`.
            if unsafe { self.device.wait_semaphores(&wi, 200_000) }.is_ok() {
                if let Some(sb) = status_block {
                    if let Some(slot) = fence_slot {
                        sb.write_sync_slot(slot, fence_epoch);
                    }
                    for (slot, val) in timeline_updates {
                        sb.write_sync_slot(slot, val);
                    }
                }
                if record_ts {
                    let mut ticks = [0u64; 2];
                    // SAFETY: `ts_pool` completed via `recycle_sem`.
                    if unsafe {
                        self.device.get_query_pool_results(
                            ts_pool,
                            0,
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
                }
            }
        }

        self.ok_if_sync(wants_reply)
    }

    /// Replays an `HCMD` binary command stream into `cmd_buf` with **zero per-command heap allocations**.
    pub fn replay_hcmd_stream(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        stream_bytes: &[u8],
    ) -> Result<u32, String> {
        if stream_bytes.is_empty() {
            return Ok(0);
        }
        // Single copy into reusable 8-byte-aligned host-private `AlignedBuf` (TOCTOU safe!).
        self.scratch.aligned_stream.copy_from_slice(stream_bytes);
        let mut reader = CmdStreamReader::new(self.scratch.aligned_stream.as_bytes())
            .map_err(|e| format!("HCMD header invalid: {e}"))?;
        let mut count = 0u32;

        while let Some((rec_hdr, mut rec)) = reader
            .next_record()
            .map_err(|e| format!("HCMD record invalid: {e}"))?
        {
            count += 1;
            match rec_hdr.opcode {
                cmd_op::DRAW => {
                    let a: &CmdDrawArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_draw(
                            cmd_buf,
                            a.vertex_count,
                            a.instance_count,
                            a.first_vertex,
                            a.first_instance,
                        );
                    }
                }
                cmd_op::DRAW_INDEXED => {
                    let a: &CmdDrawIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_draw_indexed(
                            cmd_buf,
                            a.index_count,
                            a.instance_count,
                            a.first_index,
                            a.vertex_offset,
                            a.first_instance,
                        );
                    }
                }
                cmd_op::DISPATCH => {
                    let a: &CmdDispatchArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    // SAFETY: `cmd_buf` is recording.
                    unsafe {
                        self.device.cmd_dispatch(
                            cmd_buf,
                            a.group_count_x,
                            a.group_count_y,
                            a.group_count_z,
                        );
                    }
                }
                cmd_op::BIND_PIPELINE => {
                    let a: &CmdBindPipelineArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(&pipe) = self.pipelines.get(a.pipeline) {
                        // SAFETY: `pipe` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_bind_pipeline(
                                cmd_buf,
                                vk::PipelineBindPoint::from_raw(a.bind_point as i32),
                                pipe,
                            );
                        }
                    }
                }
                cmd_op::BIND_DESCRIPTOR_SETS => {
                    let h: &CmdBindDescriptorSetsHeader =
                        rec.read_pod().map_err(|e| e.to_string())?;
                    let set_handles: &[HeliosHandle] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    let dyn_offsets: &[u32] =
                        rec.read_pod_slice(256).map_err(|e| e.to_string())?;
                    if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                        self.scratch.vk_desc_sets.clear();
                        for &sh in set_handles {
                            if let Ok(entry) = self.descriptor_sets.get(sh) {
                                self.scratch.vk_desc_sets.push(entry.vk_set);
                            }
                        }
                        if !self.scratch.vk_desc_sets.is_empty() {
                            // SAFETY: `layout` and `vk_desc_sets` belong to `self.device`.
                            unsafe {
                                self.device.cmd_bind_descriptor_sets(
                                    cmd_buf,
                                    vk::PipelineBindPoint::from_raw(h.bind_point as i32),
                                    layout,
                                    h.first_set,
                                    &self.scratch.vk_desc_sets,
                                    dyn_offsets,
                                );
                            }
                        }
                    }
                }
                cmd_op::PUSH_CONSTANTS => {
                    let h: &CmdPushConstantsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let data = rec.read_bytes(256).map_err(|e| e.to_string())?;
                    if let Ok(&layout) = self.pipeline_layouts.get(h.layout) {
                        // SAFETY: `layout` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_push_constants(
                                cmd_buf,
                                layout,
                                vk::ShaderStageFlags::from_raw(h.stage_flags),
                                h.offset,
                                data,
                            );
                        }
                    }
                }
                cmd_op::BIND_VERTEX_BUFFERS => {
                    let first_binding = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                    let handles: &[HeliosHandle] =
                        rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                    self.scratch.vk_buffers.clear();
                    self.scratch.vk_offsets.clear();
                    for (&bh, &off) in handles.iter().zip(offsets.iter()) {
                        if let Some(vb) = self.buffers.get(bh).ok().and_then(|b| b.vk_buffer) {
                            self.scratch.vk_buffers.push(vb);
                            self.scratch.vk_offsets.push(off);
                        }
                    }
                    if !self.scratch.vk_buffers.is_empty() {
                        // SAFETY: All bound buffers belong to `self.device`.
                        unsafe {
                            self.device.cmd_bind_vertex_buffers(
                                cmd_buf,
                                *first_binding,
                                &self.scratch.vk_buffers,
                                &self.scratch.vk_offsets,
                            );
                        }
                    }
                }
                cmd_op::BIND_INDEX_BUFFER => {
                    let a: &CmdBindIndexBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        // SAFETY: `vb` belongs to `self.device`.
                        unsafe {
                            self.device.cmd_bind_index_buffer(
                                cmd_buf,
                                vb,
                                a.offset,
                                vk::IndexType::from_raw(a.index_type as i32),
                            );
                        }
                    }
                }
                cmd_op::COPY_BUFFER2 => {
                    let h: &CmdCopyBufferHeader = rec.read_pod().map_err(|e| e.to_string())?;
                    let regions: &[CmdBufferCopyRegion] =
                        rec.read_pod_slice(4096).map_err(|e| e.to_string())?;
                    if let (Some(src), Some(dst)) = (
                        self.buffers.get(h.src_buffer).ok().and_then(|b| b.vk_buffer),
                        self.buffers.get(h.dst_buffer).ok().and_then(|b| b.vk_buffer),
                    ) {
                        for reg in regions {
                            let c = vk::BufferCopy {
                                src_offset: reg.src_offset,
                                dst_offset: reg.dst_offset,
                                size: reg.size,
                            };
                            // SAFETY: `src` and `dst` belong to `self.device`.
                            unsafe {
                                self.device.cmd_copy_buffer(cmd_buf, src, dst, &[c]);
                            }
                        }
                    }
                }
                cmd_op::FILL_BUFFER => {
                    let a: &CmdFillBufferArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Some(dst) = self
                        .buffers
                        .get(a.dst_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                    {
                        // SAFETY: `dst` belongs to `self.device`.
                        unsafe {
                            self.device
                                .cmd_fill_buffer(cmd_buf, dst, a.dst_offset, a.size, a.data);
                        }
                    }
                }
                cmd_op::PIPELINE_BARRIER2 => {
                    let mems: &[CmdMemoryBarrier2Pod] =
                        rec.read_pod_slice(64).map_err(|e| e.to_string())?;
                    let bufs: &[CmdBufferBarrier2Pod] =
                        rec.read_pod_slice(256).map_err(|e| e.to_string())?;
                    let imgs: &[CmdImageBarrier2Pod] =
                        rec.read_pod_slice(256).map_err(|e| e.to_string())?;
                    self.scratch.mem_barriers.clear();
                    for m in mems {
                        self.scratch.mem_barriers.push(
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::from_raw(m.src_stage_mask))
                                .src_access_mask(vk::AccessFlags2::from_raw(m.src_access_mask))
                                .dst_stage_mask(vk::PipelineStageFlags2::from_raw(m.dst_stage_mask))
                                .dst_access_mask(vk::AccessFlags2::from_raw(m.dst_access_mask)),
                        );
                    }
                    self.scratch.buf_barriers.clear();
                    for b in bufs {
                        if let Some(vb) = self.buffers.get(b.buffer).ok().and_then(|x| x.vk_buffer)
                        {
                            self.scratch.buf_barriers.push(
                                vk::BufferMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(b.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        b.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(b.dst_access_mask))
                                    .src_queue_family_index(b.src_queue_family)
                                    .dst_queue_family_index(b.dst_queue_family)
                                    .buffer(vb)
                                    .offset(b.offset)
                                    .size(b.size),
                            );
                        }
                    }
                    self.scratch.img_barriers.clear();
                    for im in imgs {
                        if let Ok(ie) = self.images.get(im.image) {
                            self.scratch.img_barriers.push(
                                vk::ImageMemoryBarrier2::default()
                                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.src_stage_mask,
                                    ))
                                    .src_access_mask(vk::AccessFlags2::from_raw(im.src_access_mask))
                                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                                        im.dst_stage_mask,
                                    ))
                                    .dst_access_mask(vk::AccessFlags2::from_raw(im.dst_access_mask))
                                    .old_layout(vk::ImageLayout::from_raw(im.old_layout))
                                    .new_layout(vk::ImageLayout::from_raw(im.new_layout))
                                    .src_queue_family_index(im.src_queue_family)
                                    .dst_queue_family_index(im.dst_queue_family)
                                    .image(ie.vk_image)
                                    .subresource_range(vk::ImageSubresourceRange {
                                        aspect_mask: vk::ImageAspectFlags::from_raw(im.aspect_mask),
                                        base_mip_level: im.base_mip_level,
                                        level_count: im.level_count,
                                        base_array_layer: im.base_array_layer,
                                        layer_count: im.layer_count,
                                    }),
                            );
                        }
                    }
                    if self.supports_sync2 {
                        let dep = vk::DependencyInfo::default()
                            .memory_barriers(&self.scratch.mem_barriers)
                            .buffer_memory_barriers(&self.scratch.buf_barriers)
                            .image_memory_barriers(&self.scratch.img_barriers);
                        // SAFETY: All handles belong to `self.device`.
                        unsafe {
                            self.device.cmd_pipeline_barrier2(cmd_buf, &dep);
                        }
                    }
                }
                cmd_op::SET_VIEWPORT_WITH_COUNT => {
                    let vps: &[CmdViewportPod] =
                        rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                    self.scratch.viewports.clear();
                    for vp in vps {
                        self.scratch.viewports.push(vk::Viewport {
                            x: vp.x,
                            y: vp.y,
                            width: vp.width,
                            height: vp.height,
                            min_depth: vp.min_depth,
                            max_depth: vp.max_depth,
                        });
                    }
                    if !self.scratch.viewports.is_empty() {
                        // SAFETY: `cmd_buf` is recording.
                        unsafe {
                            self.device
                                .cmd_set_viewport(cmd_buf, 0, &self.scratch.viewports);
                        }
                    }
                }
                cmd_op::SET_SCISSOR_WITH_COUNT => {
                    let scs: &[CmdRect2DPod] =
                        rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                    self.scratch.scissors.clear();
                    for sc in scs {
                        self.scratch.scissors.push(vk::Rect2D {
                            offset: vk::Offset2D { x: sc.x, y: sc.y },
                            extent: vk::Extent2D {
                                width: sc.width,
                                height: sc.height,
                            },
                        });
                    }
                    if !self.scratch.scissors.is_empty() {
                        // SAFETY: `cmd_buf` is recording.
                        unsafe {
                            self.device
                                .cmd_set_scissor(cmd_buf, 0, &self.scratch.scissors);
                        }
                    }
                }
                cmd_op::END_RENDERING => {
                    if self.supports_dynamic_rendering {
                        // SAFETY: `cmd_buf` is inside dynamic rendering.
                        unsafe {
                            self.device.cmd_end_rendering(cmd_buf);
                        }
                    }
                }
                cmd_op::END_RENDER_PASS2 => {
                    // SAFETY: `cmd_buf` is inside a render pass.
                    unsafe {
                        self.device.cmd_end_render_pass(cmd_buf);
                    }
                }
                cmd_op::WRITE_TIMESTAMP2 => {
                    let a: &CmdWriteTimestamp2Args = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(&qp) = self.query_pools.get(a.query_pool) {
                        if self.supports_sync2 {
                            // SAFETY: `qp` belongs to `self.device`.
                            unsafe {
                                self.device.cmd_write_timestamp2(
                                    cmd_buf,
                                    vk::PipelineStageFlags2::from_raw(a.stage_mask),
                                    qp,
                                    a.query,
                                );
                            }
                        }
                    }
                }
                cmd_op::BEGIN_DEBUG_UTILS_LABEL
                | cmd_op::END_DEBUG_UTILS_LABEL
                | cmd_op::INSERT_DEBUG_UTILS_LABEL => {
                    // No-op when debug utils disabled on host.
                }
                _ => {
                    // Forward-compatible ignore of unimplemented optional dynamic-state records.
                }
            }
        }
        Ok(count)
    }

    // -----------------------------------------------------------------------
    // WSI & Zero-Copy Present (`0x0801..=0x0805`)
    // -----------------------------------------------------------------------

    fn alloc_wsi_sync_slot_pair(&mut self) -> (u16, u16) {
        let base = self.next_wsi_sync_slot.max(400);
        self.next_wsi_sync_slot = base.saturating_sub(2).max(400);
        (base, base + 1)
    }

    fn handle_wsi_create_swapchain(
        &mut self,
        req: WsiCreateSwapchainReq,
        status_block: Option<&HostStatusBlock>,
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

        let surface_id = self.next_surface_id;
        self.next_surface_id += 1;
        let (timeline_sync_slot, present_id_sync_slot) = self.alloc_wsi_sync_slot_pair();
        let export_opaque = req.helios_present_mode == PresentMode::DirectZeroCopy
            && self.caps.supports_external_memory_fd
            && self.present_ipc.is_connected();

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
        if export_opaque && self.caps.supports_external_semaphore_fd {
            sem_ci = sem_ci.push_next(&mut ext_sem_ci);
        }
        // SAFETY: `sem_ci` references valid stack data.
        let timeline_sem = match unsafe { self.device.create_semaphore(&sem_ci, None) } {
            Ok(s) => s,
            Err(e) => {
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain timeline semaphore failed: {e:?}"),
                );
            }
        };

        let exported_sem_fd = if export_opaque && self.caps.supports_external_semaphore_fd {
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

        let mut images = Vec::with_capacity(req.image_handles.len());
        let bpp = HostSwapchainEntry::bytes_per_pixel(req.vk_format);
        let tight_stride = req.width * bpp;

        for (slot_idx, &img_handle) in req.image_handles.iter().enumerate() {
            let mut ext_img_ci = vk::ExternalMemoryImageCreateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut ici = vk::ImageCreateInfo::default()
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
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(
                    vk::ImageUsageFlags::from_raw(req.image_usage)
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST
                        | vk::ImageUsageFlags::COLOR_ATTACHMENT,
                )
                .initial_layout(vk::ImageLayout::UNDEFINED);
            if export_opaque {
                ici = ici.push_next(&mut ext_img_ci);
            }

            // SAFETY: `ici` is valid.
            let vk_image = match unsafe { self.device.create_image(&ici, None) } {
                Ok(img) => img,
                Err(e) => {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("swapchain image create failed: {e:?}"),
                    );
                }
            };
            // SAFETY: `vk_image` belongs to `self.device`.
            let mr = unsafe { self.device.get_image_memory_requirements(vk_image) };
            if let Err(e) = self
                .vram_ledger
                .try_reserve(&self.vm_id, mr.size, status_block)
            {
                // SAFETY: Clean up image on VRAM quota rejection.
                unsafe {
                    self.device.destroy_image(vk_image, None);
                }
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw(),
                    HeliosErrorCode::VramQuotaExceeded,
                    format!("swapchain VRAM quota exceeded: {e}"),
                );
            }

            let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
                .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(vk_image);
            let mut ai = vk::MemoryAllocateInfo::default()
                .allocation_size(mr.size)
                .memory_type_index(self.host_device_local_mem_type);
            if export_opaque {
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
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::VramQuotaExceeded,
                        format!("swapchain memory alloc failed: {e:?}"),
                    );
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
                return DispatchOutcome::err_reply(
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("swapchain bind failed: {e:?}"),
                );
            }

            let exported_mem_fd = if export_opaque {
                let ext_mem = ash::khr::external_memory_fd::Device::new(
                    self.vk_instance.instance(),
                    &self.device,
                );
                let info = vk::MemoryGetFdInfoKHR::default()
                    .memory(vk_memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
                // SAFETY: `vk_memory` was created with `OPAQUE_FD` export handle type.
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
                    tight_stride,
                    mr.size,
                    self.host_device_local_mem_type,
                    self.caps.gpu_index,
                    exported_sem_fd.is_some(),
                );
                let _ = self
                    .present_ipc
                    .register_swapchain_image(&reg_msg, mfd, exported_sem_fd);
            }

            let _ = self.images.insert(
                img_handle,
                ImageEntry {
                    vk_image,
                    owned_by_swapchain: true,
                },
            );
            images.push(SwapchainImageEntry {
                image_handle: img_handle,
                vk_image,
                vk_memory,
                memory_size: mr.size,
                exported_mem_fd,
            });
        }

        if let Some(sb) = status_block {
            sb.write_sync_slot(timeline_sync_slot, 0);
            sb.write_sync_slot(present_id_sync_slot, 0);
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
        if let Err(e) = self.swapchains.insert(req.swapchain_handle, sc) {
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        if let Ok(Some(sc)) = self.swapchains.remove(handle) {
            self.destroy_swapchain_entry(sc, status_block);
        }
        self.ok_if_sync(wants_reply)
    }

    fn destroy_swapchain_entry(
        &mut self,
        sc: HostSwapchainEntry,
        status_block: Option<&HostStatusBlock>,
    ) {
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        // Signal acquire binary semaphore & fence cleanly via an empty queue_submit2 on primary queue.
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
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        let (surface_id, width, height, vk_format, vk_image, timeline_sync_slot, present_id_sync_slot, render_done_val, encode_done_val, timeline_sem) = {
            let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::InvalidHandle,
                    "unknown swapchain handle",
                );
            };
            let Some(img) = sc.images.get(req.image_index as usize) else {
                return DispatchOutcome::err_reply(
                    vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw(),
                    HeliosErrorCode::MalformedPayload,
                    "swapchain image index out of bounds",
                );
            };
            sc.timeline_counter += 1;
            let k = sc.timeline_counter;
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
            )
        };

        let bpp = HostSwapchainEntry::bytes_per_pixel(vk_format);
        let stride = width * bpp;
        let frame_bytes = (stride as u64) * (height as u64);
        let qkey = self.resolve_queue_key(req.queue_family_index, req.queue_index);
        let q_handle = self.queues[&qkey].queue;

        let mut stream_pixels = Vec::new();
        match req.mode {
            PresentMode::DirectZeroCopy => {
                // Signal render_done_val on swapchain timeline semaphore and notify HPRS IPC if connected.
                if self.supports_sync2 && self.supports_timeline_sem {
                    let sig = vk::SemaphoreSubmitInfo::default()
                        .semaphore(timeline_sem)
                        .value(render_done_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    let si = vk::SubmitInfo2::default()
                        .signal_semaphore_infos(std::slice::from_ref(&sig));
                    // SAFETY: `q_handle` and `timeline_sem` belong to `self.device`.
                    let _ = unsafe { self.device.queue_submit2(q_handle, &[si], vk::Fence::null()) };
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
                    let _ = self.present_ipc.send_present_slot(&msg);
                }
            }
            PresentMode::ReadbackShm => {
                // Zero host memcpy: vkCmdCopyImageToBuffer(bufferRowLength=0) directly into guest's
                // COHERENT_SHM VkBuffer handle (Spec 04 §2.6 & 00-SPEC-REVIEW-SIGN-OFF.md F14)!
                let Some(dst_buf) = self
                    .buffers
                    .get(req.readback_buffer_handle)
                    .ok()
                    .and_then(|b| b.vk_buffer)
                else {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        HeliosErrorCode::InvalidHandle,
                        "ReadbackShm requires bound COHERENT_SHM readback_buffer_handle",
                    );
                };
                if let Err(e) = self.copy_image_to_buffer_sync(qkey, vk_image, dst_buf, width, height)
                {
                    return DispatchOutcome::err_reply(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("ReadbackShm copy failed: {e:?}"),
                    );
                }
            }
            PresentMode::ReadbackStream => {
                // Fallback tight-stride staging copy for AF_VSOCK/TCP+TLS without COHERENT_SHM.
                match self.readback_image_to_vec(req.swapchain_handle, qkey, vk_image, width, height, frame_bytes) {
                    Ok(px) => stream_pixels = px,
                    Err(e) => {
                        return DispatchOutcome::err_reply(
                            e.as_raw(),
                            HeliosErrorCode::InternalError,
                            format!("ReadbackStream copy failed: {e:?}"),
                        );
                    }
                }
            }
        }

        // Update per-swapchain sync slots + global CL2 present pacing telemetry!
        if let Ok(sc) = self.swapchains.get_mut(req.swapchain_handle) {
            sc.last_completed_present_id = req.present_id;
        }
        if let Some(sb) = status_block {
            sb.write_sync_slot(timeline_sync_slot, encode_done_val);
            sb.write_sync_slot(present_id_sync_slot, req.present_id);
            sb.mirror_present_pacing(req.present_id, monotonic_ns(), 0, 60_000, 500, 0, 0);
        }

        if wants_reply || req.mode != PresentMode::DirectZeroCopy {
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

    fn copy_image_to_buffer_sync(
        &mut self,
        qkey: (u32, u32),
        src_image: vk::Image,
        dst_buf: vk::Buffer,
        width: u32,
        height: u32,
    ) -> Result<(), vk::Result> {
        let qs = self.queues.get_mut(&qkey).expect("queue exists");
        let cb = qs.cmd_ring[qs.next_slot % qs.cmd_ring.len()].0;
        qs.next_slot = qs.next_slot.wrapping_add(1);
        let q = qs.queue;
        // SAFETY: `cb` belongs to `qs.cmd_pool` with `RESET_COMMAND_BUFFER`.
        unsafe {
            self.device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())?;
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device.begin_command_buffer(cb, &bi)?;

            let to_src = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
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

            let si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            self.device.queue_submit(q, &[si], vk::Fence::null())?;
            self.device.queue_wait_idle(q)?;
        }
        Ok(())
    }

    fn readback_image_to_vec(
        &mut self,
        sc_handle: HeliosHandle,
        qkey: (u32, u32),
        vk_image: vk::Image,
        width: u32,
        height: u32,
        frame_bytes: u64,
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
                }
                let bci = vk::BufferCreateInfo::default()
                    .size(frame_bytes)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST);
                // SAFETY: `bci` is valid.
                let buf = unsafe { self.device.create_buffer(&bci, None)? };
                // SAFETY: `buf` belongs to `self.device`.
                let mr = unsafe { self.device.get_buffer_memory_requirements(buf) };
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(mr.size)
                    .memory_type_index(self.host_visible_cached_mem_type);
                // SAFETY: `ai` is valid.
                let mem = unsafe { self.device.allocate_memory(&ai, None)? };
                // SAFETY: `buf` and `mem` belong to `self.device`.
                unsafe {
                    self.device.bind_buffer_memory(buf, mem, 0)?;
                }
                sc.stream_staging_buf = buf;
                sc.stream_staging_mem = mem;
                sc.stream_staging_size = frame_bytes;
            }
            (sc.stream_staging_buf, sc.stream_staging_mem)
        };

        self.copy_image_to_buffer_sync(qkey, vk_image, staging_buf, width, height)?;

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

    /// Executes the exact 22-stage reverse-order Vulkan teardown. Idempotent.
    ///
    /// - Stage 1 skips `device_wait_idle()` when `self.device_lost == true` (Spec 03 §5.1 / Spec 05 §2.4).
    /// - Stage 19 frees all pre-imported `COHERENT_SHM` super-slab `VkDeviceMemory` handles
    ///   **BEFORE** Stage 22 drops `shm_keepalive` (`VUID-vkFreeMemory-memory-00677`)!
    pub fn destroy(&mut self, status_block: Option<&HostStatusBlock>) {
        if self.destroyed {
            return;
        }
        // Stage 0: Mark destroyed so no new work is accepted.
        self.destroyed = true;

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
            // SAFETY: `qp` belongs to `self.device`.
            unsafe {
                self.device.destroy_query_pool(qp, None);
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

fn select_host_memory_types(mem_props: &vk::PhysicalDeviceMemoryProperties) -> (u32, u32) {
    let mut device_local = 0u32;
    let mut host_cached = 0u32;
    let mut host_coherent = None;
    for i in 0..mem_props.memory_type_count {
        let flags = mem_props.memory_types[i as usize].property_flags;
        if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) && device_local == 0 {
            device_local = i;
        }
        if flags.contains(
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            host_cached = i;
        } else if flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            && host_coherent.is_none()
        {
            host_coherent = Some(i);
        }
    }
    if host_cached == 0 {
        if let Some(hc) = host_coherent {
            host_cached = hc;
        }
    }
    (device_local, host_cached)
}

/// Probes canonical buffer usage classes at BOTH `size = 1` AND `size = 4097` (Spec 03 §2.1.3 & F12),
/// incorporating `robustUniformBufferAccessSizeAlignment` and `robustStorageBufferAccessSizeAlignment`,
/// and marking any non-linearly-padded usage class as `sync_fallback = true`.
fn probe_buffer_memory_req_table(
    device: &ash::Device,
    caps: &HostGpuCapabilities,
    coherent_shm_active: bool,
    coherent_shm_cached: bool,
    coherent_shm_bda: bool,
) -> BufferMemoryReqTable {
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

    let shm_bits: u32 = if coherent_shm_active {
        if coherent_shm_cached {
            (1 << 1) | (1 << 2)
        } else {
            1 << 1
        }
    } else {
        (1 << 1) | (1 << 2)
    };
    let fallback_bit: u32 = if coherent_shm_cached || !coherent_shm_active {
        1 << 3
    } else {
        1 << 2
    };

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
            let info = vk::DeviceBufferMemoryRequirements::default().create_info(&bci);
            let mut reqs2 = vk::MemoryRequirements2::default();
            // SAFETY: `info` borrows valid stack structs.
            unsafe {
                device.get_device_buffer_memory_requirements(&info, &mut reqs2);
            }
            reqs2.memory_requirements
        };

        let n1 = query_one(1, false);
        let n4097 = query_one(4097, false);
        let (align, gran_1, gran_4097) = if coherent_shm_active && (!is_bda || coherent_shm_bda) {
            let e1 = query_one(1, true);
            let e4097 = query_one(4097, true);
            max_coherent_align = max_coherent_align.max(e1.alignment).max(e4097.alignment);
            (
                n1.alignment.max(e1.alignment).max(n4097.alignment).max(e4097.alignment),
                n1.size.max(e1.size),
                n4097.size.max(e4097.size),
            )
        } else {
            (n1.alignment.max(n4097.alignment), n1.size, n4097.size)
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

        let mut mem_bits = 1u32 << 0; // DEVICE_LOCAL
        if !is_bda || coherent_shm_bda {
            mem_bits |= shm_bits;
        }
        mem_bits |= fallback_bit;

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
