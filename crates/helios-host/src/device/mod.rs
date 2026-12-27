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
    WsiDestroySwapchainReq, WsiPresentReq, WsiPresentResp, WsiSetCursorReq, WsiWaitForPresentReq,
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
    GetBufferDeviceAddressResp, GetCalibratedTimestampsReq, GetCalibratedTimestampsResp,
    GetDeviceImageSparseMemReqsReq, GetDeviceImageSubresourceLayoutReq, GetEventStatusReq,
    GetImageSparseMemReqsReq, GetImageSparseMemReqsResp, GetImageSubresourceLayoutReq,
    GetPipelineCacheDataReq, GetQueryPoolResultsReq, GetSemaphoreCounterReq,
    ImageSubresourceLayoutResp, MemoryRequirementsResp, MergePipelineCachesReq, QueueBindSparseReq,
    QueueSubmit2Req, ReadMemoryRangeReq, ReadMemoryRangeResp, RegisterShmMemoryReq,
    ResetDescriptorPoolReq, ResetEventReq, ResetFencesReq, ResetQueryPoolReq, SetEventReq,
    SignalSemaphoreReq, SparseImageFormatPropsDesc, SparseImageMemReqDesc, UpdateDescriptorSetsReq,
    VkResultResp, WaitForFencesReq, WaitSemaphoresReq, WriteMemoryRangeReq,
};
use helios_shm::{ShmRegion, StatusBlockRef, FLAG_ERROR, FLAG_SYNC_REPLY, SYNC_SLOT_COUNT};
use parking_lot::{Condvar, Mutex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

const CMD_RING_SLOTS: usize = 64;

mod descriptors;
mod dispatch;
mod dispatch_mutex;
mod init;
mod memory;
mod pipeline_compile;
mod pipelines;
mod present;
mod present_readback;
mod present_submit;
mod probe;
mod queries;
mod ray_tracing;
mod render_pass;
mod replay;
mod resources;
mod sparse;
mod submit;
mod sync;
mod teardown;
#[cfg(test)]
mod tests;
mod types;
mod views;

pub(crate) use probe::map_host_bits_to_guest_bits;
pub use probe::partition_for_caps;
use probe::*;
use types::*;
pub(crate) use types::{
    BufferEntry, CalibratedTimestampsDevice, DescriptorSetEntry, FenceEntry,
    HostDescriptorPoolEntry, ImageEntry, LineRasterizationDevice, QueryPoolEntry, ReplayScratch,
    SemaphoreEntry, ShaderEntry,
};
pub use types::{DispatchOutcome, WsiSyncSlotPool};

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
    pub(crate) conditional_rendering_ext: Option<ash::ext::conditional_rendering::Device>,
    pub(crate) fragment_shading_rate_ext: Option<ash::khr::fragment_shading_rate::Device>,
    pub(crate) mesh_shader_ext: Option<ash::ext::mesh_shader::Device>,
    pub(crate) calibrated_timestamps_ext: Option<CalibratedTimestampsDevice>,
    pub(crate) dynamic_rendering_local_read_ext:
        Option<ash::khr::dynamic_rendering_local_read::Device>,
    pub(crate) acceleration_structure_ext: Option<ash::khr::acceleration_structure::Device>,
    pub(crate) ray_tracing_pipeline_ext: Option<ash::khr::ray_tracing_pipeline::Device>,
    pub(crate) ray_tracing_maintenance1_ext: Option<ash::khr::ray_tracing_maintenance1::Device>,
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
    pub(crate) active_conservative_rast: bool,
    pub(crate) active_fsr: bool,
    pub(crate) active_dynamic_rendering_local_read: bool,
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
    pub(crate) pipeline_cache_dirty: bool,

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
    pub(crate) acceleration_structures: GenSlab<vk::AccelerationStructureKHR>,
}

impl Drop for VmVkDevice {
    fn drop(&mut self) {
        self.destroy(None);
    }
}

impl VmVkDevice {
    pub fn create_device_response(&self) -> CreateDeviceResp {
        CreateDeviceResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            coherent_shm_active: self.coherent_shm.is_some(),
            super_slab_size: self.coherent_shm.as_ref().map_or(0, |c| c.super_slab_size),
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

    pub fn diag_shm_and_fences(&self) -> (usize, Vec<u16>, u32, u64, usize) {
        let (active_slabs, slab_cap, slab_size_mib) = match &self.coherent_shm {
            Some(c) => (
                c.imported_slab_ids(),
                c.super_slab_count(),
                c.super_slab_size / (1024 * 1024),
            ),
            None => (Vec::new(), 0, 0),
        };
        let retire_in_flight = self
            .retire_poller
            .as_ref()
            .map_or(0, |p| p.in_flight_count());
        (
            self.fences.live_count(),
            active_slabs,
            slab_cap,
            slab_size_mib,
            retire_in_flight,
        )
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
                let mut addr_infos = vec![
                    vk::DeviceFaultAddressInfoEXT::default();
                    counts.address_info_count as usize
                ];
                let mut vendor_infos = vec![
                    vk::DeviceFaultVendorInfoEXT::default();
                    counts.vendor_info_count as usize
                ];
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

        let (ds, actual_pool) =
            self.allocate_descriptor_set_with_chaining_opt_var(dp_handle, dsl, None)?;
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
}
