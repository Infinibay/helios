//! Host logical `VkDevice` creation, queue ring initialization, and slab setup.

mod extensions;
mod features;

use super::*;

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

        let enabled_ext_set =
            extensions::collect_enabled_extensions(&caps, bda_active, requested_extensions);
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
                caps.queue_families.iter().enumerate().find(|(_, q)| {
                    q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
            })
            .or_else(|| {
                caps.queue_families
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_count > 0)
            })
            .map(|(i, _)| i as u32)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let (device, feat_flags) = features::create_logical_device(
            instance,
            &caps,
            &enabled_ext_set,
            supports_1_2,
            supports_1_3,
            bda_active,
            &q_infos,
            &ext_ptrs,
        )?;
        let exts =
            extensions::load_device_extensions(instance, &device, &enabled_ext_set, &feat_flags);
        let ef = caps.ext_features;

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
                    instance, &device, &caps, region, heap_off, heap_size, bda_active,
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
            feat_flags.as_active,
            feat_flags.rt_pipe_active,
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
            push_descriptor_ext: exts.push_descriptor_ext,
            eds2_ext: exts.eds2_ext,
            eds3_ext: exts.eds3_ext,
            color_write_enable_ext: exts.color_write_enable_ext,
            maintenance5_ext: exts.maintenance5_ext,
            transform_feedback_ext: exts.transform_feedback_ext,
            line_rasterization_ext: exts.line_rasterization_ext,
            conditional_rendering_ext: exts.conditional_rendering_ext,
            fragment_shading_rate_ext: exts.fragment_shading_rate_ext,
            mesh_shader_ext: exts.mesh_shader_ext,
            calibrated_timestamps_ext: exts.calibrated_timestamps_ext,
            dynamic_rendering_local_read_ext: exts.dynamic_rendering_local_read_ext,
            acceleration_structure_ext: exts.acceleration_structure_ext,
            ray_tracing_pipeline_ext: exts.ray_tracing_pipeline_ext,
            ray_tracing_maintenance1_ext: exts.ray_tracing_maintenance1_ext,
            device_fault_ext: exts.device_fault_ext,
            active_eds2_logic_op: feat_flags.eds2_active && ef.eds2_logic_op,
            active_eds2_patch_control_points: feat_flags.eds2_active
                && ef.eds2_patch_control_points,
            active_eds3_mask: feat_flags.active_eds3_mask,
            active_maintenance6: feat_flags.m6_active,
            active_vertex_divisor: feat_flags.vad_active,
            active_depth_clip_control: feat_flags.dcc_active,
            active_depth_clip_enable: feat_flags.dce_active,
            active_geometry_streams: feat_flags.tf_active && ef.geometry_streams,
            active_provoking_vertex: feat_flags.pv_active,
            active_image_view_min_lod: feat_flags.min_lod_active,
            active_border_color_swizzle: feat_flags.bcs_active,
            active_conservative_rast: feat_flags.conservative_rast_active,
            active_fsr: feat_flags.fsr_active,
            active_dynamic_rendering_local_read: feat_flags.drlr_active,
            bda_active,
            robustness2_active: feat_flags.robustness2_active,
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
            pipeline_cache_dirty: false,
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
            acceleration_structures: GenSlab::new(
                HandleType::AccelerationStructure,
                device_slot,
                handle_caps::MAX_ACCELERATION_STRUCTURES as u32,
            ),
        })
    }
}
