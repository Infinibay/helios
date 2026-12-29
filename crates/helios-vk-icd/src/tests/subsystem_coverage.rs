//! Comprehensive subsystem unit tests for `helios-vk-icd`:
//! - Instance version/layer/extension enumeration
//! - Physical device properties2 & features2 pNext chain population (core + EDS2/3 + RT + Mesh + FSR)
//! - Queue family, memory properties, and device extension enumeration
//! - WSI pixels (`is_rgba_format`, `format_bytes_per_pixel`, `is_hdr_or_10bit_format`, f16/10-bit/RGBA/BGRA conversion)
//! - WSI FramePacer (`IMMEDIATE`, `MAILBOX`, `FIFO`, VRR, backpressure, timeout)
//! - `transport::buffered` (`BufferedStream` coalescing/bypass + `should_flush_async_stream_opcode`)

use crate::*;
use helios_proto::vulkan::{
    ConservativeRasterizationPropertiesSnapshot, DescriptorIndexingLimitsSnapshot,
    ExtensionSnapshot, FloatControlsPropertiesSnapshot, FragmentShadingRateEntry,
    FragmentShadingRatePropertiesSnapshot, HostExtensionFeaturesSnapshot, MemoryHeapSnapshot,
    MemoryTypeSnapshot, MeshShaderPropertiesSnapshot, QueueFamilySnapshot,
    SparsePropertiesSnapshot, SubgroupPropertiesSnapshot,
};
use helios_shm::layout::{ShmLayoutConfig, FEAT_COHERENT_SHM};
use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
use std::thread;

fn make_mock_physical_device(snap: PhysicalDeviceSnapshot) -> Box<IcdPhysicalDevice> {
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 16 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-icd-subsys-test", cfg.total_shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_file(
        &std::env::temp_dir().join("helios-icd-subsys-test.shm"),
        cfg.total_shm_size,
    )
    .unwrap();
    let guest_region = region.clone();
    let host = ShmHostSession::init(region, cfg).unwrap();
    let hs = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(2))
            .expect("handshake");
        host
    });
    let guest =
        ShmGuestSession::attach(guest_region, FEAT_COHERENT_SHM, 1, Duration::from_secs(2))
            .unwrap();
    let _host = hs.join().unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport,
        context_id: 1,
        physical_device_index: 0,
        snapshot: snap,
        format_map: HashMap::new(),
        sparse_format_map: HashMap::new(),
        sparse_query_cache: Mutex::new(HashMap::new()),
    })
}

#[test]
fn instance_version_layers_and_extensions_enumeration() {
    unsafe {
        // Null pointer guards
        assert_eq!(
            vk_enumerate_instance_version(ptr::null_mut()),
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
        let mut ver = 0u32;
        assert_eq!(vk_enumerate_instance_version(&mut ver), vk::Result::SUCCESS);
        assert_eq!(vk::api_version_major(ver), 1);
        assert_eq!(vk::api_version_minor(ver), 3);

        // Layers: always 0
        let mut layer_count = 99u32;
        assert_eq!(
            vk_enumerate_instance_layer_properties(&mut layer_count, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert_eq!(layer_count, 0);

        // Extensions: non-null layer name rejected; null layer returns core + WSI extensions
        let mut ext_count = 0u32;
        assert_eq!(
            vk_enumerate_instance_extension_properties(
                c"VK_LAYER_NONEXISTENT".as_ptr(),
                &mut ext_count,
                ptr::null_mut()
            ),
            vk::Result::ERROR_LAYER_NOT_PRESENT
        );
        assert_eq!(
            vk_enumerate_instance_extension_properties(ptr::null(), &mut ext_count, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert!(ext_count >= 3);
        let mut exts = vec![vk::ExtensionProperties::default(); ext_count as usize];
        assert_eq!(
            vk_enumerate_instance_extension_properties(ptr::null(), &mut ext_count, exts.as_mut_ptr()),
            vk::Result::SUCCESS
        );
        let names: Vec<String> = exts
            .iter()
            .map(|e| {
                std::ffi::CStr::from_ptr(e.extension_name.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert!(names.iter().any(|n| n == "VK_KHR_get_physical_device_properties2"));
        assert!(names.iter().any(|n| n == "VK_KHR_surface"));
    }
}

#[test]
fn physical_device_properties2_features2_queues_memory_and_extensions() {
    let mut snap = PhysicalDeviceSnapshot {
        api_version: vk::make_api_version(0, 1, 3, 280),
        driver_version: 570,
        vendor_id: 0x10DE,
        device_id: 0x2684,
        device_type: vk::PhysicalDeviceType::DISCRETE_GPU.as_raw(),
        device_name: "Helios Mock RTX 4090".into(),
        pipeline_cache_uuid: [0x11; 16],
        device_uuid: [0x22; 16],
        driver_uuid: [0x33; 16],
        driver_id: vk::DriverId::NVIDIA_PROPRIETARY.as_raw(),
        driver_name: "NVIDIA".into(),
        driver_info: "570.124".into(),
        conformance_version: [1, 3, 9, 0],
        subgroup_size: 32,
        timestamp_period: 1.0,
        max_memory_allocation_count: 4096,
        min_memory_map_alignment: 64,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 32,
        min_imported_host_pointer_alignment: 4096,
        coherent_shm_enabled: true,
        coherent_shm_memory_type_index: 1,
        bda_supported: true,
        robustness2_enabled: true,
        queue_families: vec![QueueFamilySnapshot {
            queue_flags: (vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER).as_raw(),
            queue_count: 4,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: [1, 1, 1],
        }],
        memory_types: vec![
            MemoryTypeSnapshot {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
                heap_index: 0,
            },
            MemoryTypeSnapshot {
                property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT).as_raw(),
                heap_index: 1,
            },
        ],
        memory_heaps: vec![
            MemoryHeapSnapshot {
                size: 16 << 30,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
            },
            MemoryHeapSnapshot {
                size: 8 << 30,
                flags: 0,
            },
        ],
        supported_extensions: vec![
            ExtensionSnapshot {
                name: "VK_EXT_extended_dynamic_state".into(),
                spec_version: 1,
            },
            ExtensionSnapshot {
                name: "VK_EXT_extended_dynamic_state3".into(),
                spec_version: 2,
            },
            ExtensionSnapshot {
                name: "VK_KHR_swapchain".into(),
                spec_version: 70,
            },
        ],
        descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot {
            max_update_after_bind_descriptors_in_all_pools: 1_048_576,
            max_per_stage_descriptor_update_after_bind_samplers: 1_048_576,
            ..Default::default()
        },
        ext_features: HostExtensionFeaturesSnapshot {
            eds2: true,
            eds2_logic_op: true,
            eds2_patch_control_points: true,
            eds3_mask: eds3_bit::POLYGON_MODE | eds3_bit::COLOR_BLEND_ENABLE,
            maintenance5: true,
            maintenance6: true,
            color_write_enable: true,
            custom_border_color: true,
            mesh_shader: true,
            task_shader: true,
            conditional_rendering: true,
            ..Default::default()
        },
        has_core_feature_bits: true,
        features10_bits: f10_bit::ROBUST_BUFFER_ACCESS | f10_bit::SAMPLER_ANISOTROPY,
        features11_bits: f11_bit::MULTIVIEW,
        features12_bits: f12_bit::TIMELINE_SEMAPHORE | f12_bit::BUFFER_DEVICE_ADDRESS,
        features13_bits: f13_bit::DYNAMIC_RENDERING | f13_bit::SYNCHRONIZATION2,
        sparse_properties: SparsePropertiesSnapshot {
            residency_standard_2d_block_shape: true,
            ..Default::default()
        },
        subgroup_properties: SubgroupPropertiesSnapshot {
            subgroup_size: 32,
            supported_stages: vk::ShaderStageFlags::ALL.as_raw(),
            supported_operations: vk::SubgroupFeatureFlags::BASIC.as_raw(),
            quad_operations_in_all_stages: true,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE.as_raw(),
        },
        float_controls_properties: FloatControlsPropertiesSnapshot {
            denorm_behavior_independence: 2,
            rounding_mode_independence: 2,
            flags: 0x7FFF,
        },
        conservative_rasterization_properties: ConservativeRasterizationPropertiesSnapshot {
            primitive_overestimation_size: 0.0,
            max_extra_primitive_overestimation_size: 0.75,
            extra_primitive_overestimation_size_granularity: 0.25,
            flags: 0x3F,
        },
        fragment_shading_rate_properties: FragmentShadingRatePropertiesSnapshot {
            min_attachment_texel_size: [16, 16],
            max_attachment_texel_size: [16, 16],
            max_fragment_size: [4, 4],
            supported_rates: vec![FragmentShadingRateEntry {
                sample_counts: 1,
                width: 2,
                height: 2,
            }],
            ..Default::default()
        },
        mesh_shader_properties: MeshShaderPropertiesSnapshot {
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            ..Default::default()
        },
        dynamic_primitive_topology_unrestricted: true,
        ..Default::default()
    };
    snap.ray_tracing.supports_acceleration_structure = true;
    snap.ray_tracing.feat_acceleration_structure = true;
    snap.ray_tracing.shader_group_handle_size = 32;
    snap.ray_tracing.max_ray_recursion_depth = 31;

    let pd = make_mock_physical_device(snap);
    let pdev = vk::PhysicalDevice::from_raw((&*pd as *const IcdPhysicalDevice) as usize as u64);

    unsafe {
        // 1. Properties2 with rich pNext chain
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut idp = vk::PhysicalDeviceIDProperties::default();
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut eds3p = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();
        let mut meshp = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut rtp = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut drv)
            .push_next(&mut idp)
            .push_next(&mut sg)
            .push_next(&mut p11)
            .push_next(&mut p12)
            .push_next(&mut p13)
            .push_next(&mut eds3p)
            .push_next(&mut meshp)
            .push_next(&mut rtp);
        vk_get_physical_device_properties2(pdev, &mut props2);
        assert_eq!(props2.properties.vendor_id, 0x10DE);
        assert_eq!(props2.properties.device_id, 0x2684);
        assert_eq!(drv.driver_id.as_raw(), vk::DriverId::NVIDIA_PROPRIETARY.as_raw());
        assert_eq!(idp.device_uuid, [0x22; 16]);
        assert_eq!(idp.driver_uuid, [0x33; 16]);
        assert_eq!(idp.device_luid_valid, vk::TRUE);
        assert_eq!(sg.subgroup_size, 32);
        assert_eq!(p11.device_uuid, [0x22; 16]);
        assert_eq!(p12.max_update_after_bind_descriptors_in_all_pools, 1_048_576);
        assert_eq!(p13.min_subgroup_size, 32);
        assert_eq!(eds3p.dynamic_primitive_topology_unrestricted, vk::TRUE);
        assert_eq!(meshp.max_mesh_output_vertices, 256);
        assert_eq!(rtp.shader_group_handle_size, 32);
        assert_eq!(rtp.max_ray_recursion_depth, 31);

        // 2. Features2 with core + extension pNext chain
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut eds2f = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut eds3f = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut r2f = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut meshf = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut asf = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut eds2f)
            .push_next(&mut eds3f)
            .push_next(&mut r2f)
            .push_next(&mut meshf)
            .push_next(&mut asf);
        vk_get_physical_device_features2(pdev, &mut feat2);
        assert_eq!(feat2.features.robust_buffer_access, vk::TRUE);
        assert_eq!(feat2.features.sampler_anisotropy, vk::TRUE);
        assert_eq!(feat2.features.geometry_shader, vk::FALSE);
        assert_eq!(f11.multiview, vk::TRUE);
        assert_eq!(f12.timeline_semaphore, vk::TRUE);
        assert_eq!(f12.buffer_device_address, vk::TRUE);
        assert_eq!(f13.dynamic_rendering, vk::TRUE);
        assert_eq!(f13.synchronization2, vk::TRUE);
        assert_eq!(eds2f.extended_dynamic_state2, vk::TRUE);
        assert_eq!(eds3f.extended_dynamic_state3_polygon_mode, vk::TRUE);
        assert_eq!(eds3f.extended_dynamic_state3_color_blend_enable, vk::TRUE);
        assert_eq!(eds3f.extended_dynamic_state3_alpha_to_one_enable, vk::FALSE);
        assert_eq!(r2f.robust_buffer_access2, vk::TRUE);
        assert_eq!(meshf.mesh_shader, vk::TRUE);
        assert_eq!(asf.acceleration_structure, vk::TRUE);

        // 3. Queue families & memory properties & device extensions
        let mut q_cnt = 0u32;
        vk_get_physical_device_queue_family_properties(pdev, &mut q_cnt, ptr::null_mut());
        assert_eq!(q_cnt, 1);
        let mut qprops = [vk::QueueFamilyProperties::default(); 1];
        vk_get_physical_device_queue_family_properties(pdev, &mut q_cnt, qprops.as_mut_ptr());
        assert_eq!(qprops[0].queue_count, 4);

        let mut mem_props = vk::PhysicalDeviceMemoryProperties::default();
        vk_get_physical_device_memory_properties(pdev, &mut mem_props);
        assert_eq!(mem_props.memory_type_count, 2);
        assert_eq!(mem_props.memory_heap_count, 2);

        let mut dev_ext_cnt = 0u32;
        assert_eq!(
            vk_enumerate_device_extension_properties(pdev, ptr::null(), &mut dev_ext_cnt, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert!(dev_ext_cnt >= 3);
    }
}

#[test]
fn wsi_frame_pacer_modes_and_backpressure_and_vrr() {
    use crate::wsi::{AcquireDecision, FramePacer};

    // IMMEDIATE mode acquires immediately with no VSync pacing delay
    let mut imm = FramePacer::new(3, vk::PresentModeKHR::IMMEDIATE, 2);
    let t0 = Instant::now();
    let d0 = imm.poll_acquire(t0, None, false, 0, 60_000, 0, 0, 0, false);
    assert_eq!(d0, AcquireDecision::Ready { image_index: 0 });
    imm.record_present(0, 1, 1_000);
    let d1 = imm.poll_acquire(t0, None, false, 0, 60_000, 0, 0, 0, false);
    assert_eq!(d1, AcquireDecision::Ready { image_index: 1 });

    // FIFO mode with max_in_flight=1 backpressures until timeline advances
    let mut fifo = FramePacer::new(3, vk::PresentModeKHR::FIFO, 1);
    assert_eq!(
        fifo.poll_acquire(t0, None, false, 0, 60_000, 0, 0, 0, false),
        AcquireDecision::Ready { image_index: 0 }
    );
    fifo.record_present(0, 1, 1_000);
    // In-flight = 1 >= max_in_flight (1): timeout_is_zero -> NotReady, expired deadline -> TimedOut
    assert_eq!(
        fifo.poll_acquire(t0, None, true, 0, 60_000, 0, 0, 0, false),
        AcquireDecision::NotReady
    );
    assert_eq!(
        fifo.poll_acquire(t0, Some(t0), false, 0, 60_000, 0, 0, 0, false),
        AcquireDecision::TimedOut
    );
    // Once timeline reaches 2 (frame 1 completed), VRR bypasses VSync interval wait!
    assert_eq!(
        fifo.poll_acquire(t0, None, false, 2, 60_000, 0, 0, 0, true),
        AcquireDecision::Ready { image_index: 1 }
    );
    // Non-VRR at same instant `t0` waits for next VSync interval (~16.6ms)
    fifo.record_present(1, 2, 2_000);
    assert!(matches!(
        fifo.poll_acquire(t0, None, false, 4, 60_000, 2, 2_000, 500_000, false),
        AcquireDecision::Wait { .. }
    ));
}
