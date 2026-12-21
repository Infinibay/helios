//! Instance lifecycle, physical device enumeration, and `vkGetPhysicalDeviceProperties*`.

use crate::*;

// ---------------------------------------------------------------------------
// Instance & Physical Device Entrypoints
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_enumerate_instance_version(
    p_api_version: *mut u32,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_api_version.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_api_version` checked non-null above.
        unsafe {
            *p_api_version = vk::make_api_version(0, 1, 3, 296);
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_enumerate_instance_layer_properties(
    p_property_count: *mut u32,
    _p_properties: *mut vk::LayerProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_property_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_property_count` checked non-null above.
        unsafe {
            *p_property_count = 0;
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_enumerate_instance_extension_properties(
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_layer_name.is_null() {
            return vk::Result::ERROR_LAYER_NOT_PRESENT;
        }
        let mut exts = Vec::with_capacity(wsi::INSTANCE_EXTENSIONS.len() + 3);
        for &(name, spec_ver) in wsi::INSTANCE_EXTENSIONS {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, name);
            ep.spec_version = spec_ver;
            exts.push(ep);
        }
        for &(name, spec_ver) in &[
            ("VK_KHR_get_physical_device_properties2", 2u32),
            ("VK_KHR_external_memory_capabilities", 1u32),
            ("VK_KHR_external_semaphore_capabilities", 1u32),
        ] {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, name);
            ep.spec_version = spec_ver;
            exts.push(ep);
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&exts, p_property_count, p_properties) }
    })
}

pub(crate) unsafe extern "system" fn vk_create_instance(
    p_create_info: *const vk::InstanceCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_instance: *mut vk::Instance,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_create_info.is_null() || p_instance.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let (app_name, api_version) = if !ci.p_application_info.is_null() {
            // SAFETY: Non-null `p_application_info`.
            let ai = unsafe { &*ci.p_application_info };
            let name = unsafe { cstr_to_string(ai.p_application_name, "helios-app") };
            let ver = if ai.api_version == 0 {
                vk::API_VERSION_1_3
            } else {
                ai.api_version
            };
            (name, ver)
        } else {
            ("helios-app".to_owned(), vk::API_VERSION_1_3)
        };

        let Ok(transport) = TransportClient::connect_shared() else {
            log::debug!("helios-vk-icd: failed to connect to Helios host");
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        };
        match create_instance_with_transport(transport, &app_name, api_version) {
            Ok(inst) => {
                // SAFETY: `p_instance` checked non-null above.
                unsafe {
                    *p_instance = inst;
                }
                vk::Result::SUCCESS
            }
            Err(res) => res,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_instance(
    instance: vk::Instance,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        let raw = instance.as_raw() as usize as *mut IcdInstance;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` was allocated via `Box::into_raw` in `create_instance_with_transport`.
        let inst = unsafe { Box::from_raw(raw) };
        let _ =
            inst.transport
                .send_async_on_queue(0, OP_CTRL_DESTROY_CONTEXT, 0, inst.context_id, &[]);
        drop(inst);
    });
}

pub(crate) unsafe extern "system" fn vk_enumerate_physical_devices(
    instance: vk::Instance,
    p_physical_device_count: *mut u32,
    p_physical_devices: *mut vk::PhysicalDevice,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = instance.as_raw() as usize as *const IcdInstance;
        if raw.is_null() || p_physical_device_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdInstance`.
        let inst = unsafe { &*raw };
        let devs = inst.physical_devices.lock();
        let handles: Vec<vk::PhysicalDevice> = devs
            .iter()
            .map(|pd| {
                vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64)
            })
            .collect();
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&handles, p_physical_device_count, p_physical_devices) }
    })
}

pub(crate) unsafe extern "system" fn vk_enumerate_physical_device_groups(
    instance: vk::Instance,
    p_group_count: *mut u32,
    p_group_properties: *mut vk::PhysicalDeviceGroupProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = instance.as_raw() as usize as *const IcdInstance;
        if raw.is_null() || p_group_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdInstance`.
        let inst = unsafe { &*raw };
        let devs = inst.physical_devices.lock();
        if p_group_properties.is_null() {
            // SAFETY: `p_group_count` checked non-null above.
            unsafe {
                *p_group_count = devs.len() as u32;
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies array of `*p_group_count` entries.
        let cap = unsafe { *p_group_count } as usize;
        let n = cap.min(devs.len());
        for (i, pd) in devs.iter().take(n).enumerate() {
            let mut g = vk::PhysicalDeviceGroupProperties {
                physical_device_count: 1,
                subset_allocation: vk::FALSE,
                ..Default::default()
            };
            g.physical_devices[0] =
                vk::PhysicalDevice::from_raw((&**pd as *const IcdPhysicalDevice) as usize as u64);
            unsafe {
                *p_group_properties.add(i) = g;
            }
        }
        unsafe {
            *p_group_count = n as u32;
        }
        if n < devs.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

pub(crate) fn fill_physical_device_properties(
    snap: &PhysicalDeviceSnapshot,
) -> vk::PhysicalDeviceProperties {
    let mut props = vk::PhysicalDeviceProperties {
        api_version: snap.api_version.max(vk::API_VERSION_1_3),
        driver_version: snap.driver_version,
        vendor_id: snap.vendor_id,
        device_id: snap.device_id,
        device_type: vk::PhysicalDeviceType::from_raw(snap.device_type),
        pipeline_cache_uuid: snap.pipeline_cache_uuid,
        ..Default::default()
    };
    write_vk_cstr(&mut props.device_name, &snap.device_name);

    let copied_raw_limits = if cfg!(target_pointer_width = "64")
        && snap.raw_limits_bytes.len() == core::mem::size_of::<vk::PhysicalDeviceLimits>()
    {
        // SAFETY: Both host and guest are 64-bit little-endian with identical `VkPhysicalDeviceLimits` size.
        unsafe {
            ptr::copy_nonoverlapping(
                snap.raw_limits_bytes.as_ptr(),
                (&mut props.limits as *mut vk::PhysicalDeviceLimits).cast::<u8>(),
                snap.raw_limits_bytes.len(),
            );
        }
        true
    } else if cfg!(target_pointer_width = "32") && snap.raw_limits_bytes.len() == 504 {
        // WOW64 / 32-bit guest decoding 64-bit host `VkPhysicalDeviceLimits`:
        // `min_memory_map_alignment` is `size_t` (8 bytes on host, 4 bytes on 32-bit guest).
        let prefix_len = core::mem::offset_of!(vk::PhysicalDeviceLimits, min_memory_map_alignment);
        let host_map_off = (prefix_len + 7) & !7;
        let host_next_off = host_map_off + 8;
        let dst_next_off =
            core::mem::offset_of!(vk::PhysicalDeviceLimits, min_texel_buffer_offset_alignment);
        let dst_total = core::mem::size_of::<vk::PhysicalDeviceLimits>();
        if snap.raw_limits_bytes.len() - host_next_off == dst_total - dst_next_off {
            let dst = (&mut props.limits as *mut vk::PhysicalDeviceLimits).cast::<u8>();
            // SAFETY: Prefix and suffix lengths match exact field offsets on both ABIs.
            unsafe {
                ptr::copy_nonoverlapping(snap.raw_limits_bytes.as_ptr(), dst, prefix_len);
                let host_map_align = u64::from_le_bytes(
                    snap.raw_limits_bytes[host_map_off..host_map_off + 8]
                        .try_into()
                        .unwrap_or([0; 8]),
                );
                props.limits.min_memory_map_alignment =
                    host_map_align.min(usize::MAX as u64) as usize;
                ptr::copy_nonoverlapping(
                    snap.raw_limits_bytes.as_ptr().add(host_next_off),
                    dst.add(dst_next_off),
                    dst_total - dst_next_off,
                );
            }
            true
        } else {
            false
        }
    } else {
        false
    };
    if !copied_raw_limits {
        props.limits.max_image_dimension1_d = 16384;
        props.limits.max_image_dimension2_d = 16384;
        props.limits.max_image_dimension3_d = 2048;
        props.limits.max_image_dimension_cube = 16384;
        props.limits.max_memory_allocation_count = snap.max_memory_allocation_count.max(4096);
        props.limits.min_memory_map_alignment = (snap.min_memory_map_alignment.max(64)) as usize;
        props.limits.min_uniform_buffer_offset_alignment =
            snap.min_uniform_buffer_offset_alignment.max(256);
        props.limits.min_storage_buffer_offset_alignment =
            snap.min_storage_buffer_offset_alignment.max(16);
        props.limits.timestamp_period = if snap.timestamp_period > 0.0 {
            snap.timestamp_period
        } else {
            1.0
        };
        props.limits.timestamp_compute_and_graphics = vk::TRUE;
        props.limits.max_compute_work_group_count = [65535, 65535, 65535];
        props.limits.max_compute_work_group_invocations = 1024;
        props.limits.max_compute_work_group_size = [1024, 1024, 64];
        props.limits.max_bound_descriptor_sets = 8;
        props.limits.max_push_constants_size = 256;
    }
    props
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_properties(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        unsafe {
            *p_properties = fill_physical_device_properties(&pd.snapshot);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_properties2(
    physical_device: vk::PhysicalDevice,
    p_properties: *mut vk::PhysicalDeviceProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let p2 = unsafe { &mut *p_properties };
        p2.properties = fill_physical_device_properties(&pd.snapshot);

        // SAFETY: Valid Vulkan `pNext` output chain.
        unsafe {
            if let Some(drv) = find_pnext_mut::<vk::PhysicalDeviceDriverProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            ) {
                drv.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
                write_vk_cstr(&mut drv.driver_name, &pd.snapshot.driver_name);
                write_vk_cstr(&mut drv.driver_info, &pd.snapshot.driver_info);
                drv.conformance_version = vk::ConformanceVersion {
                    major: pd.snapshot.conformance_version[0],
                    minor: pd.snapshot.conformance_version[1],
                    subminor: pd.snapshot.conformance_version[2],
                    patch: pd.snapshot.conformance_version[3],
                };
            }
            if let Some(id_props) = find_pnext_mut::<vk::PhysicalDeviceIDProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES,
            ) {
                id_props.device_uuid = pd.snapshot.device_uuid;
                id_props.driver_uuid = pd.snapshot.pipeline_cache_uuid;
                id_props
                    .device_luid
                    .copy_from_slice(&pd.snapshot.device_uuid[..8]);
                id_props.device_luid_valid = vk::TRUE;
                id_props.device_node_mask = 1;
            }
            if let Some(sg) = find_pnext_mut::<vk::PhysicalDeviceSubgroupProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            ) {
                sg.subgroup_size = pd.snapshot.subgroup_size.max(32);
                sg.supported_stages = vk::ShaderStageFlags::ALL;
                sg.supported_operations = vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::BALLOT
                    | vk::SubgroupFeatureFlags::SHUFFLE;
            }
            if let Some(host_ext) =
                find_pnext_mut::<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
                )
            {
                host_ext.min_imported_host_pointer_alignment =
                    pd.snapshot.min_imported_host_pointer_alignment.max(4096);
            }
            if let Some(p11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
            ) {
                p11.device_uuid = pd.snapshot.device_uuid;
                p11.driver_uuid = pd.snapshot.pipeline_cache_uuid;
                p11.device_luid
                    .copy_from_slice(&pd.snapshot.device_uuid[..8]);
                p11.device_luid_valid = vk::TRUE;
                p11.device_node_mask = 1;
                p11.subgroup_size = pd.snapshot.subgroup_size.max(32);
                p11.subgroup_supported_stages = vk::ShaderStageFlags::ALL;
                p11.subgroup_supported_operations = vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::BALLOT
                    | vk::SubgroupFeatureFlags::SHUFFLE
                    | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
                    | vk::SubgroupFeatureFlags::CLUSTERED
                    | vk::SubgroupFeatureFlags::QUAD;
                p11.subgroup_quad_operations_in_all_stages = vk::TRUE;
                p11.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
                p11.max_multiview_view_count = 32;
                p11.max_multiview_instance_index = i32::MAX as u32;
                p11.max_per_set_descriptors = 1024;
                p11.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
            }
            if let Some(p12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
            ) {
                p12.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
                write_vk_cstr(&mut p12.driver_name, &pd.snapshot.driver_name);
                write_vk_cstr(&mut p12.driver_info, &pd.snapshot.driver_info);
                p12.conformance_version = vk::ConformanceVersion {
                    major: pd.snapshot.conformance_version[0],
                    minor: pd.snapshot.conformance_version[1],
                    subminor: pd.snapshot.conformance_version[2],
                    patch: pd.snapshot.conformance_version[3],
                };
                p12.denorm_behavior_independence = vk::ShaderFloatControlsIndependence::ALL;
                p12.rounding_mode_independence = vk::ShaderFloatControlsIndependence::ALL;
                let dil = pd.snapshot.descriptor_indexing_limits;
                let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
                p12.max_update_after_bind_descriptors_in_all_pools = nz(
                    dil.max_update_after_bind_descriptors_in_all_pools,
                    1_048_576,
                );
                p12.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
                p12.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
                p12.robust_buffer_access_update_after_bind = vk::TRUE;
                p12.quad_divergent_implicit_lod = vk::TRUE;
                p12.max_per_stage_descriptor_update_after_bind_samplers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_samplers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_images,
                    500_000,
                );
                p12.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                    dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                    500_000,
                );
                p12.max_per_stage_update_after_bind_resources =
                    nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
                p12.max_descriptor_set_update_after_bind_samplers =
                    nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
                p12.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    15,
                );
                p12.max_descriptor_set_update_after_bind_storage_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                    16,
                );
                p12.max_descriptor_set_update_after_bind_sampled_images = nz(
                    dil.max_descriptor_set_update_after_bind_sampled_images,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_storage_images = nz(
                    dil.max_descriptor_set_update_after_bind_storage_images,
                    500_000,
                );
                p12.max_descriptor_set_update_after_bind_input_attachments = nz(
                    dil.max_descriptor_set_update_after_bind_input_attachments,
                    500_000,
                );
                p12.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::AVERAGE
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                p12.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                p12.independent_resolve_none = vk::TRUE;
                p12.independent_resolve = vk::TRUE;
                p12.filter_minmax_single_component_formats = vk::TRUE;
                p12.filter_minmax_image_component_mapping = vk::TRUE;
                p12.max_timeline_semaphore_value_difference = i64::MAX as u64;
                p12.framebuffer_integer_color_sample_counts =
                    vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
            }
            if let Some(p13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
            ) {
                p13.min_subgroup_size = pd.snapshot.subgroup_size.max(32);
                p13.max_subgroup_size = pd.snapshot.subgroup_size.max(32);
                p13.max_compute_workgroup_subgroups = 32;
                p13.required_subgroup_size_stages = vk::ShaderStageFlags::ALL;
                p13.max_inline_uniform_block_size = 256;
                p13.max_per_stage_descriptor_inline_uniform_blocks = 32;
                p13.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
                p13.max_descriptor_set_inline_uniform_blocks = 32;
                p13.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
                p13.max_inline_uniform_total_size = 3584;
                p13.storage_texel_buffer_offset_alignment_bytes = 16;
                p13.storage_texel_buffer_offset_single_texel_alignment = vk::TRUE;
                p13.uniform_texel_buffer_offset_alignment_bytes = 16;
                p13.uniform_texel_buffer_offset_single_texel_alignment = vk::TRUE;
                p13.max_buffer_size = u32::MAX as u64;
            }
            if let Some(m3) = find_pnext_mut::<vk::PhysicalDeviceMaintenance3Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
            ) {
                m3.max_per_set_descriptors = 1024;
                m3.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
            }
            if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Properties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
            ) {
                m4.max_buffer_size = u32::MAX as u64;
            }
            if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES,
            ) {
                mv.max_multiview_view_count = 32;
                mv.max_multiview_instance_index = i32::MAX as u32;
            }
            if let Some(dsr) = find_pnext_mut::<vk::PhysicalDeviceDepthStencilResolveProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES,
            ) {
                dsr.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::AVERAGE
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                dsr.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                    | vk::ResolveModeFlags::MIN
                    | vk::ResolveModeFlags::MAX;
                dsr.independent_resolve_none = vk::TRUE;
                dsr.independent_resolve = vk::TRUE;
            }
            if let Some(tl) = find_pnext_mut::<vk::PhysicalDeviceTimelineSemaphoreProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES,
            ) {
                tl.max_timeline_semaphore_value_difference = i64::MAX as u64;
            }
            if let Some(di) = find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES,
            ) {
                let dil = pd.snapshot.descriptor_indexing_limits;
                let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
                di.max_update_after_bind_descriptors_in_all_pools = nz(
                    dil.max_update_after_bind_descriptors_in_all_pools,
                    1_048_576,
                );
                di.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
                di.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
                di.robust_buffer_access_update_after_bind = vk::TRUE;
                di.quad_divergent_implicit_lod = vk::TRUE;
                di.max_per_stage_descriptor_update_after_bind_samplers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_samplers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                    dil.max_per_stage_descriptor_update_after_bind_storage_images,
                    500_000,
                );
                di.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                    dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                    500_000,
                );
                di.max_per_stage_update_after_bind_resources =
                    nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
                di.max_descriptor_set_update_after_bind_samplers =
                    nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
                di.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                    15,
                );
                di.max_descriptor_set_update_after_bind_storage_buffers = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                    dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                    16,
                );
                di.max_descriptor_set_update_after_bind_sampled_images = nz(
                    dil.max_descriptor_set_update_after_bind_sampled_images,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_storage_images = nz(
                    dil.max_descriptor_set_update_after_bind_storage_images,
                    500_000,
                );
                di.max_descriptor_set_update_after_bind_input_attachments = nz(
                    dil.max_descriptor_set_update_after_bind_input_attachments,
                    500_000,
                );
            }
            if let Some(iub) = find_pnext_mut::<vk::PhysicalDeviceInlineUniformBlockProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES,
            ) {
                iub.max_inline_uniform_block_size = 256;
                iub.max_per_stage_descriptor_inline_uniform_blocks = 32;
                iub.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
                iub.max_descriptor_set_inline_uniform_blocks = 32;
                iub.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
            }
            if let Some(ssc) = find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
            ) {
                ssc.min_subgroup_size = pd.snapshot.subgroup_size.max(32);
                ssc.max_subgroup_size = pd.snapshot.subgroup_size.max(32);
                ssc.max_compute_workgroup_subgroups = 32;
                ssc.required_subgroup_size_stages = vk::ShaderStageFlags::ALL;
            }
            if let Some(pc) = find_pnext_mut::<vk::PhysicalDevicePointClippingProperties<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES,
            ) {
                pc.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
            }
            if let Some(vad) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT,
                )
            {
                vad.max_vertex_attrib_divisor = u32::MAX;
            }
            if let Some(vad_khr) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR,
                )
            {
                vad_khr.max_vertex_attrib_divisor = u32::MAX;
                vad_khr.supports_non_zero_first_instance = vk::TRUE;
            }
            if let Some(cbc) = find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorPropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT,
            ) {
                let has_cbc = pd
                    .snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == "VK_EXT_custom_border_color");
                cbc.max_custom_border_color_samplers = if has_cbc { 4096 } else { 0 };
            }
            if let Some(pv) = find_pnext_mut::<vk::PhysicalDeviceProvokingVertexPropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT,
            ) {
                pv.provoking_vertex_mode_per_pipeline = vk::TRUE;
                pv.transform_feedback_preserves_triangle_fan_provoking_vertex = vk::FALSE;
            }
            if let Some(lr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT,
            ) {
                lr.line_sub_pixel_precision_bits = 8;
            }
            if let Some(lr_khr) =
                find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesKHR<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR,
                )
            {
                lr_khr.line_sub_pixel_precision_bits = 8;
            }
            if let Some(m6p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6PropertiesKHR<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR,
            ) {
                m6p.block_texel_view_compatible_multiple_layers = vk::TRUE;
                m6p.max_combined_image_sampler_descriptor_count = 1;
                m6p.fragment_shading_rate_clamp_combiner_inputs = vk::FALSE;
            }
            if let Some(tf) = find_pnext_mut::<vk::PhysicalDeviceTransformFeedbackPropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT,
            ) {
                let has_tf = pd
                    .snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == "VK_EXT_transform_feedback");
                if has_tf {
                    tf.max_transform_feedback_streams = 4;
                    tf.max_transform_feedback_buffers = 4;
                    tf.max_transform_feedback_buffer_size = u32::MAX as u64;
                    tf.max_transform_feedback_stream_data_size = 2048;
                    tf.max_transform_feedback_buffer_data_size = 512;
                    tf.max_transform_feedback_buffer_data_stride = 2048;
                    tf.transform_feedback_queries = vk::TRUE;
                    tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                    tf.transform_feedback_rasterization_stream_select = vk::TRUE;
                    tf.transform_feedback_draw = vk::TRUE;
                } else {
                    tf.max_transform_feedback_streams = 0;
                    tf.max_transform_feedback_buffers = 0;
                    tf.max_transform_feedback_buffer_size = 0;
                    tf.max_transform_feedback_stream_data_size = 0;
                    tf.max_transform_feedback_buffer_data_size = 0;
                    tf.max_transform_feedback_buffer_data_stride = 0;
                    tf.transform_feedback_queries = vk::FALSE;
                    tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                    tf.transform_feedback_rasterization_stream_select = vk::FALSE;
                    tf.transform_feedback_draw = vk::FALSE;
                }
            }
            if let Some(eds3) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
                )
            {
                eds3.dynamic_primitive_topology_unrestricted = vk::TRUE;
            }
            if let Some(pd_push) = find_pnext_mut::<vk::PhysicalDevicePushDescriptorPropertiesKHR<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
            ) {
                pd_push.max_push_descriptors = 32;
            }
            if let Some(r2p) = find_pnext_mut::<vk::PhysicalDeviceRobustness2PropertiesEXT<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT,
            ) {
                r2p.robust_storage_buffer_access_size_alignment = 1;
                r2p.robust_uniform_buffer_access_size_alignment = 256;
            }
            if let Some(gplp) =
                find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT<'_>>(
                    p2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT,
                )
            {
                gplp.graphics_pipeline_library_fast_linking = vk::FALSE;
                gplp.graphics_pipeline_library_independent_interpolation_decoration = vk::FALSE;
            }
            if let Some(m5p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5PropertiesKHR<'_>>(
                p2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR,
            ) {
                m5p.early_fragment_multisample_coverage_after_sample_counting = vk::TRUE;
                m5p.early_fragment_sample_mask_test_before_sample_counting = vk::TRUE;
                m5p.depth_stencil_swizzle_one_support = vk::TRUE;
                m5p.polygon_mode_point_size = vk::TRUE;
                m5p.non_strict_single_pixel_wide_lines_use_parallelogram = vk::FALSE;
                m5p.non_strict_wide_lines_use_parallelogram = vk::FALSE;
            }
        }
    });
}
