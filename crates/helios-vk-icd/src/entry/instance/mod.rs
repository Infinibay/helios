//! Instance lifecycle, physical device enumeration, and `vkGetPhysicalDeviceProperties*`.

mod props_core;
mod props_ext;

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
        pin_icd_module_on_windows();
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
    let sp = &snap.sparse_properties;
    props.sparse_properties = vk::PhysicalDeviceSparseProperties {
        residency_standard2_d_block_shape: vk::Bool32::from(sp.residency_standard_2d_block_shape),
        residency_standard2_d_multisample_block_shape: vk::Bool32::from(
            sp.residency_standard_2d_multisample_block_shape,
        ),
        residency_standard3_d_block_shape: vk::Bool32::from(sp.residency_standard_3d_block_shape),
        residency_aligned_mip_size: vk::Bool32::from(sp.residency_aligned_mip_size),
        residency_non_resident_strict: vk::Bool32::from(sp.residency_non_resident_strict),
    };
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
            props_core::fill_core_properties(pd, p2.p_next);
            props_ext::fill_extension_properties(pd, p2.p_next);
        }
    });
}
