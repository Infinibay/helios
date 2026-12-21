//! Physical device queue family, memory, format, sparse, external, tool, and extension queries.

use crate::*;

pub(crate) fn build_queue_family_props(
    snap: &PhysicalDeviceSnapshot,
) -> Vec<vk::QueueFamilyProperties> {
    if snap.queue_families.is_empty() {
        return vec![vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::GRAPHICS
                | vk::QueueFlags::COMPUTE
                | vk::QueueFlags::TRANSFER,
            queue_count: 1,
            timestamp_valid_bits: 64,
            min_image_transfer_granularity: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
        }];
    }
    snap.queue_families
        .iter()
        .map(|q| vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::from_raw(q.queue_flags),
            queue_count: q.queue_count.max(1),
            timestamp_valid_bits: q.timestamp_valid_bits,
            min_image_transfer_granularity: vk::Extent3D {
                width: q.min_image_transfer_granularity[0].max(1),
                height: q.min_image_transfer_granularity[1].max(1),
                depth: q.min_image_transfer_granularity[2].max(1),
            },
        })
        .collect()
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_queue_family_properties(
    physical_device: vk::PhysicalDevice,
    p_count: *mut u32,
    p_props: *mut vk::QueueFamilyProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let items = build_queue_family_props(&pd.snapshot);
        // SAFETY: Output pointers validated by `enumerate_slice`.
        let _ = unsafe { wsi::enumerate_slice(&items, p_count, p_props) };
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_queue_family_properties2(
    physical_device: vk::PhysicalDevice,
    p_count: *mut u32,
    p_props: *mut vk::QueueFamilyProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_count.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let items = build_queue_family_props(&pd.snapshot);
        if p_props.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = items.len() as u32;
            }
            return;
        }
        // SAFETY: Caller supplies array of `*p_count` entries.
        let cap = unsafe { *p_count } as usize;
        let n = cap.min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            unsafe {
                (*p_props.add(i)).queue_family_properties = *item;
            }
        }
        unsafe {
            *p_count = n as u32;
        }
    });
}

pub(crate) fn build_memory_properties(
    snap: &PhysicalDeviceSnapshot,
) -> vk::PhysicalDeviceMemoryProperties {
    let mut mp = vk::PhysicalDeviceMemoryProperties::default();
    let mt_n = snap.memory_types.len().min(mp.memory_types.len());
    mp.memory_type_count = mt_n as u32;
    for (i, mt) in snap.memory_types.iter().take(mt_n).enumerate() {
        mp.memory_types[i] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(mt.property_flags),
            heap_index: mt.heap_index,
        };
    }
    let mh_n = snap.memory_heaps.len().min(mp.memory_heaps.len());
    mp.memory_heap_count = mh_n as u32;
    for (i, mh) in snap.memory_heaps.iter().take(mh_n).enumerate() {
        mp.memory_heaps[i] = vk::MemoryHeap {
            size: mh.size,
            flags: vk::MemoryHeapFlags::from_raw(mh.flags),
        };
    }
    mp
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_memory_properties(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_memory_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        unsafe {
            *p_memory_properties = build_memory_properties(&pd.snapshot);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_memory_properties2(
    physical_device: vk::PhysicalDevice,
    p_memory_properties: *mut vk::PhysicalDeviceMemoryProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_memory_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let mp2 = unsafe { &mut *p_memory_properties };
        mp2.memory_properties = build_memory_properties(&pd.snapshot);

        // Spec 03 §1.2 (F13): Populate `VkPhysicalDeviceMemoryBudgetPropertiesEXT` from LIVE
        // `HostStatusBlock` CL1 VRAM telemetry (`vram_used_bytes` / `min(soft, hard)`).
        // SAFETY: Valid Vulkan `pNext` output chain.
        if let Some(budget) = unsafe {
            find_pnext_mut::<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>(
                mp2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            )
        } {
            let live = pd.transport.live_vram_budget();
            let heap_count = mp2.memory_properties.memory_heap_count as usize;
            for i in 0..heap_count {
                let heap = mp2.memory_properties.memory_heaps[i];
                let is_device_local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
                if is_device_local {
                    if let Some(b) = live {
                        let cap = match (b.soft_limit_bytes, b.hard_limit_bytes) {
                            (0, 0) => heap.size,
                            (s, 0) => s,
                            (0, h) => h,
                            (s, h) => s.min(h),
                        };
                        budget.heap_budget[i] = cap;
                        budget.heap_usage[i] = b.used_bytes;
                    } else {
                        budget.heap_budget[i] = heap.size;
                        budget.heap_usage[i] = 0;
                    }
                } else {
                    budget.heap_budget[i] = heap.size;
                    budget.heap_usage[i] = 0;
                }
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_format_properties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_format_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let fp = pd
            .format_map
            .get(&format.as_raw())
            .copied()
            .unwrap_or_default();
        unsafe {
            *p_format_properties = fp;
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_format_properties2(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    p_format_properties: *mut vk::FormatProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_format_properties.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let fp = pd
            .format_map
            .get(&format.as_raw())
            .copied()
            .unwrap_or_default();
        unsafe {
            let out = &mut *p_format_properties;
            out.format_properties = fp;
            if let Some(fp3) = find_pnext_mut::<vk::FormatProperties3<'_>>(
                out.p_next,
                vk::StructureType::FORMAT_PROPERTIES_3,
            ) {
                fp3.linear_tiling_features =
                    vk::FormatFeatureFlags2::from_raw(fp.linear_tiling_features.as_raw() as u64);
                fp3.optimal_tiling_features =
                    vk::FormatFeatureFlags2::from_raw(fp.optimal_tiling_features.as_raw() as u64);
                fp3.buffer_features =
                    vk::FormatFeatureFlags2::from_raw(fp.buffer_features.as_raw() as u64);
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_image_format_properties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    image_type: vk::ImageType,
    tiling: vk::ImageTiling,
    usage: vk::ImageUsageFlags,
    _flags: vk::ImageCreateFlags,
    p_props: *mut vk::ImageFormatProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FORMAT_NOT_SUPPORTED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_props.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        if !pd.format_map.is_empty() {
            let Some(fp) = pd.format_map.get(&format.as_raw()) else {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            };
            let feats = match tiling {
                vk::ImageTiling::LINEAR => fp.linear_tiling_features,
                vk::ImageTiling::OPTIMAL => fp.optimal_tiling_features,
                _ => return vk::Result::ERROR_FORMAT_NOT_SUPPORTED,
            };
            if feats.is_empty() {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            }
            let mut required = vk::FormatFeatureFlags::empty();
            if usage.contains(vk::ImageUsageFlags::SAMPLED) {
                required |= vk::FormatFeatureFlags::SAMPLED_IMAGE;
            }
            if usage.contains(vk::ImageUsageFlags::STORAGE) {
                required |= vk::FormatFeatureFlags::STORAGE_IMAGE;
            }
            if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
                required |= vk::FormatFeatureFlags::COLOR_ATTACHMENT;
            }
            if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
                required |= vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
            }
            if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
                required |= vk::FormatFeatureFlags::TRANSFER_SRC;
            }
            if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
                required |= vk::FormatFeatureFlags::TRANSFER_DST;
            }
            if !feats.contains(required) {
                return vk::Result::ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        let max_extent = match image_type {
            vk::ImageType::TYPE_1D => vk::Extent3D {
                width: 16384,
                height: 1,
                depth: 1,
            },
            vk::ImageType::TYPE_3D => vk::Extent3D {
                width: 2048,
                height: 2048,
                depth: 2048,
            },
            _ => vk::Extent3D {
                width: 16384,
                height: 16384,
                depth: 1,
            },
        };
        let is_compressed = matches!(
            format.as_raw(),
            131..=184 | 1000066000..=1000066013
        );
        let sample_counts = if tiling == vk::ImageTiling::LINEAR
            || image_type != vk::ImageType::TYPE_2D
            || is_compressed
        {
            vk::SampleCountFlags::TYPE_1
        } else {
            let base = vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4
                | vk::SampleCountFlags::TYPE_8;
            let limits = fill_physical_device_properties(&pd.snapshot).limits;
            let host_samples = if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
                && !limits.framebuffer_depth_sample_counts.is_empty()
            {
                limits.framebuffer_depth_sample_counts
            } else {
                limits.framebuffer_color_sample_counts
            };
            if host_samples.is_empty() {
                base
            } else {
                (base & host_samples) | vk::SampleCountFlags::TYPE_1
            }
        };
        let max_array_layers = if image_type == vk::ImageType::TYPE_3D {
            1
        } else {
            2048
        };
        // SAFETY: `p_props` checked non-null above.
        unsafe {
            *p_props = vk::ImageFormatProperties {
                max_extent,
                max_mip_levels: 15,
                max_array_layers,
                sample_counts,
                max_resource_size: u32::MAX as u64,
            };
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_image_format_properties2(
    physical_device: vk::PhysicalDevice,
    p_info: *const vk::PhysicalDeviceImageFormatInfo2<'_>,
    p_props: *mut vk::ImageFormatProperties2<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_FORMAT_NOT_SUPPORTED, || {
        if p_info.is_null() || p_props.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Both pointers checked non-null above.
        let info = unsafe { &*p_info };
        let out = unsafe { &mut (*p_props).image_format_properties };
        unsafe {
            vk_get_physical_device_image_format_properties(
                physical_device,
                info.format,
                info.ty,
                info.tiling,
                info.usage,
                info.flags,
                out,
            )
        }
    })
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties(
    _physical_device: vk::PhysicalDevice,
    _format: vk::Format,
    _ty: vk::ImageType,
    _samples: vk::SampleCountFlags,
    _usage: vk::ImageUsageFlags,
    _tiling: vk::ImageTiling,
    p_count: *mut u32,
    _p_props: *mut vk::SparseImageFormatProperties,
) {
    ffi_guard((), || {
        if !p_count.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties2(
    _physical_device: vk::PhysicalDevice,
    _p_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_count: *mut u32,
    _p_props: *mut vk::SparseImageFormatProperties2<'_>,
) {
    ffi_guard((), || {
        if !p_count.is_null() {
            // SAFETY: `p_count` checked non-null above.
            unsafe {
                *p_count = 0;
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_external_buffer_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_buffer_info: *const vk::PhysicalDeviceExternalBufferInfo<'_>,
    p_external_buffer_properties: *mut vk::ExternalBufferProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_buffer_properties.is_null() {
            // SAFETY: `p_external_buffer_properties` checked non-null above.
            unsafe {
                (*p_external_buffer_properties).external_memory_properties =
                    vk::ExternalMemoryProperties::default();
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_external_semaphore_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_semaphore_info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    p_external_semaphore_properties: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_semaphore_properties.is_null() {
            // SAFETY: `p_external_semaphore_properties` checked non-null above.
            unsafe {
                let p = &mut *p_external_semaphore_properties;
                p.export_from_imported_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
                p.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
                p.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_external_fence_properties(
    _physical_device: vk::PhysicalDevice,
    _p_external_fence_info: *const vk::PhysicalDeviceExternalFenceInfo<'_>,
    p_external_fence_properties: *mut vk::ExternalFenceProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_fence_properties.is_null() {
            // SAFETY: `p_external_fence_properties` checked non-null above.
            unsafe {
                let p = &mut *p_external_fence_properties;
                p.export_from_imported_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
                p.compatible_handle_types = vk::ExternalFenceHandleTypeFlags::empty();
                p.external_fence_features = vk::ExternalFenceFeatureFlags::empty();
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_tool_properties(
    _physical_device: vk::PhysicalDevice,
    p_tool_count: *mut u32,
    _p_tool_properties: *mut vk::PhysicalDeviceToolProperties<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if p_tool_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_tool_count` checked non-null above.
        unsafe {
            *p_tool_count = 0;
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_enumerate_device_layer_properties(
    _physical_device: vk::PhysicalDevice,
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

pub(crate) unsafe extern "system" fn vk_enumerate_device_extension_properties(
    physical_device: vk::PhysicalDevice,
    p_layer_name: *const c_char,
    p_property_count: *mut u32,
    p_properties: *mut vk::ExtensionProperties,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        if !p_layer_name.is_null() {
            return vk::Result::ERROR_LAYER_NOT_PRESENT;
        }
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let mut exts = Vec::with_capacity(
            pd.snapshot.supported_extensions.len() + wsi::DEVICE_EXTENSIONS.len(),
        );
        let mut seen = std::collections::HashSet::new();
        for ext in &pd.snapshot.supported_extensions {
            if seen.insert(ext.name.clone()) {
                let mut ep = vk::ExtensionProperties::default();
                write_vk_cstr(&mut ep.extension_name, &ext.name);
                ep.spec_version = ext.spec_version;
                exts.push(ep);
            }
        }
        for &(name, spec_ver) in wsi::DEVICE_EXTENSIONS {
            if seen.insert(name.to_owned()) {
                let mut ep = vk::ExtensionProperties::default();
                write_vk_cstr(&mut ep.extension_name, name);
                ep.spec_version = spec_ver;
                exts.push(ep);
            }
        }
        // `VK_KHR_descriptor_update_template` is required by Mesa 25.2.x Zink (all 4
        // entrypoints are implemented client-side in `vk13.rs`).
        if pd.snapshot.api_version >= vk::API_VERSION_1_1
            && seen.insert("VK_KHR_descriptor_update_template".to_owned())
        {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, "VK_KHR_descriptor_update_template");
            ep.spec_version = 1;
            exts.push(ep);
        }
        // `VK_KHR_maintenance5` is required by Mesa 26.3+ Zink; advertise it if the host
        // supports Vulkan 1.3+ (the ICD emulates inline `VkShaderModuleCreateInfo`,
        // `vkCmdBindIndexBuffer2KHR`, `vkGetRenderingAreaGranularityKHR`, and
        // `vkGetDeviceImageSubresourceLayoutKHR`).
        if pd.snapshot.api_version >= vk::API_VERSION_1_3
            && seen.insert("VK_KHR_maintenance5".to_owned())
        {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, "VK_KHR_maintenance5");
            ep.spec_version = 1;
            exts.push(ep);
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&exts, p_property_count, p_properties) }
    })
}
