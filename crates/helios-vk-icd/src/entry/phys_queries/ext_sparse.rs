//! Sparse image format, fragment shading rate, calibrated time domain, external handle, and extension queries.

use crate::*;

#[inline]
fn is_preprobed_format(pd: &IcdPhysicalDevice, fmt: i32) -> bool {
    (1..=184).contains(&fmt)
        || ((fmt == 1_000_340_000 || fmt == 1_000_340_001)
            && (pd.snapshot.ext_features.format_a4r4g4b4
                || pd.snapshot.ext_features.format_a4b4g4r4))
}

#[inline]
fn optimal_format_supports_usage(optimal_features: u64, usage: vk::ImageUsageFlags) -> bool {
    let feats = vk::FormatFeatureFlags2::from_raw(optimal_features);
    if feats.is_empty() {
        return false;
    }
    let mut required = vk::FormatFeatureFlags2::empty();
    if usage.contains(vk::ImageUsageFlags::SAMPLED) {
        required |= vk::FormatFeatureFlags2::SAMPLED_IMAGE;
    }
    if usage.contains(vk::ImageUsageFlags::STORAGE) {
        required |= vk::FormatFeatureFlags2::STORAGE_IMAGE;
    }
    if usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        required |= vk::FormatFeatureFlags2::COLOR_ATTACHMENT;
    }
    if usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) {
        required |= vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT;
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_SRC) {
        required |= vk::FormatFeatureFlags2::TRANSFER_SRC;
    }
    if usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        required |= vk::FormatFeatureFlags2::TRANSFER_DST;
    }
    if usage.contains(vk::ImageUsageFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR) {
        required |= vk::FormatFeatureFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
    }
    if !feats.contains(required) {
        return false;
    }
    if usage.contains(vk::ImageUsageFlags::INPUT_ATTACHMENT)
        && !feats.intersects(
            vk::FormatFeatureFlags2::COLOR_ATTACHMENT
                | vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT,
        )
    {
        return false;
    }
    true
}

fn query_sparse_image_format_props(
    pd: &IcdPhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    tiling: vk::ImageTiling,
) -> Vec<vk::SparseImageFormatProperties> {
    // 1. Spec fast-reject (0 RPC): sparse residency requires OPTIMAL tiling, 2D/3D, non-zero
    //    usage, single power-of-two sample bit, and matching host sparse residency feature bits.
    let sample_bits = samples.as_raw();
    if tiling != vk::ImageTiling::OPTIMAL
        || ty == vk::ImageType::TYPE_1D
        || usage.is_empty()
        || !sample_bits.is_power_of_two()
    {
        return Vec::new();
    }
    if pd.snapshot.has_core_feature_bits {
        let f10 = pd.snapshot.features10_bits;
        if (f10 & f10_bit::SPARSE_BINDING) == 0 {
            return Vec::new();
        }
        let residency_ok = match (ty, samples) {
            (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_IMAGE2D) != 0
            }
            (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_2) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_2_SAMPLES) != 0
            }
            (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_4) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_4_SAMPLES) != 0
            }
            (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_8) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_8_SAMPLES) != 0
            }
            (vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_16) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_16_SAMPLES) != 0
            }
            (vk::ImageType::TYPE_3D, vk::SampleCountFlags::TYPE_1) => {
                (f10 & f10_bit::SPARSE_RESIDENCY_IMAGE3D) != 0
            }
            _ => false,
        };
        if !residency_ok {
            return Vec::new();
        }
    }

    let fmt_raw = format.as_raw();
    let in_preprobed_domain = is_preprobed_format(pd, fmt_raw);

    // 2. Validate requested `usage` against cached optimal tiling format features (0 RPC).
    if !pd.format_map.is_empty() && in_preprobed_domain {
        let Some(&(_, opt, _)) = pd.format_map.get(&fmt_raw) else {
            return Vec::new();
        };
        if !optimal_format_supports_usage(opt, usage) {
            return Vec::new();
        }
    }

    // 3. Class A zero-RPC hit from pre-probed `PhysicalDeviceSnapshot::sparse_image_format_properties`.
    let in_preprobed_shape = matches!(
        (ty, samples),
        (
            vk::ImageType::TYPE_2D,
            vk::SampleCountFlags::TYPE_1
                | vk::SampleCountFlags::TYPE_2
                | vk::SampleCountFlags::TYPE_4
                | vk::SampleCountFlags::TYPE_8
                | vk::SampleCountFlags::TYPE_16
        ) | (vk::ImageType::TYPE_3D, vk::SampleCountFlags::TYPE_1)
    );
    if pd.snapshot.has_core_feature_bits && in_preprobed_domain && in_preprobed_shape {
        return pd
            .sparse_format_map
            .get(&(fmt_raw, ty.as_raw(), sample_bits))
            .cloned()
            .unwrap_or_default();
    }

    // 4. Exotic fallback: memoized per `(format, type, samples, usage, tiling)` so count+fill
    //    never makes 2 RPCs and repeated queries hit locally in 0 RPCs.
    let cache_key = (
        fmt_raw,
        ty.as_raw(),
        sample_bits,
        usage.as_raw(),
        tiling.as_raw(),
    );
    if let Some(cached) = pd.sparse_query_cache.lock().get(&cache_key).cloned() {
        return cached;
    }

    let req = GetSparseImageFormatPropsReq {
        format: fmt_raw,
        image_type: ty.as_raw(),
        samples: sample_bits,
        usage: usage.as_raw(),
        tiling: tiling.as_raw(),
    };
    let mut w = BinWriter::with_capacity(24);
    req.encode(&mut w);
    let Ok((_, bytes)) = pd.transport.call_sync_on_queue(
        0,
        OP_VK_GET_SPARSE_IMAGE_FORMAT_PROPS,
        0,
        pd.context_id,
        w.as_slice(),
    ) else {
        return Vec::new();
    };
    let Ok(resp) = GetSparseImageFormatPropsResp::decode(&mut BinReader::new(&bytes)) else {
        return Vec::new();
    };
    let out: Vec<vk::SparseImageFormatProperties> = resp
        .properties
        .into_iter()
        .map(|p| vk::SparseImageFormatProperties {
            aspect_mask: vk::ImageAspectFlags::from_raw(p.aspect_mask),
            image_granularity: vk::Extent3D {
                width: p.image_granularity[0],
                height: p.image_granularity[1],
                depth: p.image_granularity[2],
            },
            flags: vk::SparseImageFormatFlags::from_raw(p.flags),
        })
        .collect();
    let mut cache = pd.sparse_query_cache.lock();
    if cache.len() < 4096 {
        cache.insert(cache_key, out.clone());
    }
    out
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties(
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    ty: vk::ImageType,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    tiling: vk::ImageTiling,
    p_count: *mut u32,
    p_props: *mut vk::SparseImageFormatProperties,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_count.is_null() {
            return;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let items = query_sparse_image_format_props(pd, format, ty, samples, usage, tiling);
        // SAFETY: Output pointers validated by `enumerate_slice`.
        let _ = unsafe { wsi::enumerate_slice(&items, p_count, p_props) };
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_sparse_image_format_properties2(
    physical_device: vk::PhysicalDevice,
    p_info: *const vk::PhysicalDeviceSparseImageFormatInfo2<'_>,
    p_count: *mut u32,
    p_props: *mut vk::SparseImageFormatProperties2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_info.is_null() || p_count.is_null() {
            return;
        }
        // SAFETY: Pointers checked non-null above.
        let pd = unsafe { &*raw };
        let info = unsafe { &*p_info };
        let items = query_sparse_image_format_props(
            pd,
            info.format,
            info.ty,
            info.samples,
            info.usage,
            info.tiling,
        );
        if p_props.is_null() {
            unsafe {
                *p_count = items.len() as u32;
            }
            return;
        }
        let cap = unsafe { *p_count } as usize;
        let n = cap.min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            unsafe {
                (*p_props.add(i)).properties = *item;
            }
        }
        unsafe {
            *p_count = n as u32;
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_fragment_shading_rates_khr(
    physical_device: vk::PhysicalDevice,
    p_fragment_shading_rate_count: *mut u32,
    p_fragment_shading_rates: *mut vk::PhysicalDeviceFragmentShadingRateKHR<'_>,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_fragment_shading_rate_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        let rates = &pd.snapshot.fragment_shading_rate_properties.supported_rates;
        if p_fragment_shading_rates.is_null() {
            unsafe {
                *p_fragment_shading_rate_count = rates.len() as u32;
            }
            return vk::Result::SUCCESS;
        }
        let cap = unsafe { *p_fragment_shading_rate_count } as usize;
        let n = cap.min(rates.len());
        for (i, r) in rates.iter().take(n).enumerate() {
            unsafe {
                let dst = &mut *p_fragment_shading_rates.add(i);
                dst.sample_counts = vk::SampleCountFlags::from_raw(r.sample_counts);
                dst.fragment_size = vk::Extent2D {
                    width: r.width,
                    height: r.height,
                };
            }
        }
        unsafe {
            *p_fragment_shading_rate_count = n as u32;
        }
        if n < rates.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_calibrateable_time_domains(
    physical_device: vk::PhysicalDevice,
    p_time_domain_count: *mut u32,
    p_time_domains: *mut vk::TimeDomainKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_INITIALIZATION_FAILED, || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_time_domain_count.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `raw` is a valid `IcdPhysicalDevice`.
        let pd = unsafe { &*raw };
        // Class A zero-RPC when pre-probed in `PhysicalDeviceSnapshot::calibrateable_time_domains`.
        let domains: Vec<vk::TimeDomainKHR> = if !pd.snapshot.calibrateable_time_domains.is_empty()
        {
            pd.snapshot
                .calibrateable_time_domains
                .iter()
                .copied()
                .map(vk::TimeDomainKHR::from_raw)
                .collect()
        } else {
            match pd.transport.call_sync_on_queue(
                0,
                OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS,
                0,
                pd.context_id,
                &[],
            ) {
                Ok((_, bytes)) => {
                    GetCalibrateableTimeDomainsResp::decode(&mut BinReader::new(&bytes))
                        .map(|resp| {
                            resp.time_domains
                                .into_iter()
                                .map(vk::TimeDomainKHR::from_raw)
                                .collect()
                        })
                        .unwrap_or_else(|_| vec![vk::TimeDomainKHR::DEVICE])
                }
                Err(_) => vec![vk::TimeDomainKHR::DEVICE],
            }
        };
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&domains, p_time_domain_count, p_time_domains) }
    })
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
    p_external_semaphore_info: *const vk::PhysicalDeviceExternalSemaphoreInfo<'_>,
    p_external_semaphore_properties: *mut vk::ExternalSemaphoreProperties<'_>,
) {
    ffi_guard((), || {
        if !p_external_semaphore_properties.is_null() {
            // SAFETY: `p_external_semaphore_properties` checked non-null above.
            let p = unsafe { &mut *p_external_semaphore_properties };
            p.export_from_imported_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
            p.compatible_handle_types = vk::ExternalSemaphoreHandleTypeFlags::empty();
            p.external_semaphore_features = vk::ExternalSemaphoreFeatureFlags::empty();

            #[cfg(target_os = "windows")]
            if !p_external_semaphore_info.is_null() {
                // SAFETY: `p_external_semaphore_info` checked non-null above.
                let info = unsafe { &*p_external_semaphore_info };
                match info.handle_type {
                    vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32
                    | vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT => {
                        let win32_types = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32
                            | vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32_KMT;
                        p.export_from_imported_handle_types = win32_types;
                        p.compatible_handle_types = win32_types;
                        p.external_semaphore_features =
                            vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                                | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE;
                    }
                    vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE => {
                        let d3d12 = vk::ExternalSemaphoreHandleTypeFlags::D3D12_FENCE;
                        p.export_from_imported_handle_types = d3d12;
                        p.compatible_handle_types = d3d12;
                        p.external_semaphore_features =
                            vk::ExternalSemaphoreFeatureFlags::EXPORTABLE
                                | vk::ExternalSemaphoreFeatureFlags::IMPORTABLE;
                    }
                    _ => {}
                }
            }
            #[cfg(not(target_os = "windows"))]
            let _ = p_external_semaphore_info;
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
        // `VK_KHR_external_semaphore_win32` is implemented client-side on Windows so vkd3d-proton
        // `ID3D12Device::CreateSharedHandle` / `OpenSharedHandle` (3DMark Speed Way) works natively.
        #[cfg(target_os = "windows")]
        if pd.snapshot.api_version >= vk::API_VERSION_1_1
            && seen.insert("VK_KHR_external_semaphore_win32".to_owned())
        {
            let mut ep = vk::ExtensionProperties::default();
            write_vk_cstr(&mut ep.extension_name, "VK_KHR_external_semaphore_win32");
            ep.spec_version = 1;
            exts.push(ep);
        }
        // SAFETY: Output pointers validated by `enumerate_slice`.
        unsafe { wsi::enumerate_slice(&exts, p_property_count, p_properties) }
    })
}
