//! One-time physical device format, sparse image format, and calibrated time-domain probes
//! cached in `HostGpuCapabilities` so `vkCreateInstance` and guest `vkGetPhysicalDevice*`
//! queries run Class A zero-RPC.

use super::*;

/// Core Vulkan 1.0–1.3 formats (`1..=184`) plus optional `VK_EXT_4444_formats`
/// (`A4R4G4B4` = 1000340000, `A4B4G4R4` = 1000340001).
pub(super) fn probe_format_properties(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    supports_1_3: bool,
    host_extensions: &HashSet<String>,
    include_4444: bool,
) -> Vec<FormatPropertiesEntry> {
    let has_format_feature_flags2 =
        supports_1_3 || host_extensions.contains("VK_KHR_format_feature_flags2");

    let query_format_64 = |fmt: i32| -> Option<FormatPropertiesEntry> {
        let vk_fmt = vk::Format::from_raw(fmt);
        let (lin, opt, buf) = if has_format_feature_flags2 {
            let mut fp3 = vk::FormatProperties3::default();
            let (lin1, opt1, buf1) = {
                let mut fp2 = vk::FormatProperties2::default().push_next(&mut fp3);
                // SAFETY: `pdev` belongs to `instance` and `fp3` is valid on stack.
                unsafe {
                    instance.get_physical_device_format_properties2(pdev, vk_fmt, &mut fp2);
                }
                (
                    fp2.format_properties.linear_tiling_features.as_raw() as u64,
                    fp2.format_properties.optimal_tiling_features.as_raw() as u64,
                    fp2.format_properties.buffer_features.as_raw() as u64,
                )
            };
            let lin = fp3.linear_tiling_features.as_raw() | lin1;
            let opt = fp3.optimal_tiling_features.as_raw() | opt1;
            let buf = fp3.buffer_features.as_raw() | buf1;
            (lin, opt, buf)
        } else {
            // SAFETY: `pdev` belongs to `instance`.
            let fp = unsafe { instance.get_physical_device_format_properties(pdev, vk_fmt) };
            (
                fp.linear_tiling_features.as_raw() as u64,
                fp.optimal_tiling_features.as_raw() as u64,
                fp.buffer_features.as_raw() as u64,
            )
        };
        if lin != 0 || opt != 0 || buf != 0 {
            Some(FormatPropertiesEntry {
                format: fmt,
                linear_tiling_features: lin,
                optimal_tiling_features: opt,
                buffer_features: buf,
            })
        } else {
            None
        }
    };

    let mut format_properties = Vec::with_capacity(192);
    for fmt in 1..=184i32 {
        if let Some(entry) = query_format_64(fmt) {
            format_properties.push(entry);
        }
    }
    if include_4444 {
        for fmt in [1_000_340_000i32, 1_000_340_001i32] {
            if let Some(entry) = query_format_64(fmt) {
                format_properties.push(entry);
            }
        }
    }
    format_properties
}

fn canonical_sparse_usage(optimal_features: u64) -> Option<vk::ImageUsageFlags> {
    let f = vk::FormatFeatureFlags2::from_raw(optimal_features);
    if f.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE) {
        Some(vk::ImageUsageFlags::SAMPLED)
    } else if f.contains(vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT) {
        Some(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    } else if f.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT) {
        Some(vk::ImageUsageFlags::COLOR_ATTACHMENT)
    } else if f.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE) {
        Some(vk::ImageUsageFlags::STORAGE)
    } else if f.contains(vk::FormatFeatureFlags2::TRANSFER_SRC) {
        Some(vk::ImageUsageFlags::TRANSFER_SRC)
    } else if f.contains(vk::FormatFeatureFlags2::TRANSFER_DST) {
        Some(vk::ImageUsageFlags::TRANSFER_DST)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_sparse_usage_prioritizes_sampled_depth_color_storage_transfer() {
        assert_eq!(canonical_sparse_usage(0), None);
        assert_eq!(
            canonical_sparse_usage(
                (vk::FormatFeatureFlags2::SAMPLED_IMAGE | vk::FormatFeatureFlags2::STORAGE_IMAGE)
                    .as_raw()
            ),
            Some(vk::ImageUsageFlags::SAMPLED)
        );
        assert_eq!(
            canonical_sparse_usage(vk::FormatFeatureFlags2::DEPTH_STENCIL_ATTACHMENT.as_raw()),
            Some(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        );
        assert_eq!(
            canonical_sparse_usage(vk::FormatFeatureFlags2::COLOR_ATTACHMENT.as_raw()),
            Some(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        );
        assert_eq!(
            canonical_sparse_usage(vk::FormatFeatureFlags2::STORAGE_IMAGE.as_raw()),
            Some(vk::ImageUsageFlags::STORAGE)
        );
        assert_eq!(
            canonical_sparse_usage(vk::FormatFeatureFlags2::TRANSFER_SRC.as_raw()),
            Some(vk::ImageUsageFlags::TRANSFER_SRC)
        );
        assert_eq!(
            canonical_sparse_usage(vk::FormatFeatureFlags2::TRANSFER_DST.as_raw()),
            Some(vk::ImageUsageFlags::TRANSFER_DST)
        );
    }
}

/// Bulk-probes `vkGetPhysicalDeviceSparseImageFormatProperties` once at startup for every
/// pre-probed format with `OPTIMAL` tiling:
/// - `IMAGE_TYPE_2D` × supported sample counts (`1, 2, 4, 8, 16`)
/// - `IMAGE_TYPE_3D` × sample count `1`
///
/// Only non-empty entries are stored, keeping `PhysicalDeviceSnapshot` compact (~15–20 KiB)
/// while eliminating the ~1,000+ sync RPC storm during `D3D12CreateDevice` (`vkd3d-proton`).
pub(super) fn probe_sparse_image_format_properties(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    format_properties: &[FormatPropertiesEntry],
    features10: &vk::PhysicalDeviceFeatures,
) -> Vec<SparseImageFormatEntry> {
    if features10.sparse_binding == 0 {
        return Vec::new();
    }

    let mut samples_2d = Vec::with_capacity(5);
    if features10.sparse_residency_image2_d != 0 {
        samples_2d.push(vk::SampleCountFlags::TYPE_1);
    }
    if features10.sparse_residency2_samples != 0 {
        samples_2d.push(vk::SampleCountFlags::TYPE_2);
    }
    if features10.sparse_residency4_samples != 0 {
        samples_2d.push(vk::SampleCountFlags::TYPE_4);
    }
    if features10.sparse_residency8_samples != 0 {
        samples_2d.push(vk::SampleCountFlags::TYPE_8);
    }
    if features10.sparse_residency16_samples != 0 {
        samples_2d.push(vk::SampleCountFlags::TYPE_16);
    }
    let probe_3d = features10.sparse_residency_image3_d != 0;

    if samples_2d.is_empty() && !probe_3d {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(format_properties.len() * 3);
    let mut query_one =
        |fmt: i32, ty: vk::ImageType, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags| {
            // SAFETY: `pdev` belongs to `instance`.
            let props = unsafe {
                instance.get_physical_device_sparse_image_format_properties(
                    pdev,
                    vk::Format::from_raw(fmt),
                    ty,
                    samples,
                    usage,
                    vk::ImageTiling::OPTIMAL,
                )
            };
            if !props.is_empty() {
                out.push(SparseImageFormatEntry {
                    format: fmt,
                    image_type: ty.as_raw(),
                    samples: samples.as_raw(),
                    properties: props
                        .into_iter()
                        .map(|p| SparseImageFormatPropsDesc {
                            aspect_mask: p.aspect_mask.as_raw(),
                            image_granularity: [
                                p.image_granularity.width,
                                p.image_granularity.height,
                                p.image_granularity.depth,
                            ],
                            flags: p.flags.as_raw(),
                        })
                        .collect(),
                });
            }
        };

    for fp in format_properties {
        let Some(usage) = canonical_sparse_usage(fp.optimal_tiling_features) else {
            continue;
        };
        for &samples in &samples_2d {
            query_one(fp.format, vk::ImageType::TYPE_2D, samples, usage);
        }
        if probe_3d {
            query_one(
                fp.format,
                vk::ImageType::TYPE_3D,
                vk::SampleCountFlags::TYPE_1,
                usage,
            );
        }
    }

    out
}

/// Probes `vkGetPhysicalDeviceCalibrateableTimeDomainsKHR/EXT` once at startup for Class A caching.
pub(super) fn probe_calibrateable_time_domains(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    host_extensions: &HashSet<String>,
) -> Vec<i32> {
    if host_extensions.contains("VK_KHR_calibrated_timestamps") {
        let ext = ash::khr::calibrated_timestamps::Instance::new(entry, instance);
        // SAFETY: `pdev` belongs to `instance` and extension is supported.
        if let Ok(domains) = unsafe { ext.get_physical_device_calibrateable_time_domains(pdev) } {
            if !domains.is_empty() {
                return domains.into_iter().map(|d| d.as_raw()).collect();
            }
        }
    } else if host_extensions.contains("VK_EXT_calibrated_timestamps") {
        let ext = ash::ext::calibrated_timestamps::Instance::new(entry, instance);
        // SAFETY: `pdev` belongs to `instance` and extension is supported.
        if let Ok(domains) = unsafe { ext.get_physical_device_calibrateable_time_domains(pdev) } {
            if !domains.is_empty() {
                return domains.into_iter().map(|d| d.as_raw()).collect();
            }
        }
    }
    vec![vk::TimeDomainKHR::DEVICE.as_raw()]
}
