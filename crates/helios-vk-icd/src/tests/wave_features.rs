//! Wave 1–3 Vulkan 1.3, sparse/time-domain zero-RPC, LUID, and Win32 external semaphore tests.

use crate::*;
use helios_shm::layout::{ShmLayoutConfig, FEAT_COHERENT_SHM};
use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
use std::thread;

#[test]
fn vk13_core_sparse_procs_and_descriptor_indexing_entry_points_resolve() {
    // vkd3d-proton 3.2+ aborts device init if any core Vulkan 1.0-1.3 sparse proc returns NULL.
    for name in [
        "vkGetImageSparseMemoryRequirements",
        "vkGetImageSparseMemoryRequirements2",
        "vkGetImageSparseMemoryRequirements2KHR",
        "vkGetDeviceImageSparseMemoryRequirements",
        "vkGetDeviceImageSparseMemoryRequirementsKHR",
        "vkQueueBindSparse",
        "vkCmdBeginConditionalRenderingEXT",
        "vkCmdEndConditionalRenderingEXT",
        "vkCmdSetConservativeRasterizationModeEXT",
        "vkCmdSetExtraPrimitiveOverestimationSizeEXT",
        "vkCmdSetFragmentShadingRateKHR",
        "vkCmdDrawMeshTasksEXT",
        "vkCmdDrawMeshTasksIndirectEXT",
        "vkCmdDrawMeshTasksIndirectCountEXT",
        "vkGetCalibratedTimestampsKHR",
        "vkGetCalibratedTimestampsEXT",
        "vkCmdSetRenderingAttachmentLocationsKHR",
        "vkCmdSetRenderingInputAttachmentIndicesKHR",
    ] {
        let p = vk13::get_device_proc_addr(name);
        assert!(!p.is_null(), "device proc {name} must resolve non-NULL");
    }
    for name in [
        "vkGetPhysicalDeviceFragmentShadingRatesKHR",
        "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR",
        "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT",
        "vkGetPhysicalDeviceSparseImageFormatProperties",
        "vkGetPhysicalDeviceSparseImageFormatProperties2",
    ] {
        let p = resolve_physical_device_proc_addr(name);
        assert!(
            !p.is_null(),
            "physical device proc {name} must resolve non-NULL"
        );
    }
}

#[test]
fn format_properties3_preserves_64bit_upper_bits() {
    let high_bit = vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT.as_raw()
        | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT.as_raw()
        | vk::FormatFeatureFlags2::SAMPLED_IMAGE.as_raw();
    assert_ne!(high_bit >> 32, 0);

    let mut snap = PhysicalDeviceSnapshot::default();
    snap.format_properties
        .push(helios_proto::vulkan::FormatPropertiesEntry {
            format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            linear_tiling_features: vk::FormatFeatureFlags2::SAMPLED_IMAGE.as_raw(),
            optimal_tiling_features: high_bit,
            buffer_features: high_bit,
        });
    let mut format_map = HashMap::new();
    format_map.insert(
        vk::Format::R8G8B8A8_UNORM.as_raw(),
        (
            vk::FormatFeatureFlags2::SAMPLED_IMAGE.as_raw(),
            high_bit,
            high_bit,
        ),
    );
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 32 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-fp3-test", cfg.total_shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_file(
        &std::env::temp_dir().join("helios-fp3-test.shm"),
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
    let guest = ShmGuestSession::attach(guest_region, FEAT_COHERENT_SHM, 1, Duration::from_secs(2))
        .unwrap();
    let _host = hs.join().unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    let pd = Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport,
        context_id: 1,
        physical_device_index: 0,
        snapshot: snap,
        format_map,
        sparse_format_map: HashMap::new(),
        sparse_query_cache: Mutex::new(HashMap::new()),
    });
    let pdev = vk::PhysicalDevice::from_raw((&*pd as *const IcdPhysicalDevice) as usize as u64);

    let mut fp3 = vk::FormatProperties3::default();
    let opt32 = {
        let mut fp2 = vk::FormatProperties2::default().push_next(&mut fp3);
        unsafe {
            vk_get_physical_device_format_properties2(pdev, vk::Format::R8G8B8A8_UNORM, &mut fp2);
        }
        fp2.format_properties.optimal_tiling_features.as_raw()
    };
    assert_eq!(opt32, high_bit as u32);
    assert_eq!(fp3.optimal_tiling_features.as_raw(), high_bit);
    assert_eq!(fp3.buffer_features.as_raw(), high_bit);
}

#[test]
fn sparse_image_format_props_and_time_domains_serve_zero_rpc_from_snapshot() {
    let mut snap = PhysicalDeviceSnapshot {
        has_core_feature_bits: true,
        features10_bits: f10_bit::SPARSE_BINDING
            | f10_bit::SPARSE_RESIDENCY_IMAGE2D
            | f10_bit::SPARSE_RESIDENCY_IMAGE3D,
        calibrateable_time_domains: vec![
            vk::TimeDomainKHR::DEVICE.as_raw(),
            vk::TimeDomainKHR::CLOCK_MONOTONIC.as_raw(),
        ],
        ..Default::default()
    };
    let opt_feats = (vk::FormatFeatureFlags2::SAMPLED_IMAGE
        | vk::FormatFeatureFlags2::COLOR_ATTACHMENT)
        .as_raw();
    snap.format_properties
        .push(helios_proto::vulkan::FormatPropertiesEntry {
            format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            linear_tiling_features: 0,
            optimal_tiling_features: opt_feats,
            buffer_features: 0,
        });
    snap.sparse_image_format_properties
        .push(helios_proto::vulkan::SparseImageFormatEntry {
            format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            image_type: vk::ImageType::TYPE_2D.as_raw(),
            samples: vk::SampleCountFlags::TYPE_1.as_raw(),
            properties: vec![helios_proto::vulkan::SparseImageFormatPropsDesc {
                aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
                image_granularity: [128, 128, 1],
                flags: vk::SparseImageFormatFlags::SINGLE_MIPTAIL.as_raw(),
            }],
        });

    let mut format_map = HashMap::new();
    format_map.insert(vk::Format::R8G8B8A8_UNORM.as_raw(), (0, opt_feats, 0));
    let sparse_format_map = build_sparse_format_map(&snap);

    // Set up an idle SHM transport with NO host worker thread: any accidental sync RPC would block/timeout!
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 32 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-sparse-zero-rpc", cfg.total_shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_file(
        &std::env::temp_dir().join("helios-sparse-zero-rpc.shm"),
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
    let guest = ShmGuestSession::attach(guest_region, FEAT_COHERENT_SHM, 1, Duration::from_secs(2))
        .unwrap();
    let _host = hs.join().unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    let pd = Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport,
        context_id: 1,
        physical_device_index: 0,
        snapshot: snap,
        format_map,
        sparse_format_map,
        sparse_query_cache: Mutex::new(HashMap::new()),
    });
    let pdev = vk::PhysicalDevice::from_raw((&*pd as *const IcdPhysicalDevice) as usize as u64);

    // 1. Supported sparse query -> hits Class A table in 0 RPCs (count + fill).
    let info_ok = vk::PhysicalDeviceSparseImageFormatInfo2::default()
        .format(vk::Format::R8G8B8A8_UNORM)
        .ty(vk::ImageType::TYPE_2D)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .tiling(vk::ImageTiling::OPTIMAL);
    let mut count = 0u32;
    unsafe {
        vk_get_physical_device_sparse_image_format_properties2(
            pdev,
            &info_ok,
            &mut count,
            ptr::null_mut(),
        );
    }
    assert_eq!(count, 1);
    let mut out = [vk::SparseImageFormatProperties2::default()];
    unsafe {
        vk_get_physical_device_sparse_image_format_properties2(
            pdev,
            &info_ok,
            &mut count,
            out.as_mut_ptr(),
        );
    }
    assert_eq!(count, 1);
    assert_eq!(out[0].properties.image_granularity.width, 128);
    assert_eq!(out[0].properties.image_granularity.height, 128);
    assert_eq!(
        out[0].properties.flags.as_raw(),
        vk::SparseImageFormatFlags::SINGLE_MIPTAIL.as_raw()
    );

    // 2. Unsupported usage (STORAGE not in format_map) -> rejected locally in 0 RPCs.
    let info_bad_usage = vk::PhysicalDeviceSparseImageFormatInfo2::default()
        .format(vk::Format::R8G8B8A8_UNORM)
        .ty(vk::ImageType::TYPE_2D)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(vk::ImageUsageFlags::STORAGE)
        .tiling(vk::ImageTiling::OPTIMAL);
    count = 99;
    unsafe {
        vk_get_physical_device_sparse_image_format_properties2(
            pdev,
            &info_bad_usage,
            &mut count,
            ptr::null_mut(),
        );
    }
    assert_eq!(count, 0);

    // 3. Unsupported MSAA sample count (4x not in features10_bits) -> rejected locally in 0 RPCs.
    let info_bad_msaa = vk::PhysicalDeviceSparseImageFormatInfo2::default()
        .format(vk::Format::R8G8B8A8_UNORM)
        .ty(vk::ImageType::TYPE_2D)
        .samples(vk::SampleCountFlags::TYPE_4)
        .usage(vk::ImageUsageFlags::SAMPLED)
        .tiling(vk::ImageTiling::OPTIMAL);
    count = 99;
    unsafe {
        vk_get_physical_device_sparse_image_format_properties2(
            pdev,
            &info_bad_msaa,
            &mut count,
            ptr::null_mut(),
        );
    }
    assert_eq!(count, 0);

    // 4. Calibrateable time domains -> served locally from snapshot in 0 RPCs (count + fill).
    let mut td_count = 0u32;
    assert_eq!(
        unsafe {
            vk_get_physical_device_calibrateable_time_domains(pdev, &mut td_count, ptr::null_mut())
        },
        vk::Result::SUCCESS
    );
    assert_eq!(td_count, 2);
    let mut tds = [vk::TimeDomainKHR::DEVICE; 2];
    assert_eq!(
        unsafe {
            vk_get_physical_device_calibrateable_time_domains(pdev, &mut td_count, tds.as_mut_ptr())
        },
        vk::Result::SUCCESS
    );
    assert_eq!(
        tds.map(vk::TimeDomainKHR::as_raw),
        [
            vk::TimeDomainKHR::DEVICE.as_raw(),
            vk::TimeDomainKHR::CLOCK_MONOTONIC.as_raw(),
        ]
    );
}

#[test]
fn device_luid_from_uuid_is_positive_wddm_compatible_and_mixes_upper_bytes() {
    // High bit set in both LowPart and HighPart (matches RTX A5000's 0xF44E074B high word).
    let uuid_a: [u8; 16] = [
        0xAA, 0xBB, 0xCC, 0xFF, 0x4B, 0x07, 0x4E, 0xF4, 1, 2, 3, 4, 5, 6, 7, 8,
    ];
    let luid_a = device_luid_from_uuid(&uuid_a);
    let low = u32::from_le_bytes([luid_a[0], luid_a[1], luid_a[2], luid_a[3]]);
    let high = i32::from_le_bytes([luid_a[4], luid_a[5], luid_a[6], luid_a[7]]);
    let signed_luid = i64::from_le_bytes(luid_a);
    assert_eq!(high, 0);
    assert!((1..=(i32::MAX as u32)).contains(&low));
    assert!(signed_luid > 0);

    // Multi-GPU UUIDs differing only in upper bytes must yield distinct positive LUIDs.
    let mut uuid_b = uuid_a;
    uuid_b[15] ^= 0x01;
    let luid_b = device_luid_from_uuid(&uuid_b);
    assert_ne!(luid_a, luid_b);
    assert!(i64::from_le_bytes(luid_b) > 0);

    // All-zero UUID must still yield a positive non-zero LUID.
    let zero_luid = device_luid_from_uuid(&[0u8; 16]);
    assert_eq!(i64::from_le_bytes(zero_luid), 1);

    // Verify `vkGetPhysicalDeviceProperties2` reports identical positive LUID in both
    // `VkPhysicalDeviceIDProperties` and `VkPhysicalDeviceVulkan11Properties`.
    let snap = PhysicalDeviceSnapshot {
        device_uuid: uuid_a,
        ..Default::default()
    };
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 32 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-luid-test", cfg.total_shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_file(
        &std::env::temp_dir().join("helios-luid-test.shm"),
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
    let guest = ShmGuestSession::attach(guest_region, FEAT_COHERENT_SHM, 1, Duration::from_secs(2))
        .unwrap();
    let _host = hs.join().unwrap();
    let transport = Arc::new(TransportClient::from_shm_session(guest).unwrap());
    let pd = Box::new(IcdPhysicalDevice {
        loader_magic: ICD_LOADER_MAGIC,
        transport,
        context_id: 1,
        physical_device_index: 0,
        snapshot: snap,
        format_map: HashMap::new(),
        sparse_format_map: HashMap::new(),
        sparse_query_cache: Mutex::new(HashMap::new()),
    });
    let pdev = vk::PhysicalDevice::from_raw((&*pd as *const IcdPhysicalDevice) as usize as u64);

    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut p11_props = vk::PhysicalDeviceVulkan11Properties::default();
    {
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut id_props)
            .push_next(&mut p11_props);
        unsafe {
            vk_get_physical_device_properties2(pdev, &mut p2);
        }
    }
    assert_eq!(id_props.device_luid_valid, vk::TRUE);
    assert_eq!(p11_props.device_luid_valid, vk::TRUE);
    assert_eq!(id_props.device_luid, luid_a);
    assert_eq!(p11_props.device_luid, luid_a);
}

#[test]
fn external_semaphore_win32_procs_blob_codec_and_refcounted_aliasing() {
    // 1. Device entrypoints must resolve non-NULL.
    assert!(!vk13::get_device_proc_addr("vkGetSemaphoreWin32HandleKHR").is_null());
    assert!(!vk13::get_device_proc_addr("vkImportSemaphoreWin32HandleKHR").is_null());

    // 2. Blob POD roundtrip & bad-magic rejection.
    let sem_a = HeliosHandle::pack(HandleType::Semaphore, 1, 1, 0);
    let blob = vk13::external_win32::HeliosWin32SemaphoreBlob::new(
        4242,
        0x101,
        sem_a,
        7,
        true,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32.as_raw(),
    );
    let bytes = bytemuck::bytes_of(&blob);
    assert_eq!(
        vk13::external_win32::HeliosWin32SemaphoreBlob::decode(bytes),
        Some(blob)
    );
    let mut bad = bytes.to_vec();
    bad[0] ^= 0xFF;
    assert_eq!(
        vk13::external_win32::HeliosWin32SemaphoreBlob::decode(&bad),
        None
    );

    // 3. `parse_export_semaphore_pnext` extracts handle_types, dw_access, and UTF-16 name.
    let wide_name: Vec<u16> = "Global\\HeliosTestFence\0".encode_utf16().collect();
    let mut win32_export_ci = vk::ExportSemaphoreWin32HandleInfoKHR::default()
        .dw_access(0x1000_0000)
        .name(wide_name.as_ptr());
    let mut export_ci = vk::ExportSemaphoreCreateInfo::default()
        .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
    let sem_ci = vk::SemaphoreCreateInfo::default()
        .push_next(&mut export_ci)
        .push_next(&mut win32_export_ci);
    let (ht, info_opt) =
        unsafe { vk13::external_win32::parse_export_semaphore_pnext(sem_ci.p_next) };
    assert_eq!(
        ht,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32.as_raw()
    );
    let info = info_opt.expect("export info parsed");
    assert_eq!(info.dw_access, 0x1000_0000);
    assert_eq!(info.name_utf16.as_deref(), Some(wide_name.as_slice()));

    // 4. Refcounted permanent & temporary aliasing prevents premature host destruction.
    let mut tbl = DeviceHandleTable::new(1);
    let ha = tbl.alloc(HandleType::Semaphore, |_| 0).unwrap();
    let hb = tbl.alloc(HandleType::Semaphore, |_| 0).unwrap();
    let hc = tbl.alloc(HandleType::Semaphore, |_| 0).unwrap();
    let slot_a = tbl.alloc_sync_slot_with_consumed(|_| 0);
    let slot_b = tbl.alloc_sync_slot_with_consumed(|_| 0);
    let slot_c = tbl.alloc_sync_slot_with_consumed(|_| 0);
    let stamp = OriginStamp {
        origin_queue: 0,
        origin_seq: 1,
    };
    tbl.register_semaphore(ha, true, slot_a, stamp, None);
    tbl.register_semaphore(hb, true, slot_b, stamp, None);
    tbl.register_semaphore(hc, true, slot_c, stamp, None);

    // Permanent import of A into B: B's original host handle `hb` is released, `ha` refcount -> 2.
    let rel = tbl.alias_semaphore_payload(hb, ha, false).unwrap();
    assert_eq!(rel, vec![(hb, slot_b)]);
    assert_eq!(tbl.resolve_semaphore_host_handle(hb), ha);
    assert_eq!(tbl.host_semaphore_refs.get(&ha.raw()).unwrap().ref_count, 2);

    // Temporary import of A into C: `hc` stays alive (refcount 1), `ha` refcount -> 3.
    let rel_tmp = tbl.alias_semaphore_payload(hc, ha, true).unwrap();
    assert!(rel_tmp.is_empty());
    assert_eq!(tbl.resolve_semaphore_host_handle(hc), ha);
    assert_eq!(tbl.host_semaphore_refs.get(&ha.raw()).unwrap().ref_count, 3);

    // Destroy C: releases C's permanent `hc` and decrements `ha` refcount 3 -> 2 (still live!).
    let (rel_c, free_c) = tbl.release_semaphore(hc);
    assert_eq!(rel_c, vec![(hc, slot_c)]);
    assert!(!free_c);
    assert_eq!(tbl.host_semaphore_refs.get(&ha.raw()).unwrap().ref_count, 2);

    // Destroy original A while alias B is still alive: `ha` MUST NOT be destroyed yet!
    let (rel_a, free_a) = tbl.release_semaphore(ha);
    assert!(rel_a.is_empty());
    assert!(!free_a);
    assert_eq!(tbl.host_semaphore_refs.get(&ha.raw()).unwrap().ref_count, 1);

    // Destroy last alias B: `ha` drops to 0 -> released for host destroy, and guest slot `hb` freed.
    let (rel_b, free_b) = tbl.release_semaphore(hb);
    assert_eq!(rel_b, vec![(ha, slot_a)]);
    assert!(free_b);
    assert!(tbl.host_semaphore_refs.is_empty());
}
