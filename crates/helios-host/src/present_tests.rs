use super::*;

#[test]
fn effective_present_mode_honors_explicit_hprs_downgrade_only() {
    let mut sc = HostSwapchainEntry {
        surface_id: 1,
        width: 1920,
        height: 1080,
        vk_format: vk::Format::B8G8R8A8_UNORM.as_raw(),
        mode: PresentMode::ReadbackShm,
        direct_present_capable: false,
        hprs_downgraded: false,
        timeline_sync_slot: 384,
        present_id_sync_slot: 385,
        timeline_sem: vk::Semaphore::null(),
        exported_sem_fd: None,
        timeline_counter: 0,
        last_completed_present_id: 0,
        images: Vec::new(),
        stream_staging_buf: vk::Buffer::null(),
        stream_staging_mem: vk::DeviceMemory::null(),
        stream_staging_size: 0,
        stream_staging_ptr: std::ptr::null_mut(),
        readback_fence: vk::Fence::null(),
        prev_readback_frame: Vec::new(),
        rle_skip_countdown: 0,
        consecutive_full_dirty: 0,
        dirty_diff_bypass_countdown: 0,
    };
    // Normal ReadbackShm swapchain does not falsely hijack DirectZeroCopy requests.
    assert_eq!(
        sc.effective_present_mode(PresentMode::ReadbackShm),
        PresentMode::ReadbackShm
    );
    assert_eq!(
        sc.effective_present_mode(PresentMode::DirectZeroCopy),
        PresentMode::DirectZeroCopy
    );
    // Once HPRS explicitly requests fallback staging, DirectZeroCopy downgrades to `sc.mode`.
    sc.hprs_downgraded = true;
    assert_eq!(
        sc.effective_present_mode(PresentMode::DirectZeroCopy),
        PresentMode::ReadbackShm
    );
}

#[test]
fn compute_readback_shm_delta_detects_identical_partial_and_rle4_frames() {
    let w = 256u32;
    let h = 128u32;
    let stride = w * 4;
    let mut sc = HostSwapchainEntry {
        surface_id: 1,
        width: w,
        height: h,
        vk_format: vk::Format::B8G8R8A8_UNORM.as_raw(),
        mode: PresentMode::ReadbackShm,
        direct_present_capable: false,
        hprs_downgraded: false,
        timeline_sync_slot: 384,
        present_id_sync_slot: 385,
        timeline_sem: vk::Semaphore::null(),
        exported_sem_fd: None,
        timeline_counter: 0,
        last_completed_present_id: 0,
        images: Vec::new(),
        stream_staging_buf: vk::Buffer::null(),
        stream_staging_mem: vk::DeviceMemory::null(),
        stream_staging_size: 0,
        stream_staging_ptr: std::ptr::null_mut(),
        readback_fence: vk::Fence::null(),
        prev_readback_frame: Vec::new(),
        rle_skip_countdown: 0,
        consecutive_full_dirty: 0,
        dirty_diff_bypass_countdown: 0,
    };

    // 1. Frame 1 (flat splash screen): full dirty (0..128) + compacts via RLE4 into SHM!
    let mut shm = vec![0u8; (stride * h) as usize];
    for px in shm.as_chunks_mut::<4>().0 {
        *px = [0x10, 0x20, 0x30, 0xFF];
    }
    let d1 = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, true, true);
    assert_eq!(d1.pixel_encoding, PIXEL_ENCODING_RLE4);
    assert_eq!((d1.dirty_y_start, d1.dirty_y_end), (0, h));
    assert!(d1.shm_payload_len > 0 && (d1.shm_payload_len as usize) < 1024);

    // 2. Frame 2 identical raw pixels -> dirty_y_start == dirty_y_end == 0 (0 BAR2 reads!).
    for px in shm.as_chunks_mut::<4>().0 {
        *px = [0x10, 0x20, 0x30, 0xFF];
    }
    let d2 = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, true, false);
    assert_eq!(d2.pixel_encoding, PIXEL_ENCODING_RAW);
    assert_eq!(
        (d2.dirty_y_start, d2.dirty_y_end, d2.shm_payload_len),
        (0, 0, 0)
    );

    // 3. Frame 3 changes ONLY rows 40..45 (noise) -> tight dirty band 40..45!
    for y in 40..45usize {
        for x in 0..w as usize {
            let o = y * stride as usize + x * 4;
            shm[o] = (x ^ y) as u8;
            shm[o + 1] = ((x * 7 + y) & 0xFF) as u8;
            shm[o + 2] = ((x * 13) & 0xFF) as u8;
            shm[o + 3] = 0xFF;
        }
    }
    let d3 = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, false);
    assert_eq!(d3.pixel_encoding, PIXEL_ENCODING_RAW);
    assert_eq!(
        (d3.dirty_y_start, d3.dirty_y_end, d3.shm_payload_len),
        (40, 45, 0)
    );
}

#[test]
fn adaptive_full_motion_dirty_diff_bypass_skips_60_frames_and_reprobes_static_ui() {
    let w = 64u32;
    let h = 64u32;
    let stride = w * 4;
    let mut sc = HostSwapchainEntry {
        surface_id: 2,
        width: w,
        height: h,
        vk_format: vk::Format::B8G8R8A8_UNORM.as_raw(),
        mode: PresentMode::ReadbackShm,
        direct_present_capable: false,
        hprs_downgraded: false,
        timeline_sync_slot: 384,
        present_id_sync_slot: 385,
        timeline_sem: vk::Semaphore::null(),
        exported_sem_fd: None,
        timeline_counter: 0,
        last_completed_present_id: 0,
        images: Vec::new(),
        stream_staging_buf: vk::Buffer::null(),
        stream_staging_mem: vk::DeviceMemory::null(),
        stream_staging_size: 0,
        stream_staging_ptr: std::ptr::null_mut(),
        readback_fence: vk::Fence::null(),
        prev_readback_frame: Vec::new(),
        rle_skip_countdown: 0,
        consecutive_full_dirty: 0,
        dirty_diff_bypass_countdown: 0,
    };

    let mut shm = vec![1u8; (stride * h) as usize];
    // Frame 0: baseline capture
    let _ = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, true);
    assert_eq!(sc.dirty_diff_bypass_countdown, 0);

    // 3 consecutive >80% dirty frames trigger 60-frame full-motion bypass & drop baseline RAM.
    for step in 2u8..=4u8 {
        shm.fill(step);
        let d = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, false);
        assert_eq!((d.dirty_y_start, d.dirty_y_end), (0, h));
    }
    assert_eq!(sc.dirty_diff_bypass_countdown, 60);
    assert!(sc.prev_readback_frame.is_empty());

    // Next 60 frames bypass diff completely even when pixels stay identical.
    for _ in 0..60 {
        let d = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, false);
        assert_eq!(
            (d.dirty_y_start, d.dirty_y_end, d.pixel_encoding),
            (0, h, PIXEL_ENCODING_RAW)
        );
    }
    assert_eq!(sc.dirty_diff_bypass_countdown, 0);

    // Re-probe frame captures fresh baseline, then static frame returns 0..0 (0 ms UI skip).
    let d_probe = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, false);
    assert_eq!((d_probe.dirty_y_start, d_probe.dirty_y_end), (0, h));
    let d_static = sc.compute_readback_shm_delta(&mut shm, stride, h, 4, false, false);
    assert_eq!((d_static.dirty_y_start, d_static.dirty_y_end), (0, 0));
}

#[test]
fn register_swapchain_image_errors_when_present_ipc_disconnected() {
    let ipc = PresentIpcClient::connect_optional(None);
    let uuid = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let msg = build_register_swapchain_msg(
        "test-vm",
        1,
        0,
        1920,
        1080,
        vk::Format::B8G8R8A8_UNORM.as_raw(),
        1920 * 4,
        1920 * 1080 * 4,
        0,
        0,
        uuid,
        true,
        0,
        false,
    );
    assert_eq!(core::mem::size_of::<RegisterSwapchainImage>(), 168);
    assert_ne!(msg.flags & REG_FLAG_HAS_DEVICE_UUID, 0);
    assert_eq!(msg.device_uuid, uuid);
    assert_eq!(&bytemuck::bytes_of(&msg)[152..168], &uuid);
    assert!(ipc.register_swapchain_image(&msg, -1, None).is_err());

    let zero_uuid_msg = build_register_swapchain_msg(
        "test-vm",
        1,
        0,
        1920,
        1080,
        vk::Format::B8G8R8A8_UNORM.as_raw(),
        1920 * 4,
        1920 * 1080 * 4,
        0,
        0,
        [0u8; 16],
        false,
        0,
        true,
    );
    assert_eq!(zero_uuid_msg.flags & REG_FLAG_HAS_DEVICE_UUID, 0);
    assert_eq!(zero_uuid_msg.device_uuid, [0u8; 16]);
}
