//! Unit tests for `helios-vk-icd::wsi`.

use super::pixels::*;
use super::*;

#[test]
fn copy_rows_500x500_padded_stride_and_swizzle() {
    let w = 500usize;
    let h = 500usize;
    let tight = w * 4;
    let padded = 2048usize; // Simulated 256-byte NVIDIA pitch skew
    let mut src = vec![0xEEu8; padded * h];
    for y in 0..h {
        for x in 0..w {
            let o = y * padded + x * 4;
            src[o] = (x & 0xFF) as u8;
            src[o + 1] = (y & 0xFF) as u8;
            src[o + 2] = ((x ^ y) & 0xFF) as u8;
            src[o + 3] = 0xFF;
        }
    }
    let mut dst = vec![0u8; tight * h];
    assert!(copy_rows_to_bgra(
        &src, padded, &mut dst, tight, w, h, false
    ));
    assert_eq!(dst[0], 0);
    assert_eq!(dst[3], 0xFF);

    let mut swizzled = vec![0u8; tight * h];
    assert!(copy_rows_to_bgra(
        &dst,
        tight,
        &mut swizzled,
        tight,
        w,
        h,
        true
    ));
    assert_eq!(swizzled[0], dst[2]);
    assert_eq!(swizzled[2], dst[0]);

    // Verify streaming VMOVNTDQA+VPSHUFB path matches reference for tight, padded, and unaligned widths.
    let mut simd_raw = vec![0u8; tight * h];
    assert!(unsafe {
        copy_rows_to_bgra_from_ptr(
            src.as_ptr(),
            src.len(),
            padded,
            &mut simd_raw,
            tight,
            w,
            h,
            false,
        )
    });
    assert_eq!(simd_raw, dst);

    let mut simd_swiz = vec![0u8; tight * h];
    assert!(unsafe {
        copy_rows_to_bgra_from_ptr(
            dst.as_ptr(),
            dst.len(),
            tight,
            &mut simd_swiz,
            tight,
            w,
            h,
            true,
        )
    });
    assert_eq!(simd_swiz, swizzled);

    // Odd width (1853px, non-32B-multiple row) and non-32B-aligned source offset (+4B, +1B).
    let odd_len = 1853 * 4;
    let odd_src: Vec<u8> = (0..odd_len + 32)
        .map(|i| ((i * 37 + 11) & 0xFF) as u8)
        .collect();
    for start_off in [0usize, 4, 12, 20, 1] {
        let mut got = vec![0u8; odd_len];
        unsafe {
            stream_copy_from_shm(
                odd_src.as_ptr().add(start_off),
                got.as_mut_ptr(),
                odd_len,
                true,
            );
        }
        for px in 0..1853 {
            let s = start_off + px * 4;
            let d = px * 4;
            assert_eq!(got[d], odd_src[s + 2]);
            assert_eq!(got[d + 1], odd_src[s + 1]);
            assert_eq!(got[d + 2], odd_src[s]);
            assert_eq!(got[d + 3], odd_src[s + 3]);
        }
    }
}

#[test]
fn frame_pacer_fifo_timeout_and_mailbox_semantics() {
    let mut pacer = FramePacer::new(3, vk::PresentModeKHR::FIFO, 2);
    let t0 = Instant::now();
    // Frame 1 acquires slot 0 immediately.
    assert_eq!(
        pacer.poll_acquire(t0, None, false, 0, 120_000, 0, 1000, 0, false),
        AcquireDecision::Ready { image_index: 0 }
    );
    pacer.record_present(0, 1, 100);

    // Immediately after (0 ns elapsed), timeout=0 MUST return NotReady due to 120Hz VSync interval!
    assert_eq!(
        pacer.poll_acquire(t0, Some(t0), true, 0, 120_000, 0, 1000, 0, false),
        AcquireDecision::NotReady
    );
    // After 10 ms (> 8.33 ms at 120Hz), slot 1 is acquired.
    let t1 = t0 + Duration::from_millis(10);
    assert_eq!(
        pacer.poll_acquire(t1, None, false, 0, 120_000, 0, 1000, 0, false),
        AcquireDecision::Ready { image_index: 1 }
    );
    pacer.record_present(1, 2, 200);

    // Now 2 frames are in-flight (`max_in_flight = 2`) with timeline=0 -> backpressured!
    let t2 = t1 + Duration::from_millis(10);
    assert_eq!(
        pacer.poll_acquire(t2, Some(t2), false, 0, 120_000, 0, 1000, 0, false),
        AcquireDecision::TimedOut
    );
    // Once encoder signals `encode_done_val(1) = 2`, slot 2 acquires cleanly!
    assert_eq!(
        pacer.poll_acquire(t2, None, false, 2, 120_000, 0, 1000, 0, false),
        AcquireDecision::Ready { image_index: 2 }
    );
}

#[test]
fn hybrid_present_debounce_requires_three_frames() {
    let mut h = HybridPromoteState::default();
    assert!(!h.update(true));
    assert!(!h.update(true));
    assert!(h.update(true)); // 3rd consecutive frame promotes
    assert!(h.update(false));
    assert!(h.update(true)); // Resets counter
    assert!(h.update(false));
    assert!(h.update(false));
    assert!(!h.update(false)); // 3rd consecutive frame demotes
}

#[test]
fn headless_surface_lifecycle_and_proc_addrs() {
    let ci = vk::HeadlessSurfaceCreateInfoEXT::default();
    let mut surface = vk::SurfaceKHR::null();
    // SAFETY: Valid pointers for headless surface test.
    let res = unsafe {
        vk_create_headless_surface_ext(vk::Instance::null(), &ci, ptr::null(), &mut surface)
    };
    assert_eq!(res, vk::Result::SUCCESS);
    assert_ne!(surface, vk::SurfaceKHR::null());
    // SAFETY: Valid `surface` just created above.
    unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };
    // Double destroy must be a safe no-op.
    unsafe { vk_destroy_surface_khr(vk::Instance::null(), surface, ptr::null()) };

    for name in [
        "vkCreateSwapchainKHR",
        "vkDestroySwapchainKHR",
        "vkGetSwapchainImagesKHR",
        "vkAcquireNextImageKHR",
        "vkAcquireNextImage2KHR",
        "vkQueuePresentKHR",
        "vkWaitForPresentKHR",
        "vkGetRefreshCycleDurationGOOGLE",
        "vkGetPastPresentationTimingGOOGLE",
    ] {
        assert!(!get_device_proc_addr(name).is_null(), "missing {name}");
    }
}
