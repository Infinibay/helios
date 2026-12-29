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

#[test]
fn hdr_and_10bit_format_conversion_to_bgra8() {
    // 1. A2B10G10R10_UNORM_PACK32: R=1023, G=512, B=0, A=3 -> BGRA8 = [0, 128, 255, 255]
    let px10: u32 = 0x3FF | (512 << 10) | (3 << 30);
    let src10 = px10.to_le_bytes();
    let mut dst10 = [0u8; 4];
    assert!(copy_rows_format_to_bgra(
        &src10,
        4,
        &mut dst10,
        4,
        1,
        1,
        vk::Format::A2B10G10R10_UNORM_PACK32.as_raw(),
    ));
    assert_eq!(dst10, [0, 128, 255, 255]);

    // 2. R16G16B16A16_SFLOAT: R=1.0 (0x3C00), G=0.0 (0x0000), B=1.0 (0x3C00), A=1.0 (0x3C00)
    // -> BGRA8 = [255, 0, 255, 255]
    let mut src16 = Vec::with_capacity(8);
    for h in [0x3C00u16, 0x0000u16, 0x3C00u16, 0x3C00u16] {
        src16.extend_from_slice(&h.to_le_bytes());
    }
    let mut dst16 = [0u8; 4];
    assert!(copy_rows_format_to_bgra(
        &src16,
        8,
        &mut dst16,
        4,
        1,
        1,
        vk::Format::R16G16B16A16_SFLOAT.as_raw(),
    ));
    assert_eq!(dst16, [255, 0, 255, 255]);
    assert_eq!(
        format_bytes_per_pixel(vk::Format::R16G16B16A16_SFLOAT.as_raw()),
        8
    );
}

#[test]
fn decode_rle4_format_to_bgra_and_simd_swizzle_match_reference() {
    let w = 131usize; // Odd non-SIMD-multiple width
    let h = 17usize;
    let mut raw = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            if y % 3 == 0 {
                raw[o..o + 4].copy_from_slice(&[0x10, 0x20, 0x30, 0xFF]);
            } else {
                raw[o] = (x & 0xFF) as u8;
                raw[o + 1] = (y & 0xFF) as u8;
                raw[o + 2] = ((x + y) & 0xFF) as u8;
                raw[o + 3] = 0xFE;
            }
        }
    }

    // Verify SIMD cached-RAM swizzle matches exact byte-by-byte reference on odd width.
    let mut simd_swiz = vec![0u8; raw.len()];
    assert!(copy_rows_to_bgra(
        &raw,
        w * 4,
        &mut simd_swiz,
        w * 4,
        w,
        h,
        true
    ));
    for (d, s) in simd_swiz
        .as_chunks::<4>()
        .0
        .iter()
        .zip(raw.as_chunks::<4>().0.iter())
    {
        assert_eq!(*d, [s[2], s[1], s[0], s[3]]);
    }

    // Verify RLE4 direct decode into BGRA destination (both RGBA swizzle and BGRA passthrough).
    let encoded = helios_proto::present::compress_pixels_rle4(&raw).expect("frame compresses");
    let mut out_rgba = vec![0u8; raw.len()];
    assert!(decode_rle4_format_to_bgra(
        &encoded,
        &mut out_rgba,
        w,
        h,
        vk::Format::R8G8B8A8_UNORM.as_raw(),
    ));
    assert_eq!(out_rgba, simd_swiz);

    let mut out_bgra = vec![0u8; raw.len()];
    assert!(decode_rle4_format_to_bgra(
        &encoded,
        &mut out_bgra,
        w,
        h,
        vk::Format::B8G8R8A8_SRGB.as_raw(),
    ));
    assert_eq!(out_bgra, raw);
}

#[test]
fn hybrid_never_promotes_fullscreen_window_without_direct_present_capable() {
    let mut hybrid = HybridPromoteState {
        currently_direct: false,
        consecutive_matches: 0,
    };
    // Fullscreen Win32 game (`wants_direct = true`) on a VM without HPRS (`direct_present_capable = false`)
    // MUST stay in ReadbackShm across any number of frames (Bug #B regression).
    for _ in 0..10 {
        assert!(!present::evaluate_hybrid_promote(
            PresentPolicy::Hybrid,
            false,
            false,
            true,
            &mut hybrid,
        ));
    }
    assert!(!hybrid.currently_direct);

    // When host DOES export images to HPRS (`direct_present_capable = true`), debounce promotes on frame 3.
    assert!(!present::evaluate_hybrid_promote(
        PresentPolicy::Hybrid,
        false,
        true,
        true,
        &mut hybrid,
    ));
    assert!(!present::evaluate_hybrid_promote(
        PresentPolicy::Hybrid,
        false,
        true,
        true,
        &mut hybrid,
    ));
    assert!(present::evaluate_hybrid_promote(
        PresentPolicy::Hybrid,
        false,
        true,
        true,
        &mut hybrid,
    ));
    assert!(hybrid.currently_direct);

    // Explicit `Direct` always promotes; `Readback` never promotes.
    assert!(present::evaluate_hybrid_promote(
        PresentPolicy::Direct,
        false,
        false,
        false,
        &mut hybrid,
    ));
    assert!(!present::evaluate_hybrid_promote(
        PresentPolicy::Readback,
        true,
        true,
        true,
        &mut hybrid,
    ));
}

#[test]
fn parallel_striped_shm_copy_matches_reference_at_1080p_and_odd_heights() {
    // 1. Full 1920x1080 RGBA8 frame (> 512 KiB threshold -> exercises multi-threaded striping).
    let w = 1920usize;
    let h = 1080usize;
    let stride = w * 4;
    let mut src = vec![0u8; stride * h];
    for (i, px) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        px[0] = (i & 0xFF) as u8;
        px[1] = ((i >> 8) & 0xFF) as u8;
        px[2] = ((i.wrapping_mul(37)) & 0xFF) as u8;
        px[3] = 0xFF;
    }
    let mut ref_bgra = vec![0u8; stride * h];
    assert!(copy_rows_to_bgra(
        &src,
        stride,
        &mut ref_bgra,
        stride,
        w,
        h,
        true
    ));
    let mut par_bgra = vec![0u8; stride * h];
    let (ok, thr) = unsafe {
        parallel_copy::parallel_copy_rows_format_from_shm(
            src.as_ptr(),
            src.len(),
            stride,
            &mut par_bgra,
            stride,
            w,
            h,
            vk::Format::R8G8B8A8_UNORM.as_raw(),
            false,
        )
    };
    assert!(ok);
    assert!(thr >= 1);
    assert_eq!(par_bgra, ref_bgra);

    // 1b. Cached WB single-thread fast path matches exact reference with threads_used == 1.
    let mut wb_bgra = vec![0u8; stride * h];
    let (ok_wb, thr_wb) = unsafe {
        parallel_copy::parallel_copy_rows_format_from_shm(
            src.as_ptr(),
            src.len(),
            stride,
            &mut wb_bgra,
            stride,
            w,
            h,
            vk::Format::R8G8B8A8_UNORM.as_raw(),
            true,
        )
    };
    assert!(ok_wb);
    assert_eq!(thr_wb, 1);
    assert_eq!(wb_bgra, ref_bgra);

    // 2. Partial dirty band [100..421) (odd band height = 321 rows) copied directly into band offset.
    let y0 = 100usize;
    let y1 = 421usize;
    let band_h = y1 - y0;
    let mut band_dst = vec![0u8; stride * band_h];
    let (ok_band, _) = unsafe {
        parallel_copy::parallel_copy_rows_format_from_shm(
            src.as_ptr().add(y0 * stride),
            src.len() - y0 * stride,
            stride,
            &mut band_dst,
            stride,
            w,
            band_h,
            vk::Format::R8G8B8A8_UNORM.as_raw(),
            false,
        )
    };
    assert!(ok_band);
    assert_eq!(band_dst, ref_bgra[y0 * stride..y1 * stride]);

    // 3. Parallel flat byte copy (> 512 KiB, unaligned tail) and cached WB single-thread path.
    let flat_len = 1_048_576 + 13;
    let flat_src: Vec<u8> = (0..flat_len).map(|i| ((i * 19 + 7) & 0xFF) as u8).collect();
    let mut flat_dst = vec![0u8; flat_len];
    let flat_thr = unsafe {
        parallel_copy::parallel_copy_bytes_from_shm(flat_src.as_ptr(), &mut flat_dst, false)
    };
    assert!(flat_thr >= 1);
    assert_eq!(flat_dst, flat_src);
    let mut flat_wb = vec![0u8; flat_len];
    let flat_wb_thr = unsafe {
        parallel_copy::parallel_copy_bytes_from_shm(flat_src.as_ptr(), &mut flat_wb, true)
    };
    assert_eq!(flat_wb_thr, 1);
    assert_eq!(flat_wb, flat_src);
}

#[test]
fn hybrid_demotion_signals_full_frame_refresh_and_demote_flag() {
    let mut h = HybridPromoteState::default();
    // 3 consecutive fullscreen frames promote to DirectZeroCopy (never demoting).
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, true, &mut h),
        (false, false)
    );
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, true, &mut h),
        (false, false)
    );
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, true, &mut h),
        (true, false)
    );
    // 1-2 non-fullscreen frames do not demote yet; 3rd consecutive frame demotes AND sets demoted=true.
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, false, &mut h),
        (true, false)
    );
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, false, &mut h),
        (true, false)
    );
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, false, &mut h),
        (false, true)
    );
    // Subsequent windowed frames report demoted=false.
    assert_eq!(
        present::evaluate_hybrid_transition(PresentPolicy::Hybrid, false, true, false, &mut h),
        (false, false)
    );
}

#[test]
fn wsi_create_swapchain_req_allow_direct_export_roundtrip_and_compat() {
    let req = WsiCreateSwapchainReq {
        swapchain_handle: HeliosHandle::pack(HandleType::Swapchain, 0, 1, 1),
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![HeliosHandle::pack(HandleType::Image, 0, 1, 2)],
        width: 2560,
        height: 1440,
        vk_format: vk::Format::B8G8R8A8_UNORM.as_raw(),
        image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
        present_mode_vk: vk::PresentModeKHR::FIFO.as_raw(),
        helios_present_mode: PresentMode::ReadbackShm,
        view_formats: vec![vk::Format::B8G8R8A8_SRGB.as_raw()],
        allow_direct_export: true,
    };
    let mut w = BinWriter::new();
    req.encode(&mut w).unwrap();
    let decoded = WsiCreateSwapchainReq::decode(&mut BinReader::new(w.as_slice())).unwrap();
    assert_eq!(decoded, req);

    // Backward-compatibility: legacy wire payload without trailing `allow_direct_export` byte
    // defaults to `helios_present_mode == DirectZeroCopy`.
    let legacy = &w.as_slice()[..w.as_slice().len() - 1];
    let dec_legacy = WsiCreateSwapchainReq::decode(&mut BinReader::new(legacy)).unwrap();
    assert!(!dec_legacy.allow_direct_export);
}

#[test]
fn wsi_pixel_format_helpers_and_bgra_rgba_10bit_f16_conversions() {
    assert!(pixels::is_rgba_format(vk::Format::R8G8B8A8_UNORM.as_raw()));
    assert!(pixels::is_rgba_format(vk::Format::R8G8B8A8_SRGB.as_raw()));
    assert!(!pixels::is_rgba_format(vk::Format::B8G8R8A8_UNORM.as_raw()));
    assert_eq!(pixels::format_bytes_per_pixel(vk::Format::R16G16B16A16_SFLOAT.as_raw()), 8);
    assert_eq!(pixels::format_bytes_per_pixel(vk::Format::B8G8R8A8_UNORM.as_raw()), 4);
    assert!(pixels::is_hdr_or_10bit_format(vk::Format::A2B10G10R10_UNORM_PACK32.as_raw()));
    assert!(pixels::is_hdr_or_10bit_format(vk::Format::A2R10G10B10_UNORM_PACK32.as_raw()));
    assert!(pixels::is_hdr_or_10bit_format(vk::Format::R16G16B16A16_SFLOAT.as_raw()));
    assert!(!pixels::is_hdr_or_10bit_format(vk::Format::B8G8R8A8_UNORM.as_raw()));

    // RGBA8 -> BGRA8 swizzle across 2 rows with stride padding
    let rgba_src = [
        10u8, 20, 30, 255, 40, 50, 60, 128, 0, 0, 0, 0, // row 0 (stride 12)
        70, 80, 90, 200, 100, 110, 120, 255, 0, 0, 0, 0, // row 1 (stride 12)
    ];
    let mut dst = [0u8; 16];
    assert!(pixels::copy_rows_format_to_bgra(
        &rgba_src,
        12,
        &mut dst,
        8,
        2,
        2,
        vk::Format::R8G8B8A8_UNORM.as_raw()
    ));
    assert_eq!(
        dst,
        [
            30, 20, 10, 255, 60, 50, 40, 128, 90, 80, 70, 200, 120, 110, 100, 255
        ]
    );

    // f16 special values: negative (-1.0 -> 0), +Inf (0x7C00 -> 255), NaN (0x7E00 -> 0), 1.0 (0x3C00 -> 255)
    let mut f16_px = Vec::new();
    for bits in [0xBC00u16, 0x7C00u16, 0x7E00u16, 0x3C00u16] {
        f16_px.extend_from_slice(&bits.to_le_bytes());
    }
    let mut f16_dst = [0u8; 4];
    assert!(pixels::copy_rows_format_to_bgra(
        &f16_px,
        8,
        &mut f16_dst,
        4,
        1,
        1,
        vk::Format::R16G16B16A16_SFLOAT.as_raw()
    ));
    // dst order is [B=NaN->0, G=+Inf->255, R=-1.0->0, A=1.0->255]
    assert_eq!(f16_dst, [0, 255, 0, 255]);
}
