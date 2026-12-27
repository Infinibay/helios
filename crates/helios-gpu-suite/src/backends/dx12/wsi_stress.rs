//! DX12 Core Smoke, Swapchain WSI (`FLIP_DISCARD`, `ResizeBuffers`, Waitable Latency, Recreate)
//! and Resource/Command-List/Queue Stress & Churn (20 tests).

use super::ffi::*;
use super::fixture::*;
use super::{animated_bar_rect, animated_frame_colors, fill_deterministic_pattern, format_hresult};
use crate::backends::{run_case, CaseOutcome};
use crate::crc::{crc32, inspect_rgba_frame, verify_frame_change};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use crate::win32_window::TestWindow;
use std::time::Instant;

const API: &str = "dx12";

pub const TEST_NAMES: &[&str] = &[
    // Core & Legacy + Swapchain WSI (12)
    "dx12_device_and_queues",
    "dx12_upload_readback_and_fence",
    "dx12_graphics_rtt_crc",
    "dx12_swapchain_present",
    "dx12_swapchain_resize",
    "dx12_wsi_flip_discard_bufcount_2",
    "dx12_wsi_flip_discard_bufcount_3",
    "dx12_wsi_resize_6_resolutions",
    "dx12_wsi_frame_latency_waitable_object",
    "dx12_wsi_swapchain_recreate_5x",
    "dx12_wsi_swapchain_draw_triangle_present",
    "dx12_swapchain_present_stress",
    // Stress & Churn (8)
    "dx12_stress_buffer_churn_250x",
    "dx12_stress_heap_placed_churn_100x",
    "dx12_stress_pso_create_destroy_100x",
    "dx12_stress_200_cmdlist_burst",
    "dx12_stress_descriptor_heap_churn_100x",
    "dx12_stress_multi_queue_sustained_40x",
    "dx12_stress_texture_churn_100x",
    "dx12_stress_fence_storm_200x",
];

pub fn run_all(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle, out: &mut Vec<TestResult>) {
    macro_rules! case {
        ($name:expr, $f:expr) => {
            if let Some(res) = run_case(API, $name, cfg, wd, |c, w| match $f(fx, c, w) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }) {
                out.push(res);
            }
        };
    }

    case!("dx12_device_and_queues", test_device_and_queues);
    if let Some(res) = run_case(API, "dx12_upload_readback_and_fence", cfg, wd, |_, w| {
        test_upload_readback_and_fence(fx, w)
    }) {
        out.push(res);
    }
    if let Some(res) = run_case(API, "dx12_graphics_rtt_crc", cfg, wd, |c, w| {
        test_graphics_rtt_crc(fx, c, w)
    }) {
        out.push(res);
    }
    case!("dx12_swapchain_present", test_swapchain_present);
    case!("dx12_swapchain_resize", test_swapchain_resize);
    case!("dx12_wsi_flip_discard_bufcount_2", test_wsi_flip_discard_2);
    case!("dx12_wsi_flip_discard_bufcount_3", test_wsi_flip_discard_3);
    case!("dx12_wsi_resize_6_resolutions", test_wsi_resize_6_resolutions);
    case!("dx12_wsi_frame_latency_waitable_object", test_wsi_frame_latency_waitable);
    case!("dx12_wsi_swapchain_recreate_5x", test_wsi_swapchain_recreate_5x);
    case!("dx12_wsi_swapchain_draw_triangle_present", test_wsi_draw_triangle_present);
    if let Some(res) = run_case(API, "dx12_swapchain_present_stress", cfg, wd, |c, w| {
        test_swapchain_present_stress(fx, c, w)
    }) {
        out.push(res);
    }

    case!("dx12_stress_buffer_churn_250x", test_stress_buffer_churn_250x);
    case!("dx12_stress_heap_placed_churn_100x", test_stress_heap_placed_churn_100x);
    case!("dx12_stress_pso_create_destroy_100x", test_stress_pso_churn_100x);
    case!("dx12_stress_200_cmdlist_burst", test_stress_200_cmdlist_burst);
    case!("dx12_stress_descriptor_heap_churn_100x", test_stress_desc_heap_churn_100x);
    case!("dx12_stress_multi_queue_sustained_40x", test_stress_multi_queue_40x);
    case!("dx12_stress_texture_churn_100x", test_stress_texture_churn_100x);
    case!("dx12_stress_fence_storm_200x", test_stress_fence_storm_200x);
}

// ---- Swapchain helpers ----

fn create_swapchain3(
    fx: &Dx12Fixture,
    hwnd: Hwnd,
    w: u32,
    h: u32,
    buffer_count: u32,
    flags: u32,
) -> Result<ComPtr<TagDxgiSwapChain3>, String> {
    if !fx.has_factory2 {
        return Err("IDXGIFactory2 (CreateSwapChainForHwnd) unavailable".to_string());
    }
    let desc = DxgiSwapChainDesc1 {
        width: w,
        height: h,
        format: DXGI_FORMAT_B8G8R8A8_UNORM,
        stereo: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        buffer_count,
        scaling: DXGI_SCALING_STRETCH,
        swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
        flags,
    };
    let sc1 = fx
        .factory
        .create_swap_chain_for_hwnd(&fx.direct_queue, hwnd, &desc)
        .map_err(|hr| format!("CreateSwapChainForHwnd({w}x{h} x{buffer_count}) failed: {}", format_hresult(hr)))?;
    let _ = fx.factory.make_window_association(hwnd, DXGI_MWA_NO_ALT_ENTER);
    let sc3 = sc1
        .query_interface::<TagDxgiSwapChain3>(&IID_IDXGISWAPCHAIN3)
        .map_err(|hr| format!("QueryInterface(IDXGISwapChain3) failed: {}", format_hresult(hr)))?;
    Ok(sc3)
}

fn acquire_sc_backbuffers(
    fx: &Dx12Fixture,
    sc3: &ComPtr<TagDxgiSwapChain3>,
    count: usize,
    rtv_base_slot: usize,
) -> Result<Vec<ComPtr<TagD3d12Resource>>, String> {
    let mut bufs = Vec::with_capacity(count);
    for i in 0..count {
        let b = sc3
            .get_buffer(i as u32)
            .map_err(|hr| format!("GetBuffer({i}) failed: {}", format_hresult(hr)))?;
        fx.device.create_render_target_view(&b, None, fx.rtv_cpu(rtv_base_slot + i));
        bufs.push(b);
    }
    Ok(bufs)
}

// ============================================================================
// 1. Core Smoke & Swapchain WSI (12 tests)
// ============================================================================

fn test_device_and_queues(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let removed = fx.device.get_device_removed_reason();
    if removed < 0 {
        return Err(format!("device removed: {}", format_hresult(removed)));
    }
    // Round-trip fence signal on all 3 queues (DIRECT, COMPUTE, COPY).
    fx.signal_and_wait_queue(&fx.direct_queue, "verify_direct_queue", 0, wd)?;
    fx.signal_and_wait_queue(&fx.compute_queue, "verify_compute_queue", 0, wd)?;
    fx.signal_and_wait_queue(&fx.copy_queue, "verify_copy_queue", 0, wd)?;
    let sw_tag = if fx.is_software_adapter { " [SOFTWARE/WARP]" } else { "" };
    Ok(format!(
        "adapter='{}'{sw_tag} fl={} queues=DIRECT+COMPUTE+COPY d3d12={} dxgi={}",
        fx.adapter_name, fx.feature_level_name, fx.d3d12_path, fx.dxgi_path
    ))
}

fn test_upload_readback_and_fence(fx: &Dx12Fixture, wd: &WatchdogHandle) -> CaseOutcome {
    const BUF_SIZE: usize = 4 * 1024 * 1024;
    let res = (|| -> Result<(u32, u32), String> {
        let up = fx.create_buffer(D3D12_HEAP_TYPE_UPLOAD, BUF_SIZE as u64, 0, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let gpu = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, BUF_SIZE as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, BUF_SIZE as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let zero = D3d12Range { begin: 0, end: 0 };
        let expected_crc = {
            let p = up.map(Some(&zero)).map_err(format_hresult)?;
            // SAFETY: Valid 4 MiB mapped UPLOAD buffer.
            let sl = unsafe { std::slice::from_raw_parts_mut(p, BUF_SIZE) };
            fill_deterministic_pattern(sl, 0xD312_2026);
            let c = crc32(sl);
            up.unmap(None);
            c
        };
        fx.reset_direct()?;
        fx.direct_list.copy_buffer_region(&gpu, 0, &up, 0, BUF_SIZE as u64);
        fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        fx.direct_list.copy_buffer_region(&rb, 0, &gpu, 0, BUF_SIZE as u64);
        fx.close_and_exec_direct(wd, "upload_readback_4mb")?;

        let full = D3d12Range { begin: 0, end: BUF_SIZE };
        let actual_crc = {
            let p = rb.map(Some(&full)).map_err(format_hresult)?;
            // SAFETY: Valid 4 MiB mapped READBACK buffer after fence wait.
            let sl = unsafe { std::slice::from_raw_parts(p, BUF_SIZE) };
            let c = crc32(sl);
            rb.unmap(Some(&zero));
            c
        };
        Ok((expected_crc, actual_crc))
    })();

    match res {
        Ok((exp, act)) if exp == act => CaseOutcome::Pass(TestMetrics {
            crc32: Some(act),
            vram_mb: Some(fx.vram_mb),
            notes: format!("4 MiB UPLOAD->DEFAULT->READBACK exact match crc=0x{act:08X}"),
            ..TestMetrics::default()
        }),
        Ok((exp, act)) => CaseOutcome::Fail {
            error: format!("4 MiB CRC mismatch: expected=0x{exp:08X} actual=0x{act:08X}"),
            metrics: TestMetrics {
                crc32: Some(act),
                vram_mb: Some(fx.vram_mb),
                ..TestMetrics::default()
            },
        },
        Err(e) => fx.fail(e),
    }
}

fn test_graphics_rtt_crc(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let width = cfg.width.clamp(64, 1920);
    let height = cfg.height.clamp(64, 1080);
    let r = (|| -> Result<(u32, u32, u32), String> {
        let rt_desc = tex2d_desc(width, height, DXGI_FORMAT_B8G8R8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
        fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

        let mut checks = Vec::with_capacity(2);
        let mut pitch = 0u32;
        for frame_idx in 1u64..=2 {
            wd.beat("rtt_record", frame_idx);
            let (bg, bar) = animated_frame_colors(frame_idx * 37);
            let (left, top, right, bottom) = animated_bar_rect(frame_idx * 5, width, height);
            let rect = D3d12Rect { left, top, right, bottom };
            fx.reset_direct()?;
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &bg, None);
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &bar, Some(&rect));
            fx.close_and_exec_direct(wd, "rtt_exec")?;

            let (pix, lay) = fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
            pitch = lay.footprint.row_pitch;
            checks.push(inspect_rgba_frame(&pix, width, height, pitch as usize));
        }
        verify_frame_change(&checks[0], &checks[1], true)?;
        Ok((checks[0].crc32, checks[1].crc32, pitch))
    })();

    match r {
        Ok((c0, c1, pitch)) => CaseOutcome::Pass(TestMetrics {
            frames: 2,
            crc32: Some(c1),
            unique_frames: 2,
            vram_mb: Some(fx.vram_mb),
            notes: format!("{width}x{height} BGRA8 pitch={pitch} f1=0x{c0:08X} f2=0x{c1:08X}"),
            ..TestMetrics::default()
        }),
        Err(e) => fx.fail(e),
    }
}

fn run_flip_discard_test(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    buf_count: usize,
    frames: u64,
    w: u32,
    h: u32,
) -> Result<String, String> {
    let mut win = TestWindow::new("Helios DX12 WSI", w, h, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let cw = win.width();
    let ch = win.height();
    let sc3 = create_swapchain3(fx, win.hwnd(), cw, ch, buf_count as u32, 0)?;
    let backbuffers = acquire_sc_backbuffers(fx, &sc3, buf_count, 8)?;

    let mut seen_indices = vec![false; buf_count];
    for frame in 0..frames {
        wd.beat("wsi_present", frame);
        let _ = win.pump_messages();
        let idx = sc3.get_current_back_buffer_index() as usize;
        if idx >= buf_count {
            return Err(format!("GetCurrentBackBufferIndex={idx} >= buf_count={buf_count}"));
        }
        seen_indices[idx] = true;

        let (bg, bar) = animated_frame_colors(frame * 7);
        let (l, t, r, b) = animated_bar_rect(frame, cw, ch);
        let rect = D3d12Rect { left: l, top: t, right: r, bottom: b };
        fx.reset_direct()?;
        fx.direct_list.resource_barrier_transition(&backbuffers[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bar, Some(&rect));
        fx.direct_list.resource_barrier_transition(&backbuffers[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        if fx.direct_list.close() < 0 {
            return Err("Close failed".to_string());
        }
        fx.direct_queue.execute_command_list(&fx.direct_list);
        let hr = sc3.present(0, 0);
        if hr < 0 {
            return Err(format!("Present failed at frame {frame}: {}", format_hresult(hr)));
        }
        fx.signal_and_wait_queue(&fx.direct_queue, "wsi_wait", frame, wd)?;
    }
    drop(backbuffers);
    drop(sc3);

    let unique_seen = seen_indices.iter().filter(|&&x| x).count();
    if unique_seen < buf_count {
        return Err(format!("backbuffer index did not cycle all {buf_count} slots (seen={unique_seen})"));
    }
    Ok(format!("FLIP_DISCARD BufferCount={buf_count} presented {frames} frames, cycled all {unique_seen}/{buf_count} indices"))
}

fn test_swapchain_present(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    run_flip_discard_test(fx, wd, 3, 18, 640, 480)
}

fn test_swapchain_resize(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let mut win = TestWindow::new("Helios DX12 Resize", 640, 480, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let sc3 = create_swapchain3(fx, win.hwnd(), 640, 480, 3, 0)?;
    let mut bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;

    for (step, &(w, h)) in [(640u32, 480u32), (1280, 720), (800, 600)].iter().enumerate() {
        wd.beat("resize_step", step as u64);
        if step > 0 {
            fx.signal_and_wait_queue(&fx.direct_queue, "resize_drain", step as u64, wd)?;
            bbs.clear();
            let _ = win.resize(w, h);
            let hr = sc3.resize_buffers(3, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
            if hr < 0 {
                return Err(format!("ResizeBuffers({w}x{h}) failed: {}", format_hresult(hr)));
            }
            bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;
        }
        for f in 0..4u64 {
            let _ = win.pump_messages();
            let idx = sc3.get_current_back_buffer_index() as usize;
            let (bg, _) = animated_frame_colors((step as u64) * 30 + f);
            fx.reset_direct()?;
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
            fx.direct_list.close();
            fx.direct_queue.execute_command_list(&fx.direct_list);
            let hr = sc3.present(0, 0);
            if hr < 0 {
                return Err(format!("Present({w}x{h}) failed: {}", format_hresult(hr)));
            }
            fx.signal_and_wait_queue(&fx.direct_queue, "resize_present_wait", f, wd)?;
        }
    }
    drop(bbs);
    drop(sc3);
    Ok("swapchain resize 640x480 -> 1280x720 -> 800x600 verified".to_string())
}

fn test_wsi_flip_discard_2(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    run_flip_discard_test(fx, wd, 2, 16, 640, 480)
}

fn test_wsi_flip_discard_3(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    run_flip_discard_test(fx, wd, 3, 24, 640, 480)
}

fn test_wsi_resize_6_resolutions(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let resolutions = [
        (640u32, 480u32),
        (1280, 720),
        (1920, 1080),
        (2560, 1440),
        (800, 600),
        (1920, 1080),
    ];
    let mut win = TestWindow::new("Helios DX12 Resize6", 640, 480, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let sc3 = create_swapchain3(fx, win.hwnd(), 640, 480, 3, 0)?;
    let mut bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;

    for (step, &(w, h)) in resolutions.iter().enumerate() {
        wd.beat("resize_6_matrix", step as u64);
        if step > 0 {
            fx.signal_and_wait_queue(&fx.direct_queue, "resize6_drain", step as u64, wd)?;
            bbs.clear();
            let _ = win.resize(w.min(1920), h.min(1080));
            let hr = sc3.resize_buffers(3, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
            if hr < 0 {
                return Err(format!("ResizeBuffers({w}x{h}) step {step} failed: {}", format_hresult(hr)));
            }
            bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;
        }
        for f in 0..3u64 {
            let _ = win.pump_messages();
            let idx = sc3.get_current_back_buffer_index() as usize;
            let (bg, _) = animated_frame_colors((step as u64) * 20 + f);
            fx.reset_direct()?;
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
            fx.direct_list.close();
            fx.direct_queue.execute_command_list(&fx.direct_list);
            let hr = sc3.present(0, 0);
            if hr < 0 {
                return Err(format!("Present({w}x{h}) failed: {}", format_hresult(hr)));
            }
            fx.signal_and_wait_queue(&fx.direct_queue, "resize6_wait", f, wd)?;
        }
    }
    drop(bbs);
    drop(sc3);
    Ok("ResizeBuffers across 6 resolutions (640x480..2560x1440..1920x1080) verified".to_string())
}

fn test_wsi_frame_latency_waitable(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let mut win = TestWindow::new("Helios DX12 Waitable", 640, 480, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let cw = win.width();
    let ch = win.height();
    let sc3 = create_swapchain3(
        fx,
        win.hwnd(),
        cw,
        ch,
        3,
        DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT,
    )?;
    let hr = sc3.set_maximum_frame_latency(2);
    if hr < 0 {
        return Err(format!("SetMaximumFrameLatency(2) failed: {}", format_hresult(hr)));
    }
    let waitable = sc3
        .get_frame_latency_waitable_object()
        .ok_or_else(|| "GetFrameLatencyWaitableObject returned NULL".to_string())?;
    let bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;
    let timeout = fence_timeout_ms(wd);

    for f in 0..12u64 {
        wd.beat("waitable_latency", f);
        let _ = win.pump_messages();
        // SAFETY: Valid Win32 waitable latency object handle with bounded timeout.
        let rc = unsafe { WaitForSingleObject(waitable.handle(), timeout) };
        if rc != WAIT_OBJECT_0 {
            return Err(format!("WaitForSingleObject(frame latency) failed at frame {f}: 0x{rc:08X}"));
        }
        let idx = sc3.get_current_back_buffer_index() as usize;
        let (bg, _) = animated_frame_colors(f * 11);
        fx.reset_direct()?;
        fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
        fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        fx.direct_list.close();
        fx.direct_queue.execute_command_list(&fx.direct_list);
        let hr = sc3.present(0, 0);
        if hr < 0 {
            return Err(format!("Present(waitable) failed at frame {f}: {}", format_hresult(hr)));
        }
        fx.signal_and_wait_queue(&fx.direct_queue, "waitable_fence", f, wd)?;
    }

    drop(bbs);
    drop(waitable);
    drop(sc3);
    Ok("FRAME_LATENCY_WAITABLE_OBJECT + SetMaximumFrameLatency(2) verified across 12 frames".to_string())
}

fn test_wsi_swapchain_recreate_5x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let mut win = TestWindow::new("Helios DX12 Recreate5x", 640, 480, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let cw = win.width();
    let ch = win.height();

    for cycle in 0..5u64 {
        wd.beat("sc_recreate", cycle);
        let sc3 = create_swapchain3(fx, win.hwnd(), cw, ch, 2, 0)?;
        let bbs = acquire_sc_backbuffers(fx, &sc3, 2, 8)?;
        for f in 0..4u64 {
            let _ = win.pump_messages();
            let idx = sc3.get_current_back_buffer_index() as usize;
            let (bg, _) = animated_frame_colors(cycle * 40 + f * 5);
            fx.reset_direct()?;
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
            fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
            fx.direct_list.close();
            fx.direct_queue.execute_command_list(&fx.direct_list);
            let hr = sc3.present(0, 0);
            if hr < 0 {
                return Err(format!("recreate cycle {cycle} frame {f} Present failed: {}", format_hresult(hr)));
            }
            fx.signal_and_wait_queue(&fx.direct_queue, "sc_recreate_wait", cycle * 4 + f, wd)?;
        }
        drop(bbs);
        drop(sc3);
    }
    Ok("sequential swapchain create -> present -> drain -> destroy 5x verified".to_string())
}

fn test_wsi_draw_triangle_present(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let params = [root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_ALL)];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_B8G8R8A8_UNORM);
    let pso = fx.create_graphics_pso(&pdesc)?;

    let mut win = TestWindow::new("Helios DX12 DrawPresent", 640, 480, false)
        .map_err(|e| format!("TestWindow::new failed: {e}"))?;
    let cw = win.width();
    let ch = win.height();
    let sc3 = create_swapchain3(fx, win.hwnd(), cw, ch, 3, 0)?;
    let bbs = acquire_sc_backbuffers(fx, &sc3, 3, 8)?;

    for f in 0..12u64 {
        wd.beat("wsi_draw_tri", f);
        let _ = win.pump_messages();
        let idx = sc3.get_current_back_buffer_index() as usize;
        let (bg, bar) = animated_frame_colors(f * 13);
        let shift = -0.6 + (f as f32) * 0.1;
        let consts: [f32; 12] = [shift, -0.5, shift + 0.4, 0.5, bar[0], bar[1], bar[2], 1.0, 0.5, 0.0, 0.0, 0.0];

        fx.reset_direct()?;
        fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + idx), &bg, None);
        fx.direct_list.set_graphics_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        fx.direct_list.set_graphics_root_32bit_constants(0, bytemuck::cast_slice(&consts), 0);
        fx.direct_list.rs_set_viewports(&[viewport(cw, ch)]);
        fx.direct_list.rs_set_scissor_rects(&[scissor_rect(cw, ch)]);
        fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(8 + idx)], None);
        fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        fx.direct_list.draw_instanced(6, 1, 0, 0);
        fx.direct_list.resource_barrier_transition(&bbs[idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        fx.direct_list.close();
        fx.direct_queue.execute_command_list(&fx.direct_list);
        let hr = sc3.present(0, 0);
        if hr < 0 {
            return Err(format!("Present(draw) failed at frame {f}: {}", format_hresult(hr)));
        }
        fx.signal_and_wait_queue(&fx.direct_queue, "wsi_draw_wait", f, wd)?;
    }
    drop(bbs);
    drop(sc3);
    Ok("12-frame HLSL shader draw + swapchain Present verified".to_string())
}

fn test_swapchain_present_stress(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    const BUFFER_COUNT: usize = 3;
    let fail = |error: String, frame_times: &[f64]| {
        let (fps, p50_ms, p99_ms) = compute_frame_stats(frame_times);
        CaseOutcome::Fail {
            error,
            metrics: TestMetrics {
                frames: frame_times.len() as u64,
                fps,
                p50_ms,
                p99_ms,
                vram_mb: Some(fx.vram_mb),
                notes: format!("adapter='{}'", fx.adapter_name),
                ..TestMetrics::default()
            },
        }
    };

    let mut win = match TestWindow::new("Helios GPU Suite - DX12 Stress", cfg.width, cfg.height, cfg.fullscreen) {
        Ok(w) => w,
        Err(e) => return fail(format!("TestWindow::new failed: {e}"), &[]),
    };
    let mut cur_w = win.width();
    let mut cur_h = win.height();
    let sc3 = match create_swapchain3(fx, win.hwnd(), cur_w, cur_h, BUFFER_COUNT as u32, 0) {
        Ok(s) => s,
        Err(e) => return fail(e, &[]),
    };
    let mut backbuffers = match acquire_sc_backbuffers(fx, &sc3, BUFFER_COUNT, 8) {
        Ok(b) => b,
        Err(e) => return fail(e, &[]),
    };

    let mut allocators = Vec::with_capacity(BUFFER_COUNT);
    for i in 0..BUFFER_COUNT {
        match fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT) {
            Ok(a) => allocators.push(a),
            Err(hr) => return fail(format!("CreateCommandAllocator({i}) failed: {}", format_hresult(hr)), &[]),
        }
    }

    let total_frames = cfg.effective_frames(500) as u64;
    let mut frame_times_ms = Vec::with_capacity(total_frames as usize);
    let mut fence_values = [0u64; BUFFER_COUNT];
    let mut last_fence = 0u64;
    let mut resizes_done = 0u32;

    for frame in 0..total_frames {
        if cfg.stream_stress && total_frames >= 300 {
            let resize_target = if frame == 150 && (cur_w != 1280 || cur_h != 720) {
                Some((1280u32, 720u32))
            } else if frame == 300 && (cur_w != cfg.width || cur_h != cfg.height) {
                Some((cfg.width, cfg.height))
            } else {
                None
            };
            if let Some((nw, nh)) = resize_target {
                if last_fence > 0 {
                    if let Err(e) = fx.wait_shared_fence(last_fence, "stress_resize_drain", frame, wd) {
                        return fail(e, &frame_times_ms);
                    }
                }
                backbuffers.clear();
                fence_values = [last_fence; BUFFER_COUNT];
                let _ = win.resize(nw, nh);
                cur_w = win.width();
                cur_h = win.height();
                let hr = sc3.resize_buffers(BUFFER_COUNT as u32, cur_w, cur_h, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
                if hr < 0 {
                    return fail(format!("ResizeBuffers({cur_w}x{cur_h}) failed: {}", format_hresult(hr)), &frame_times_ms);
                }
                backbuffers = match acquire_sc_backbuffers(fx, &sc3, BUFFER_COUNT, 8) {
                    Ok(b) => b,
                    Err(e) => return fail(e, &frame_times_ms),
                };
                resizes_done += 1;
            }
        }

        let t0 = Instant::now();
        wd.beat("stress_present", frame);
        let _ = win.pump_messages();
        let bb_idx = sc3.get_current_back_buffer_index() as usize;
        if bb_idx >= BUFFER_COUNT {
            return fail(format!("GetCurrentBackBufferIndex out of range: {bb_idx}"), &frame_times_ms);
        }
        if fence_values[bb_idx] > 0 {
            if let Err(e) = fx.wait_shared_fence(fence_values[bb_idx], "stress_slot_wait", frame, wd) {
                return fail(e, &frame_times_ms);
            }
        }
        if allocators[bb_idx].reset() < 0 || fx.direct_list.reset(&allocators[bb_idx], None) < 0 {
            return fail(format!("Reset failed at frame {frame}"), &frame_times_ms);
        }
        fx.direct_list.resource_barrier_transition(&backbuffers[bb_idx], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
        let (bg, bar) = animated_frame_colors(frame);
        let (l, t, r, b) = animated_bar_rect(frame, cur_w, cur_h);
        let rect = D3d12Rect { left: l, top: t, right: r, bottom: b };
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + bb_idx), &bg, None);
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(8 + bb_idx), &bar, Some(&rect));
        fx.direct_list.resource_barrier_transition(&backbuffers[bb_idx], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
        if fx.direct_list.close() < 0 {
            return fail(format!("Close failed at frame {frame}"), &frame_times_ms);
        }
        fx.direct_queue.execute_command_list(&fx.direct_list);
        let hr = sc3.present(0, 0);
        if hr < 0 {
            let extra = if hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET {
                format!(", removed={}", format_hresult(fx.device.get_device_removed_reason()))
            } else {
                String::new()
            };
            return fail(format!("Present failed at frame {frame}: {}{extra}", format_hresult(hr)), &frame_times_ms);
        }
        let fv = fx.next_fence_value();
        let hr = fx.direct_queue.signal(&fx.fence, fv);
        if hr < 0 {
            return fail(format!("Signal failed at frame {frame}: {}", format_hresult(hr)), &frame_times_ms);
        }
        fence_values[bb_idx] = fv;
        last_fence = fv;
        frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    if last_fence > 0 {
        if let Err(e) = fx.wait_shared_fence(last_fence, "stress_drain_final", total_frames, wd) {
            return fail(e, &frame_times_ms);
        }
    }
    drop(backbuffers);
    drop(sc3);

    let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
    CaseOutcome::Pass(TestMetrics {
        frames: total_frames,
        fps,
        p50_ms,
        p99_ms,
        unique_frames: total_frames.min(u32::MAX as u64) as u32,
        vram_mb: Some(fx.vram_mb),
        notes: format!("{cur_w}x{cur_h} FLIP_DISCARD x{BUFFER_COUNT} resizes={resizes_done}"),
        ..TestMetrics::default()
    })
}

// ============================================================================
// 2. Stress & Churn Tests (8 tests)
// ============================================================================

fn test_stress_buffer_churn_250x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    // 250 cycles in 10 batches of 25: create UPLOAD+DEFAULT+READBACK (4KB), copy, verify CRC, drop!
    const BATCHES: usize = 10;
    const PER_BATCH: usize = 25;
    const SZ: usize = 4096;

    for b in 0..BATCHES {
        wd.beat("buf_churn_250x", (b * PER_BATCH) as u64);
        let mut ups = Vec::with_capacity(PER_BATCH);
        let mut gpus = Vec::with_capacity(PER_BATCH);
        let mut rbs = Vec::with_capacity(PER_BATCH);
        let mut crcs = Vec::with_capacity(PER_BATCH);
        let mut tmp = vec![0u8; SZ];

        for i in 0..PER_BATCH {
            let id = (b * PER_BATCH + i) as u32;
            fill_deterministic_pattern(&mut tmp, 0xB0F0_0000 + id);
            crcs.push(crc32(&tmp));
            ups.push(fx.create_upload_buffer_with_bytes(&tmp)?);
            gpus.push(fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
            rbs.push(fx.create_buffer(D3D12_HEAP_TYPE_READBACK, SZ as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
        }

        fx.reset_direct()?;
        for i in 0..PER_BATCH {
            fx.direct_list.copy_buffer_region(&gpus[i], 0, &ups[i], 0, SZ as u64);
            fx.direct_list.resource_barrier_transition(&gpus[i], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            fx.direct_list.copy_buffer_region(&rbs[i], 0, &gpus[i], 0, SZ as u64);
        }
        fx.close_and_exec_direct(wd, "buf_churn_batch")?;

        for i in 0..PER_BATCH {
            let got = crc32(&fx.read_readback_buffer(&rbs[i], SZ)?);
            if got != crcs[i] {
                return Err(format!("buffer churn cycle {} CRC mismatch", b * PER_BATCH + i));
            }
        }
        // All 75 COM resources dropped here!
    }
    Ok("250x buffer create->copy->verify->destroy churn passed".to_string())
}

fn test_stress_heap_placed_churn_100x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    const BATCHES: usize = 10;
    const PER_BATCH: usize = 10;
    let bdesc = buffer_desc(4096, 0);

    for b in 0..BATCHES {
        wd.beat("heap_churn_100x", (b * PER_BATCH) as u64);
        let mut heaps = Vec::with_capacity(PER_BATCH);
        let mut placed = Vec::with_capacity(PER_BATCH);
        let mut ups = Vec::with_capacity(PER_BATCH);
        let mut rbs = Vec::with_capacity(PER_BATCH);
        let mut crcs = Vec::with_capacity(PER_BATCH);
        let mut pat = vec![0u8; 4096];

        for i in 0..PER_BATCH {
            let id = (b * PER_BATCH + i) as u32;
            fill_deterministic_pattern(&mut pat, 0x4EA9_0000 + id);
            crcs.push(crc32(&pat));
            let h = fx.device.create_heap(&D3d12HeapDesc {
                size_in_bytes: 65536,
                properties: heap_props(D3D12_HEAP_TYPE_DEFAULT),
                alignment: 65536,
                flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            }).map_err(|hr| format!("CreateHeap churn {id} failed: {}", format_hresult(hr)))?;
            let r = fx.device.create_placed_resource(&h, 0, &bdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)
                .map_err(|hr| format!("CreatePlacedResource churn {id} failed: {}", format_hresult(hr)))?;
            ups.push(fx.create_upload_buffer_with_bytes(&pat)?);
            rbs.push(fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 4096, 0, D3D12_RESOURCE_STATE_COPY_DEST)?);
            placed.push(r);
            heaps.push(h);
        }

        fx.reset_direct()?;
        for i in 0..PER_BATCH {
            fx.direct_list.copy_buffer_region(&placed[i], 0, &ups[i], 0, 4096);
            fx.direct_list.resource_barrier_transition(&placed[i], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
            fx.direct_list.copy_buffer_region(&rbs[i], 0, &placed[i], 0, 4096);
        }
        fx.close_and_exec_direct(wd, "heap_churn_batch")?;

        for i in 0..PER_BATCH {
            if crc32(&fx.read_readback_buffer(&rbs[i], 4096)?) != crcs[i] {
                return Err(format!("heap placed churn {} mismatch", b * PER_BATCH + i));
            }
        }
        drop(placed);
        drop(heaps);
    }
    Ok("100x CreateHeap + CreatePlacedResource create->verify->destroy churn passed".to_string())
}

fn test_stress_pso_churn_100x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let up = fx.create_upload_buffer_with_bytes(&[0u8; 256])?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, 256);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.close_and_exec_direct(wd, "pso_churn_init")?;

    // 10 batches of 10 freshly created & dropped PSOs, each incrementing uav -> final count == 100!
    for b in 0..10u64 {
        wd.beat("pso_churn_100x", b * 10);
        let mut psos = Vec::with_capacity(10);
        for _ in 0..10 {
            psos.push(fx.create_compute_pso(&rs, &cs)?);
        }
        fx.reset_direct()?;
        fx.direct_list.set_compute_root_signature(&rs);
        fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
        for p in &psos {
            fx.direct_list.set_pipeline_state(p);
            fx.direct_list.dispatch(1, 1, 1);
            fx.direct_list.resource_barrier_uav(Some(&uav));
        }
        fx.close_and_exec_direct(wd, "pso_churn_exec")?;
        drop(psos);
    }

    fx.reset_direct()?;
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, 256);
    fx.close_and_exec_direct(wd, "pso_churn_rb")?;

    let out = fx.read_readback_buffer(&rb, 256)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words.iter().any(|&v| v != 100) {
        return Err(format!("PSO churn 100x counter mismatch: got[0]={}", words[0]));
    }
    Ok("100x Compute PSO create->execute->destroy churn verified (exact count == 100)".to_string())
}

fn test_stress_200_cmdlist_burst(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    const TOTAL_LISTS: usize = 200;
    const BATCH: usize = 50;
    let rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let up = fx.create_upload_buffer_with_bytes(&[0u8; 256])?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&uav, 0, &up, 0, 256);
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    fx.close_and_exec_direct(wd, "burst_200_init")?;

    for batch_idx in 0..(TOTAL_LISTS / BATCH) {
        wd.beat("cmdlist_burst_200", (batch_idx * BATCH) as u64);
        let mut allocs = Vec::with_capacity(BATCH);
        let mut lists = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let a = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
            let l = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a).map_err(format_hresult)?;
            l.set_compute_root_signature(&rs);
            l.set_pipeline_state(&pso);
            l.set_compute_root_uav(0, uav.get_gpu_virtual_address());
            l.dispatch(1, 1, 1);
            l.resource_barrier_uav(Some(&uav));
            if l.close() < 0 {
                return Err("burst cmdlist close failed".to_string());
            }
            allocs.push(a);
            lists.push(l);
        }
        let raw: Vec<_> = lists.iter().map(|l| l.as_ptr()).collect();
        fx.direct_queue.execute_command_lists_raw(&raw);
        fx.signal_and_wait_queue(&fx.direct_queue, "burst_200_wait", batch_idx as u64, wd)?;
    }

    fx.reset_direct()?;
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, 256);
    fx.close_and_exec_direct(wd, "burst_200_rb")?;

    let out = fx.read_readback_buffer(&rb, 256)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words.iter().any(|&v| v != TOTAL_LISTS as u32) {
        return Err(format!("200-cmdlist burst mismatch: expected=200 got[0]={}", words[0]));
    }
    Ok("200-command-list burst (4x50 ExecuteCommandLists) verified exact count == 200".to_string())
}

fn test_stress_desc_heap_churn_100x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL: &str = r#"
    StructuredBuffer<uint> gIn : register(t0);
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut[0] = gIn[0] + 1u; }
    "#;
    let range = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [
        root_param_table(&range, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_heap_churn", HLSL, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let src = fx.create_upload_buffer_with_bytes(&41u32.to_le_bytes())?;
    let uav = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let srv_desc = D3d12ShaderResourceViewDesc {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            buffer: D3d12BufferSrv { first_element: 0, num_elements: 1, structure_byte_stride: 4, flags: 0 },
        },
    };

    for b in 0..10u64 {
        wd.beat("desc_heap_churn_100x", b * 10);
        let mut heaps = Vec::with_capacity(10);
        for _ in 0..10 {
            let h = fx.device.create_descriptor_heap(&D3d12DescriptorHeapDesc {
                heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_descriptors: 4,
                flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                node_mask: 0,
            }).map_err(format_hresult)?;
            fx.device.create_shader_resource_view(&src, Some(&srv_desc), h.get_cpu_descriptor_handle_for_heap_start());
            heaps.push(h);
        }
        fx.reset_direct()?;
        fx.direct_list.set_compute_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        fx.direct_list.set_compute_root_uav(1, uav.get_gpu_virtual_address());
        for h in &heaps {
            fx.direct_list.set_descriptor_heaps(&[h]);
            fx.direct_list.set_compute_root_descriptor_table(0, h.get_gpu_descriptor_handle_for_heap_start());
            fx.direct_list.dispatch(1, 1, 1);
            fx.direct_list.resource_barrier_uav(Some(&uav));
        }
        fx.close_and_exec_direct(wd, "desc_heap_churn_exec")?;
        drop(heaps);
    }

    fx.reset_direct()?;
    fx.direct_list.resource_barrier_transition(&uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    fx.direct_list.copy_buffer_region(&rb, 0, &uav, 0, 16);
    fx.close_and_exec_direct(wd, "desc_heap_churn_rb")?;
    let out = fx.read_readback_buffer(&rb, 16)?;
    let val = u32::from_le_bytes([out[0], out[1], out[2], out[3]]);
    if val != 42 {
        return Err(format!("descriptor heap churn readback mismatch: expected=42 got={val}"));
    }
    Ok("100x shader-visible descriptor heap create->bind->dispatch->destroy churn passed".to_string())
}

fn test_stress_multi_queue_40x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    // 40 sustained COPY -> COMPUTE -> DIRECT handoffs accumulating in a shared buffer!
    const ITERS: u32 = 40;
    const ELEMS: u32 = 64;
    let bytes = (ELEMS * 4) as u64;
    let params = [
        root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
        root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
    ];
    let rs = fx.create_root_signature(&params, &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let cs = fx.compile_hlsl("cs_uav_affine", HLSL_CS_UAV_AFFINE, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let up = fx.create_upload_buffer_with_bytes(&vec![0u8; bytes as usize])?;
    let gpu = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let f_copy = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_comp = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let f_dir = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let timeout = fence_timeout_ms(wd);

    // Zero buffer on COPY queue first
    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&gpu, 0, &up, 0, bytes);
    fx.copy_list.close();
    fx.copy_queue.execute_command_list(&fx.copy_list);
    let _ = fx.copy_queue.signal(&f_copy, 1);

    let mut comp_v = 0u64;
    let mut dir_v = 0u64;
    let mut expected = 0u32;

    for i in 1..=ITERS {
        wd.beat("multi_queue_40x", i as u64);
        expected = expected.wrapping_add(1).wrapping_add(2);

        // COMPUTE waits on previous DIRECT (or initial COPY)
        fx.reset_compute()?;
        fx.compute_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        fx.compute_list.set_compute_root_signature(&rs);
        fx.compute_list.set_pipeline_state(&pso);
        fx.compute_list.set_compute_root_32bit_constants(0, &[1, 1, 0, ELEMS], 0);
        fx.compute_list.set_compute_root_uav(1, gpu.get_gpu_virtual_address());
        fx.compute_list.dispatch(1, 1, 1);
        fx.compute_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        fx.compute_list.close();
        if i == 1 {
            let _ = fx.compute_queue.wait(&f_copy, 1);
        } else {
            let _ = fx.compute_queue.wait(&f_dir, dir_v);
        }
        fx.compute_queue.execute_command_list(&fx.compute_list);
        comp_v += 1;
        let _ = fx.compute_queue.signal(&f_comp, comp_v);

        // DIRECT waits on COMPUTE
        fx.reset_direct()?;
        fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        fx.direct_list.set_compute_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        fx.direct_list.set_compute_root_32bit_constants(0, &[1, 2, 0, ELEMS], 0);
        fx.direct_list.set_compute_root_uav(1, gpu.get_gpu_virtual_address());
        fx.direct_list.dispatch(1, 1, 1);
        fx.direct_list.resource_barrier_transition(&gpu, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        fx.direct_list.close();
        let _ = fx.direct_queue.wait(&f_comp, comp_v);
        fx.direct_queue.execute_command_list(&fx.direct_list);
        dir_v += 1;
        let _ = fx.direct_queue.signal(&f_dir, dir_v);

        // Wait so we can reuse the shared allocators safely
        fx.wait_fence_on(&f_dir, &ev, dir_v, timeout, "mq_40_wait", i as u64, wd)?;
    }

    // Readback on COPY queue
    fx.reset_copy()?;
    fx.copy_list.copy_buffer_region(&rb, 0, &gpu, 0, bytes);
    fx.copy_list.close();
    let _ = fx.copy_queue.wait(&f_dir, dir_v);
    fx.copy_queue.execute_command_list(&fx.copy_list);
    fx.signal_and_wait_queue(&fx.copy_queue, "mq_40_rb", 0, wd)?;

    let out = fx.read_readback_buffer(&rb, bytes as usize)?;
    let words: &[u32] = bytemuck::cast_slice(&out);
    if words.iter().any(|&v| v != expected) {
        return Err(format!("40x multi-queue mismatch: expected={expected} got[0]={}", words[0]));
    }
    Ok(format!("40x sustained COPY->COMPUTE->DIRECT handoffs verified (exact sum == {expected})"))
}

fn test_stress_texture_churn_100x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let tdesc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let (lay, _, _, tot) = fx.device.get_copyable_footprints(&tdesc);
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, tot.max(256), 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    for b in 0..10usize {
        wd.beat("tex_churn_100x", (b * 10) as u64);
        let mut texs = Vec::with_capacity(10);
        for i in 0..10usize {
            let t = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
            fx.device.create_render_target_view(&t, None, fx.rtv_cpu(i));
            texs.push(t);
        }
        fx.reset_direct()?;
        for i in 0..10usize {
            let v = ((b * 10 + i + 1) as f32) / 100.0;
            fx.direct_list.clear_render_target_view(fx.rtv_cpu(i), &[v, 0.5, 1.0 - v, 1.0], None);
        }
        // Read back the last texture in each batch to prove GPU executed the clear
        fx.direct_list.resource_barrier_transition(&texs[9], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
        let dst = D3d12TextureCopyLocation {
            resource: rb.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3d12TextureCopyLocationUnion { placed_footprint: lay },
        };
        let src = D3d12TextureCopyLocation {
            resource: texs[9].as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
        };
        fx.direct_list.copy_texture_region(&dst, 0, 0, 0, &src, None);
        fx.close_and_exec_direct(wd, "tex_churn_batch")?;

        let raw = fx.read_readback_buffer(&rb, tot as usize)?;
        let exp_r = ((((b * 10 + 10) as f32) / 100.0) * 255.0).round() as i32;
        if (raw[0] as i32 - exp_r).abs() > 3 {
            return Err(format!("texture churn batch {b} mismatch: expected R~{exp_r}, got {}", raw[0]));
        }
        drop(texs);
    }
    Ok("100x Texture2D RT create->clear->readback->destroy churn passed".to_string())
}

fn test_stress_fence_storm_200x(fx: &Dx12Fixture, _cfg: &SuiteConfig, wd: &WatchdogHandle) -> Result<String, String> {
    let fence = fx.device.create_fence(0, 0).map_err(format_hresult)?;
    let ev = Win32Event::new()?;
    let timeout = fence_timeout_ms(wd);
    let queues = [&fx.direct_queue, &fx.compute_queue, &fx.copy_queue];

    for i in 1u64..=200 {
        wd.beat("fence_storm_200x", i);
        let q = queues[(i as usize) % 3];
        if i > 1 {
            let whr = q.wait(&fence, i - 1);
            if whr < 0 {
                return Err(format!("fence storm wait({}) failed: {}", i - 1, format_hresult(whr)));
            }
        }
        let hr = q.signal(&fence, i);
        if hr < 0 {
            return Err(format!("fence storm signal({i}) failed: {}", format_hresult(hr)));
        }
        if i % 20 == 0 {
            fx.wait_fence_on(&fence, &ev, i, timeout, "fence_storm_wait", i, wd)?;
        }
    }
    let final_v = fence.get_completed_value();
    if final_v != 200 {
        return Err(format!("fence storm final value mismatch: expected=200 got={final_v}"));
    }
    Ok("200x cross-queue fence storm (DIRECT/COMPUTE/COPY) reached exact value 200".to_string())
}
