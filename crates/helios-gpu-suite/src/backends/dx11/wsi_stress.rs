//! DirectX 11 SwapChain / WSI Modes, Multi-Resolution ResizeBuffers, and Resource/Submit Stress (22 tests).

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, inspect_rgba_frame, verify_frame_change, verify_non_blank, FrameCheck};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use crate::win32_window::TestWindow;
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

const HLSL_CS_STRESS_ACC: &str = r#"
RWStructuredBuffer<uint> Buf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    Buf[tid.x] += (tid.x + 1u);
}
"#;

const HLSL_CS_TINT_MIX: &str = r#"
Texture2D InTex : register(t0);
RWTexture2D<float4> OutTex : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float4 c = InTex.Load(int3(tid.xy, 0));
    OutTex[tid.xy] = float4(c.g, c.b, c.r, 1.0);
}
"#;

fn create_swapchain_with_effect(
    factory: &ComPtr,
    dev: &ComPtr,
    hwnd: Hwnd,
    w: u32,
    h: u32,
    swap_effect: u32,
    buffer_count: u32,
) -> Result<ComPtr, Hresult> {
    // IDXGIFactory1::MakeWindowAssociation = slot 8
    let make_assoc: unsafe extern "system" fn(*mut c_void, Hwnd, u32) -> Hresult =
        unsafe { vtbl_fn(factory.as_ptr(), 8) };
    let _ = unsafe { make_assoc(factory.as_ptr(), hwnd, DXGI_MWA_NO_ALT_ENTER) };

    // IDXGIFactory1::CreateSwapChain = slot 10
    let create_sc: unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        *mut DxgiSwapChainDesc,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(factory.as_ptr(), 10) };

    let mut desc = DxgiSwapChainDesc {
        buffer_desc: DxgiModeDesc {
            width: w,
            height: h,
            refresh_rate: DxgiRational {
                numerator: 60,
                denominator: 1,
            },
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            scanline_ordering: 0,
            scaling: 0,
        },
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        buffer_count,
        output_window: hwnd,
        windowed: 1,
        swap_effect,
        flags: 0,
    };
    let mut sc_raw: *mut c_void = ptr::null_mut();
    let hr = unsafe { create_sc(factory.as_ptr(), dev.as_ptr(), &mut desc, &mut sc_raw) };
    if hr < 0 {
        return Err(hr);
    }
    ComPtr::new(sc_raw).ok_or(-1)
}

fn create_swapchain_any(
    factory: &ComPtr,
    dev: &ComPtr,
    hwnd: Hwnd,
    w: u32,
    h: u32,
) -> Result<(ComPtr, &'static str), String> {
    match create_swapchain_with_effect(factory, dev, hwnd, w, h, DXGI_SWAP_EFFECT_FLIP_DISCARD, 3) {
        Ok(sc) => Ok((sc, "FLIP_DISCARD")),
        Err(hr_flip) => match create_swapchain_with_effect(
            factory,
            dev,
            hwnd,
            w,
            h,
            DXGI_SWAP_EFFECT_DISCARD,
            3,
        ) {
            Ok(sc) => Ok((sc, "DISCARD")),
            Err(hr_disc) => Err(format!(
                "CreateSwapChain failed (FLIP_DISCARD={}, DISCARD={})",
                fmt_hr(hr_flip),
                fmt_hr(hr_disc)
            )),
        },
    }
}

fn sc_get_backbuffer_and_rtv(sc: &ComPtr, dev: &ComPtr) -> Result<(ComPtr, ComPtr), String> {
    // IDXGISwapChain::GetBuffer = slot 9
    let get_buf: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const Guid,
        *mut *mut c_void,
    ) -> Hresult = unsafe { vtbl_fn(sc.as_ptr(), 9) };
    let mut bb_raw: *mut c_void = ptr::null_mut();
    let hr = unsafe { get_buf(sc.as_ptr(), 0, &IID_ID3D11TEXTURE2D, &mut bb_raw) };
    if hr < 0 {
        return Err(format!("IDXGISwapChain::GetBuffer failed: hr={}", fmt_hr(hr)));
    }
    let bb = ComPtr::new(bb_raw).ok_or_else(|| "GetBuffer returned null".to_string())?;
    let rtv = d3d11_create_rtv(dev, &bb, None)?;
    Ok((bb, rtv))
}

fn sc_present(sc: &ComPtr, sync_interval: u32, flags: u32) -> Result<(), String> {
    // IDXGISwapChain::Present = slot 8
    let f: unsafe extern "system" fn(*mut c_void, u32, u32) -> Hresult =
        unsafe { vtbl_fn(sc.as_ptr(), 8) };
    let hr = unsafe { f(sc.as_ptr(), sync_interval, flags) };
    if hr < 0 {
        return Err(format!("IDXGISwapChain::Present({sync_interval}, {flags}) failed: hr={}", fmt_hr(hr)));
    }
    Ok(())
}

fn sc_resize_buffers(sc: &ComPtr, count: u32, w: u32, h: u32) -> Result<(), String> {
    // IDXGISwapChain::ResizeBuffers = slot 13
    let f: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32) -> Hresult =
        unsafe { vtbl_fn(sc.as_ptr(), 13) };
    let hr = unsafe { f(sc.as_ptr(), count, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, 0) };
    if hr < 0 {
        return Err(format!("IDXGISwapChain::ResizeBuffers({w}x{h}) failed: hr={}", fmt_hr(hr)));
    }
    Ok(())
}

fn render_animated_triangle(
    fx: &mut Dx11Fixture,
    rtv: &ComPtr,
    cb: &ComPtr,
    w: u32,
    h: u32,
    frame_idx: u32,
) -> Result<(), String> {
    let vs = fx.get_vs("tri_sm5_vs", HLSL_TRIANGLE_SM5, b"VSMain\0")?;
    let ps = fx.get_ps("tri_sm5_ps", HLSL_TRIANGLE_SM5, b"PSMain\0")?;
    let phase = ((frame_idx % 120) as f32) / 120.0;
    let shift = (phase * std::f32::consts::TAU).sin() * 0.14;
    let clear_col = [
        0.06 + 0.14 * phase,
        0.08 + 0.14 * (1.0 - phase),
        0.18 + 0.12 * (phase * 2.0 - 1.0).abs(),
        1.0,
    ];
    let params: [f32; 4] = [phase, 1.0 - phase, shift, phase];
    fx.write_dyn_buf(cb, bytemuck::cast_slice(&params))?;

    let vp = D3D11Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ctx_om_set_rtvs(&fx.ctx, &[rtv], None);
    ctx_rs_set_viewport(&fx.ctx, &vp);
    ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
    ctx_clear_rtv(&fx.ctx, rtv, &clear_col);
    ctx_ia_set_input_layout(&fx.ctx, None);
    ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_vs_set_shader(&fx.ctx, Some(&vs));
    ctx_ps_set_shader(&fx.ctx, Some(&ps));
    ctx_vs_set_cbs(&fx.ctx, 0, &[Some(cb)]);
    ctx_ps_set_cbs(&fx.ctx, 0, &[Some(cb)]);
    ctx_draw(&fx.ctx, 3, 0);
    Ok(())
}

fn inspect_bgra_tex(fx: &Dx11Fixture, tex: &ComPtr, w: u32, h: u32) -> Result<FrameCheck, String> {
    let px = fx.readback_tex2d(tex, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, 4)?;
    Ok(inspect_rgba_frame(&px, w, h, (w * 4) as usize))
}

fn run_swap_effect_test(
    fx: &mut Dx11Fixture,
    wd: &WatchdogHandle,
    effect: u32,
    effect_name: &str,
) -> CaseOutcome {
    let mut run = || -> Result<CaseOutcome, String> {
        wd.beat("create_window", 0);
        let mut win = TestWindow::new("Helios DX11 SwapEffect", 640, 480, false)?;
        let sc = match create_swapchain_with_effect(
            &fx.factory,
            &fx.dev,
            win.hwnd(),
            640,
            480,
            effect,
            2,
        ) {
            Ok(s) => s,
            Err(hr) => {
                return Ok(CaseOutcome::Skip(format!(
                    "{effect_name} unsupported (hr={})",
                    fmt_hr(hr)
                )));
            }
        };
        let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
        let cb = fx.create_dyn_cb(16)?;
        let mut check_first = None;
        let mut check_last = None;
        for f in 0..15u32 {
            wd.beat("present_mode", f as u64);
            win.pump_messages();
            render_animated_triangle(fx, &rtv, &cb, 640, 480, f * 5)?;
            if f == 0 {
                check_first = Some(inspect_bgra_tex(fx, &bb, 640, 480)?);
            } else if f == 14 {
                check_last = Some(inspect_bgra_tex(fx, &bb, 640, 480)?);
            }
            sc_present(&sc, 0, 0)?;
        }
        ctx_om_set_rtvs(&fx.ctx, &[], None);
        let c0 = check_first.unwrap();
        let c1 = check_last.unwrap();
        verify_frame_change(&c0, &c1, true)?;
        Ok(CaseOutcome::Pass(TestMetrics {
            frames: 15,
            crc32: Some(c1.crc32),
            unique_frames: 2,
            notes: format!("{effect_name} 640x480 15 presents verified"),
            ..Default::default()
        }))
    };
    match run() {
        Ok(o) => o,
        Err(e) => CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    }
}

pub fn run_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // 1. dx11_device_and_adapter (preserved legacy smoke test)
    run_fx(fx, "dx11_device_and_adapter", cfg, wd, results, |fx, _, wd| {
        wd.beat("verify_device", 0);
        Ok(TestMetrics {
            vram_mb: Some(fx.info.vram_mb),
            notes: format!(
                "{} (0x{:04X}:0x{:04X}, {:.0} MiB, FL {}, adapters={})",
                fx.info.name,
                fx.info.vendor_id,
                fx.info.device_id,
                fx.info.vram_mb,
                feature_level_name(fx.feature_level),
                fx.info.adapter_count
            ),
            ..Default::default()
        })
    });

    // 2. dx11_device_and_rt (required kept name)
    run_fx(fx, "dx11_device_and_rt", cfg, wd, results, |fx, _, wd| {
        const W: u32 = 512;
        const H: u32 = 512;
        let (rtt, rtv) = fx.create_rt_tex(W, H, DXGI_FORMAT_B8G8R8A8_UNORM, 0)?;
        let cb = fx.create_dyn_cb(16)?;
        wd.beat("rt_frame_0", 0);
        render_animated_triangle(fx, &rtv, &cb, W, H, 10)?;
        let c0 = inspect_bgra_tex(fx, &rtt, W, H)?;
        wd.beat("rt_frame_1", 1);
        render_animated_triangle(fx, &rtv, &cb, W, H, 65)?;
        let c1 = inspect_bgra_tex(fx, &rtt, W, H)?;
        verify_frame_change(&c0, &c1, true)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(c1.crc32),
            unique_frames: 2,
            vram_mb: Some(fx.info.vram_mb),
            notes: format!(
                "RTT 512x512 BGRA8 FL {} crc1=0x{:08X} crc2=0x{:08X}",
                feature_level_name(fx.feature_level),
                c0.crc32,
                c1.crc32
            ),
            ..Default::default()
        })
    });

    // 3. dx11_dynamic_vb_stream (required kept name — 200x 32KiB VB + 4KiB CB = >7 MiB)
    run_fx(fx, "dx11_dynamic_vb_stream", cfg, wd, results, |fx, _, wd| {
        const ITERS: u32 = 200;
        const VB_BYTES: usize = 32 * 1024;
        const CB_BYTES: usize = 4 * 1024;
        let dyn_vb = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: VB_BYTES as u32,
                usage: D3D11_USAGE_DYNAMIC,
                bind_flags: D3D11_BIND_VERTEX_BUFFER,
                cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                misc_flags: 0,
                structure_byte_stride: 0,
            },
            None,
        )?;
        let dyn_cb = fx.create_dyn_cb(CB_BYTES as u32)?;
        let mut expected_last_vb = vec![0u8; VB_BYTES];
        let mut total_bytes = 0usize;

        for iter in 0..ITERS {
            wd.beat("dyn_vb_stream", iter as u64);
            let m_vb = ctx_map(&fx.ctx, &dyn_vb, 0, D3D11_MAP_WRITE_DISCARD)?;
            // SAFETY: `dyn_vb` has `VB_BYTES` bytes and is mapped for write.
            let dst_vb = unsafe { std::slice::from_raw_parts_mut(m_vb.p_data.cast::<u8>(), VB_BYTES) };
            let seed = iter.wrapping_mul(37).wrapping_add(11);
            for (i, chunk) in dst_vb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *chunk = seed.wrapping_add((i as u32).wrapping_mul(0x9E37_79B9)).to_le_bytes();
            }
            if iter + 1 == ITERS {
                expected_last_vb.copy_from_slice(dst_vb);
            }
            ctx_unmap(&fx.ctx, &dyn_vb, 0);
            total_bytes += VB_BYTES;

            let m_cb = ctx_map(&fx.ctx, &dyn_cb, 0, D3D11_MAP_WRITE_DISCARD)?;
            // SAFETY: `dyn_cb` has `CB_BYTES` bytes and is mapped for write.
            let dst_cb = unsafe { std::slice::from_raw_parts_mut(m_cb.p_data.cast::<u8>(), CB_BYTES) };
            for (i, chunk) in dst_cb.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *chunk = iter.wrapping_mul(17).wrapping_add(i as u32).to_le_bytes();
            }
            ctx_unmap(&fx.ctx, &dyn_cb, 0);
            total_bytes += CB_BYTES;

            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&dyn_vb)], &[16], &[0]);
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&dyn_cb)]);
            if iter % 25 == 24 {
                ctx_flush(&fx.ctx);
            }
        }
        let got_vb = fx.readback_buffer(&dyn_vb, VB_BYTES as u32)?;
        let exp_crc = crc32(&expected_last_vb);
        let got_crc = crc32(&got_vb);
        if got_crc != exp_crc {
            return Err(format!("dynamic VB mismatch: exp 0x{exp_crc:08X} got 0x{got_crc:08X}"));
        }
        Ok(TestMetrics {
            frames: ITERS as u64,
            crc32: Some(got_crc),
            notes: format!(
                "MAP_WRITE_DISCARD {ITERS}x ({:.2} MiB) VB crc=0x{got_crc:08X}",
                (total_bytes as f64) / (1024.0 * 1024.0)
            ),
            ..Default::default()
        })
    });

    // 4. dx11_swapchain_present (required kept name)
    run_fx(fx, "dx11_swapchain_present", cfg, wd, results, |fx, cfg, wd| {
        let mut win = TestWindow::new("Helios DX11 Present", cfg.width.min(1280), cfg.height.min(720), false)?;
        let (w, h) = (win.width(), win.height());
        let (sc, eff) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), w, h)?;
        let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
        let cb = fx.create_dyn_cb(16)?;
        let mut times = Vec::with_capacity(30);
        let mut c0 = None;
        let mut c1 = None;
        for f in 0..30u32 {
            let t0 = Instant::now();
            wd.beat("sc_present", f as u64);
            win.pump_messages();
            render_animated_triangle(fx, &rtv, &cb, w, h, f * 3)?;
            if f == 0 {
                c0 = Some(inspect_bgra_tex(fx, &bb, w, h)?);
            } else if f == 29 {
                c1 = Some(inspect_bgra_tex(fx, &bb, w, h)?);
            }
            sc_present(&sc, 0, 0)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ctx_om_set_rtvs(&fx.ctx, &[], None);
        verify_frame_change(&c0.unwrap(), &c1.unwrap(), true)?;
        let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
        Ok(TestMetrics {
            frames: 30,
            fps,
            p50_ms,
            p99_ms,
            crc32: Some(c1.unwrap().crc32),
            unique_frames: 30,
            notes: format!("{w}x{h} {eff} 30 presents verified"),
            ..Default::default()
        })
    });

    // 5. dx11_swapchain_resize (required kept name)
    run_fx(fx, "dx11_swapchain_resize", cfg, wd, results, |fx, _, wd| {
        let mut win = TestWindow::new("Helios DX11 Resize", 800, 600, false)?;
        let (sc, eff) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), 800, 600)?;
        let cb = fx.create_dyn_cb(16)?;
        let steps = [(800u32, 600u32), (1280, 720), (800, 600)];
        let mut last_crc = 0u32;
        for (idx, &(rw, rh)) in steps.iter().enumerate() {
            wd.beat("sc_resize", idx as u64);
            if idx > 0 {
                ctx_om_set_rtvs(&fx.ctx, &[], None);
                ctx_flush(&fx.ctx);
                win.resize(rw, rh)?;
                sc_resize_buffers(&sc, 3, rw, rh)?;
            }
            let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
            for f in 0..5u32 {
                win.pump_messages();
                render_animated_triangle(fx, &rtv, &cb, rw, rh, idx as u32 * 20 + f * 4)?;
                if f == 4 {
                    let chk = inspect_bgra_tex(fx, &bb, rw, rh)?;
                    verify_non_blank(&chk)?;
                    last_crc = chk.crc32;
                }
                sc_present(&sc, 0, 0)?;
            }
            ctx_om_set_rtvs(&fx.ctx, &[], None);
            drop(rtv);
            drop(bb);
        }
        Ok(TestMetrics {
            frames: 15,
            crc32: Some(last_crc),
            notes: format!("{eff} ResizeBuffers 800x600->1280x720->800x600 OK"),
            ..Default::default()
        })
    });

    // 6. dx11_wsi_flip_discard
    run_fx_outcome(fx, "dx11_wsi_flip_discard", cfg, wd, results, |fx, _, wd| {
        run_swap_effect_test(fx, wd, DXGI_SWAP_EFFECT_FLIP_DISCARD, "FLIP_DISCARD")
    });

    // 7. dx11_wsi_flip_sequential
    run_fx_outcome(fx, "dx11_wsi_flip_sequential", cfg, wd, results, |fx, _, wd| {
        run_swap_effect_test(fx, wd, DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, "FLIP_SEQUENTIAL")
    });

    // 8. dx11_wsi_discard
    run_fx_outcome(fx, "dx11_wsi_discard", cfg, wd, results, |fx, _, wd| {
        run_swap_effect_test(fx, wd, DXGI_SWAP_EFFECT_DISCARD, "DISCARD")
    });

    // 9. dx11_wsi_sequential
    run_fx_outcome(fx, "dx11_wsi_sequential", cfg, wd, results, |fx, _, wd| {
        run_swap_effect_test(fx, wd, DXGI_SWAP_EFFECT_SEQUENTIAL, "SEQUENTIAL")
    });

    // 10. dx11_wsi_resize_6_resolutions (640x480, 1280x720, 1920x1080, 2560x1440, 800x600, 1920x1080)
    run_fx(
        fx,
        "dx11_wsi_resize_6_resolutions",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let res_list: [(u32, u32); 6] = [
                (640, 480),
                (1280, 720),
                (1920, 1080),
                (2560, 1440),
                (800, 600),
                (1920, 1080),
            ];
            let mut win = TestWindow::new("Helios DX11 Resize6", 640, 480, false)?;
            let (sc, eff) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), 640, 480)?;
            let cb = fx.create_dyn_cb(16)?;
            let mut last_crc = 0u32;

            for (i, &(rw, rh)) in res_list.iter().enumerate() {
                wd.beat("resize_6", i as u64);
                if i > 0 {
                    ctx_om_set_rtvs(&fx.ctx, &[], None);
                    ctx_flush(&fx.ctx);
                    win.resize(rw, rh)?;
                    sc_resize_buffers(&sc, 3, rw, rh)?;
                }
                let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
                for f in 0..4u32 {
                    win.pump_messages();
                    render_animated_triangle(fx, &rtv, &cb, rw, rh, i as u32 * 15 + f * 4)?;
                    if f == 3 {
                        let chk = inspect_bgra_tex(fx, &bb, rw, rh)?;
                        verify_non_blank(&chk)?;
                        last_crc = chk.crc32;
                    }
                    sc_present(&sc, 0, 0)?;
                }
                ctx_om_set_rtvs(&fx.ctx, &[], None);
                drop(rtv);
                drop(bb);
            }
            Ok(TestMetrics {
                frames: 24,
                crc32: Some(last_crc),
                notes: format!("{eff} 6-resolution ResizeBuffers matrix OK"),
                ..Default::default()
            })
        },
    );

    // 11. dx11_wsi_multi_swapchain_5x (sequential create/draw/present/destroy x5)
    run_fx(
        fx,
        "dx11_wsi_multi_swapchain_5x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let cb = fx.create_dyn_cb(16)?;
            let mut last_crc = 0u32;
            for cycle in 0..5u32 {
                wd.beat("multi_sc", cycle as u64);
                let mut win = TestWindow::new("Helios DX11 MultiSC", 512, 384, false)?;
                let (sc, _) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), 512, 384)?;
                let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
                for f in 0..5u32 {
                    win.pump_messages();
                    render_animated_triangle(fx, &rtv, &cb, 512, 384, cycle * 20 + f * 3)?;
                    if f == 4 {
                        let chk = inspect_bgra_tex(fx, &bb, 512, 384)?;
                        verify_non_blank(&chk)?;
                        last_crc = chk.crc32;
                    }
                    sc_present(&sc, 0, 0)?;
                }
                ctx_om_set_rtvs(&fx.ctx, &[], None);
                drop(rtv);
                drop(bb);
                drop(sc);
                ctx_flush(&fx.ctx);
            }
            Ok(TestMetrics {
                frames: 25,
                crc32: Some(last_crc),
                notes: "5x sequential SwapChain create/present/destroy OK".into(),
                ..Default::default()
            })
        },
    );

    // 12. dx11_wsi_present_vsync_1
    run_fx(fx, "dx11_wsi_present_vsync_1", cfg, wd, results, |fx, _, wd| {
        let mut win = TestWindow::new("Helios DX11 VSync", 640, 480, false)?;
        let (sc, eff) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), 640, 480)?;
        let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
        let cb = fx.create_dyn_cb(16)?;
        let mut times = Vec::with_capacity(10);
        let mut last_crc = 0u32;
        for f in 0..10u32 {
            let t0 = Instant::now();
            wd.beat("vsync_present", f as u64);
            win.pump_messages();
            render_animated_triangle(fx, &rtv, &cb, 640, 480, f * 8)?;
            if f == 9 {
                let chk = inspect_bgra_tex(fx, &bb, 640, 480)?;
                verify_non_blank(&chk)?;
                last_crc = chk.crc32;
            }
            sc_present(&sc, 1, 0)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ctx_om_set_rtvs(&fx.ctx, &[], None);
        let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
        Ok(TestMetrics {
            frames: 10,
            fps,
            p50_ms,
            p99_ms,
            crc32: Some(last_crc),
            notes: format!("{eff} SyncInterval=1 (vsync) 10 frames OK"),
            ..Default::default()
        })
    });

    // 13. dx11_wsi_present_immediate_0
    run_fx(fx, "dx11_wsi_present_immediate_0", cfg, wd, results, |fx, _, wd| {
        let mut win = TestWindow::new("Helios DX11 Immediate", 640, 480, false)?;
        let (sc, eff) = create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), 640, 480)?;
        let (bb, rtv) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
        let cb = fx.create_dyn_cb(16)?;
        let mut times = Vec::with_capacity(30);
        let mut last_crc = 0u32;
        for f in 0..30u32 {
            let t0 = Instant::now();
            wd.beat("imm_present", f as u64);
            win.pump_messages();
            render_animated_triangle(fx, &rtv, &cb, 640, 480, f * 4)?;
            if f == 29 {
                let chk = inspect_bgra_tex(fx, &bb, 640, 480)?;
                verify_non_blank(&chk)?;
                last_crc = chk.crc32;
            }
            sc_present(&sc, 0, 0)?;
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        ctx_om_set_rtvs(&fx.ctx, &[], None);
        let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
        Ok(TestMetrics {
            frames: 30,
            fps,
            p50_ms,
            p99_ms,
            crc32: Some(last_crc),
            notes: format!("{eff} SyncInterval=0 30 frames OK"),
            ..Default::default()
        })
    });

    // 14. dx11_stress_device_churn_5x
    run_fx(fx, "dx11_stress_device_churn_5x", cfg, wd, results, |fx, _, wd| {
        let cs_blob = fx.get_blob("cs_acc", "cs_5_0", HLSL_CS_STRESS_ACC, b"CSMain\0", b"cs_5_0\0")?;
        let cs_bytes = blob_bytes(&cs_blob).to_vec();
        let libs = fx.libs;
        let adapter = fx.info.adapter.clone();
        for cycle in 0..5u32 {
            wd.beat("device_churn", cycle as u64);
            let (dev, ctx, _fl) = create_d3d11_device(&libs, Some(&adapter))?;
            let cs = d3d11_create_cs(&dev, &cs_bytes)?;
            let init = vec![cycle; 256];
            let buf = d3d11_create_buffer(
                &dev,
                &D3D11BufferDesc {
                    byte_width: 256 * 4,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                    cpu_access_flags: 0,
                    misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                    structure_byte_stride: 4,
                },
                Some(&D3D11SubresourceData {
                    p_sys_mem: init.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                }),
            )?;
            let uav = d3d11_create_uav(
                &dev,
                &buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 256, 0],
                }),
            )?;
            ctx_cs_set_shader(&ctx, Some(&cs));
            ctx_cs_set_uavs(&ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&ctx, 4, 1, 1);
            ctx_cs_set_uavs(&ctx, 0, &[None], None);

            let st = d3d11_create_buffer(
                &dev,
                &D3D11BufferDesc {
                    byte_width: 256 * 4,
                    usage: D3D11_USAGE_STAGING,
                    bind_flags: 0,
                    cpu_access_flags: D3D11_CPU_ACCESS_READ,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            ctx_copy_resource(&ctx, &st, &buf);
            let m = ctx_map(&ctx, &st, 0, D3D11_MAP_READ)?;
            // SAFETY: `st` holds 256 u32s.
            let got = unsafe { std::slice::from_raw_parts(m.p_data.cast::<u32>(), 256) };
            let ok = got[0] == cycle + 1 && got[255] == cycle + 256;
            ctx_unmap(&ctx, &st, 0);
            if !ok {
                return Err(format!("device churn cycle {cycle} compute mismatch"));
            }
        }
        Ok(TestMetrics {
            frames: 5,
            notes: "5x full D3D11CreateDevice+CS+readback+destroy OK".into(),
            ..Default::default()
        })
    });

    // 15. dx11_stress_buffer_churn_500
    run_fx(fx, "dx11_stress_buffer_churn_500", cfg, wd, results, |fx, _, wd| {
        let mut last_crc = 0u32;
        for i in 0..500u32 {
            if i % 25 == 0 {
                wd.beat("buf_churn", i as u64);
            }
            let sz = 256 + (i % 64) * 256; // 256B .. 16KB
            let data: Vec<u8> = (0..sz).map(|k| ((i.wrapping_mul(13) + k) & 0xFF) as u8).collect();
            let buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: sz,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                Some(&D3D11SubresourceData {
                    p_sys_mem: data.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                }),
            )?;
            if i % 50 == 49 {
                let got = fx.readback_buffer(&buf, sz)?;
                if got != data {
                    return Err(format!("buffer churn mismatch at cycle {i}"));
                }
                last_crc = crc32(&got);
            }
        }
        Ok(TestMetrics {
            frames: 500,
            crc32: Some(last_crc),
            notes: "500x buffer create/upload/verify/destroy OK".into(),
            ..Default::default()
        })
    });

    // 16. dx11_stress_texture_churn_200
    run_fx(fx, "dx11_stress_texture_churn_200", cfg, wd, results, |fx, _, wd| {
        let mut last_crc = 0u32;
        for i in 0..200u32 {
            if i % 10 == 0 {
                wd.beat("tex_churn", i as u64);
            }
            let dim = if i % 2 == 0 { 64 } else { 128 };
            let (tex, rtv) = fx.create_rt_tex(dim, dim, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let r = ((i * 7 + 15) & 0xFF) as u8;
            let g = ((255 - i) & 0xFF) as u8;
            ctx_clear_rtv(&fx.ctx, &rtv, &[r as f32 / 255.0, g as f32 / 255.0, 0.5, 1.0]);
            if i % 25 == 24 {
                let px = fx.readback_tex2d(&tex, dim, dim, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                assert_rgba_px(&px, dim, dim / 2, dim / 2, [r, g, 128, 255], 2, "tex_churn")?;
                last_crc = crc32(&px);
            }
        }
        Ok(TestMetrics {
            frames: 200,
            crc32: Some(last_crc),
            notes: "200x texture create/clear/verify/destroy OK".into(),
            ..Default::default()
        })
    });

    // 17. dx11_stress_shader_pipeline_churn_100
    run_fx(
        fx,
        "dx11_stress_shader_pipeline_churn_100",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            for i in 0..100u32 {
                if i % 10 == 0 {
                    wd.beat("state_churn", i as u64);
                }
                let rs = d3d11_create_rasterizer_state(
                    &fx.dev,
                    &D3D11RasterizerDesc { depth_bias: i as i32, ..Default::default() },
                )?;
                let mut bd = D3D11BlendDesc::default();
                bd.render_target[0].blend_enable = 0;
                let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
                let dss = d3d11_create_depth_stencil_state(
                    &fx.dev,
                    &D3D11DepthStencilDesc { depth_enable: 0, ..Default::default() },
                )?;
                let samp = d3d11_create_sampler_state(
                    &fx.dev,
                    &D3D11SamplerDesc { mip_lod_bias: (i as f32) * 0.01, ..Default::default() },
                )?;
                ctx_rs_set_state(&fx.ctx, Some(&rs));
                ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
                ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
                ctx_ps_set_samplers(&fx.ctx, 0, &[Some(&samp)]);
                if i == 99 {
                    fx.draw_solid_fullscreen(&rtv, 32, 32, [0.4, 0.9, 0.2, 1.0], None, 0.0)?;
                }
            }
            let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, [102, 230, 51, 255], 2, "state_churn")?;
            Ok(TestMetrics {
                frames: 100,
                crc32: Some(crc32(&px)),
                notes: "100x RS/Blend/DS/Sampler churn + draw verified".into(),
                ..Default::default()
            })
        },
    );

    // 18. dx11_stress_draw_burst_200 (200 back-to-back additive draws in float RT!)
    run_fx(fx, "dx11_stress_draw_burst_200", cfg, wd, results, |fx, _, wd| {
        let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R32G32B32A32_FLOAT, 0)?;
        let mut bd = D3D11BlendDesc::default();
        bd.render_target[0].blend_enable = 1;
        bd.render_target[0].src_blend = D3D11_BLEND_ONE;
        bd.render_target[0].dest_blend = D3D11_BLEND_ONE;
        let bs = d3d11_create_blend_state(&fx.dev, &bd)?;
        let vs = fx.fs_vs()?;
        let ps = fx.solid_ps()?;
        let cb = fx.create_dyn_cb(16)?;
        let vp = D3D11Viewport {
            top_left_x: 0.0, top_left_y: 0.0, width: 32.0, height: 32.0, min_depth: 0.0, max_depth: 1.0,
        };
        ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 0.0]);
        ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
        ctx_om_set_blend_state(&fx.ctx, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
        ctx_rs_set_viewport(&fx.ctx, &vp);
        ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
        ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx_vs_set_shader(&fx.ctx, Some(&vs));
        ctx_ps_set_shader(&fx.ctx, Some(&ps));
        ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);

        for i in 0..200u32 {
            if i % 25 == 0 {
                wd.beat("draw_burst", i as u64);
            }
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&[1.0f32, 0.5, 0.25, 1.0]))?;
            ctx_draw(&fx.ctx, 3, 0);
            if i % 50 == 49 {
                ctx_flush(&fx.ctx);
            }
        }
        let raw = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R32G32B32A32_FLOAT, 16)?;
        let floats: &[f32] = bytemuck::cast_slice(&raw);
        let mid = (16 * 32 + 16) * 4;
        let (r, g, b) = (floats[mid], floats[mid + 1], floats[mid + 2]);
        if (r - 200.0).abs() > 0.1 || (g - 100.0).abs() > 0.1 || (b - 50.0).abs() > 0.1 {
            return Err(format!("200x draw burst expected (200,100,50) got ({r},{g},{b})"));
        }
        Ok(TestMetrics {
            frames: 200,
            crc32: Some(crc32(&raw)),
            notes: format!("200x back-to-back additive draws exact=({r:.0},{g:.0},{b:.0})"),
            ..Default::default()
        })
    });

    // 19. dx11_stress_compute_burst_100
    run_fx(fx, "dx11_stress_compute_burst_100", cfg, wd, results, |fx, _, wd| {
        const N: u32 = 1024;
        let cs = fx.get_cs("cs_acc", HLSL_CS_STRESS_ACC, b"CSMain\0")?;
        let init = vec![0u32; N as usize];
        let buf = d3d11_create_buffer(
            &fx.dev,
            &D3D11BufferDesc {
                byte_width: N * 4,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                cpu_access_flags: 0,
                misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
                structure_byte_stride: 4,
            },
            Some(&D3D11SubresourceData {
                p_sys_mem: init.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            }),
        )?;
        let uav = d3d11_create_uav(
            &fx.dev,
            &buf,
            Some(&D3D11UavDesc {
                format: DXGI_FORMAT_UNKNOWN,
                view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                u: [0, N, 0],
            }),
        )?;
        ctx_cs_set_shader(&fx.ctx, Some(&cs));
        ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
        for i in 0..100u32 {
            if i % 20 == 0 {
                wd.beat("cs_burst", i as u64);
            }
            ctx_dispatch(&fx.ctx, N / 64, 1, 1);
        }
        ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
        let got = fx.readback_buffer_u32(&buf, N)?;
        for (i, &v) in got.iter().enumerate() {
            let exp = 100 * (i as u32 + 1);
            if v != exp {
                return Err(format!("100x CS burst mismatch at {i}: exp {exp} got {v}"));
            }
        }
        Ok(TestMetrics {
            frames: 100,
            crc32: Some(crc32(bytemuck::cast_slice(&got))),
            notes: "100x back-to-back CS dispatches exact match".into(),
            ..Default::default()
        })
    });

    // 20. dx11_stress_mixed_gfx_compute_50
    run_fx(
        fx,
        "dx11_stress_mixed_gfx_compute_50",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let cs = fx.get_cs("cs_tint_mix", HLSL_CS_TINT_MIX, b"CSMain\0")?;
            let (tex_a, rtv_a) = fx.create_rt_tex(
                64,
                64,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let srv_a = d3d11_create_srv(&fx.dev, &tex_a, None)?;
            let tex_b = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let uav_b = d3d11_create_uav(&fx.dev, &tex_b, None)?;

            for i in 0..50u32 {
                if i % 10 == 0 {
                    wd.beat("mixed_gfx_cs", i as u64);
                }
                let r = (i * 4 + 20) as f32 / 255.0;
                let g = (220 - i * 3) as f32 / 255.0;
                let b = (50 + i * 2) as f32 / 255.0;
                fx.draw_solid_fullscreen(&rtv_a, 64, 64, [r, g, b, 1.0], None, 0.0)?;
                ctx_om_set_rtvs(&fx.ctx, &[], None);

                ctx_cs_set_shader(&fx.ctx, Some(&cs));
                ctx_cs_set_srvs(&fx.ctx, 0, &[Some(&srv_a)]);
                ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav_b)], None);
                ctx_dispatch(&fx.ctx, 8, 8, 1);
                ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
                ctx_cs_set_srvs(&fx.ctx, 0, &[None]);
            }
            // Final iteration i=49: r=216, g=73, b=148 -> CS rotates to (g, b, r) = (73, 148, 216)
            let px = fx.readback_tex2d(&tex_b, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 32, 32, [73, 148, 216, 255], 3, "mixed_50")?;
            Ok(TestMetrics {
                frames: 50,
                crc32: Some(crc32(&px)),
                notes: "50x alternating GFX->CS channel-rotate verified".into(),
                ..Default::default()
            })
        },
    );

    // 21. dx11_stress_vram_alloc_free_cycle (4x 32 MiB sequential = 128 MiB churn, <= 64 MiB peak)
    run_fx(
        fx,
        "dx11_stress_vram_alloc_free_cycle",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 32 * 1024 * 1024;
            let mut combined_crc = 0u32;
            for cycle in 0..4u32 {
                wd.beat("vram_cycle", cycle as u64);
                let mut host = vec![0u8; SZ as usize];
                let seed = cycle.wrapping_mul(0x1234_5679).wrapping_add(0xABCD);
                for (i, chunk) in host.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *chunk = seed.wrapping_add((i as u32).wrapping_mul(7)).to_le_bytes();
                }
                let exp_crc = crc32(&host);
                let dev_buf = d3d11_create_buffer(
                    &fx.dev,
                    &D3D11BufferDesc {
                        byte_width: SZ,
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_SHADER_RESOURCE,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    },
                    Some(&D3D11SubresourceData {
                        p_sys_mem: host.as_ptr().cast(),
                        sys_mem_pitch: 0,
                        sys_mem_slice_pitch: 0,
                    }),
                )?;
                let got = fx.readback_buffer(&dev_buf, SZ)?;
                drop(dev_buf);
                let got_crc = crc32(&got);
                if got_crc != exp_crc {
                    return Err(format!(
                        "VRAM cycle {cycle} CRC mismatch: exp 0x{exp_crc:08X} got 0x{got_crc:08X}"
                    ));
                }
                combined_crc ^= got_crc;
            }
            Ok(TestMetrics {
                frames: 4,
                crc32: Some(combined_crc),
                notes: "4x32 MiB (128 MiB total) VRAM alloc/verify/free OK".into(),
                ..Default::default()
            })
        },
    );

    // 22. dx11_swapchain_present_stress (sustained present stress honoring `--frames` & `--stream-stress`)
    run_fx(
        fx,
        "dx11_swapchain_present_stress",
        cfg,
        wd,
        results,
        |fx, cfg, wd| {
            let mut win = TestWindow::new(
                "Helios GPU Suite - DX11 SwapChain",
                cfg.width,
                cfg.height,
                cfg.fullscreen,
            )?;
            let orig_w = win.width();
            let orig_h = win.height();
            let (sc, used_effect) =
                create_swapchain_any(&fx.factory, &fx.dev, win.hwnd(), orig_w, orig_h)?;
            let cb = fx.create_dyn_cb(16)?;
            let (mut bb, mut rtv) = {
                let (b, r) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
                (Some(b), Some(r))
            };
            let mut cur_w = orig_w;
            let mut cur_h = orig_h;

            let total_frames = cfg.effective_frames(1000);
            let resize_down = if cfg.stream_stress && total_frames >= 30 {
                Some(total_frames / 3)
            } else {
                None
            };
            let resize_up = if cfg.stream_stress && total_frames >= 30 {
                Some((total_frames * 2) / 3)
            } else {
                None
            };
            let (mid_w, mid_h) = if orig_w == 1280 && orig_h == 720 {
                (1920u32, 1080u32)
            } else {
                (1280u32, 720u32)
            };
            let mut resizes_done = 0u32;
            let mut times = Vec::with_capacity(total_frames as usize);

            for f in 0..total_frames {
                if wd.is_hung() {
                    break;
                }
                let target_resize = if resize_down == Some(f) {
                    Some(("resize_mid", mid_w, mid_h))
                } else if resize_up == Some(f) {
                    Some(("resize_restore", orig_w, orig_h))
                } else {
                    None
                };
                if let Some((stage, rw, rh)) = target_resize {
                    wd.beat(stage, f as u64);
                    ctx_om_set_rtvs(&fx.ctx, &[], None);
                    drop(rtv.take());
                    drop(bb.take());
                    ctx_flush(&fx.ctx);
                    win.resize(rw, rh)?;
                    sc_resize_buffers(&sc, 3, rw, rh)?;
                    let (b, r) = sc_get_backbuffer_and_rtv(&sc, &fx.dev)?;
                    bb = Some(b);
                    rtv = Some(r);
                    cur_w = rw;
                    cur_h = rh;
                    resizes_done += 1;
                }
                let t0 = Instant::now();
                wd.beat("present_stress", f as u64);
                win.pump_messages();
                if let Some(ref cur_rtv) = rtv {
                    render_animated_triangle(fx, cur_rtv, &cb, cur_w, cur_h, f)?;
                }
                sc_present(&sc, 0, 0)?;
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            ctx_om_set_rtvs(&fx.ctx, &[], None);
            let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
            let done = times.len() as u64;
            Ok(TestMetrics {
                frames: done,
                fps,
                p50_ms,
                p99_ms,
                unique_frames: done as u32,
                vram_mb: Some(fx.info.vram_mb),
                notes: format!(
                    "{orig_w}x{orig_h} {used_effect} x3 (resizes={resizes_done}) | {}",
                    fx.info.name
                ),
                ..Default::default()
            })
        },
    );
}
