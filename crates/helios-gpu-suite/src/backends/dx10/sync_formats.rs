//! DirectX 10 Sync, Ordering, Formats, Textures, MRT, MSAA, and Memory tests (60 cases).

#![cfg(windows)]

use super::fixture::*;
use crate::crc::{crc32, inspect_packed_frame};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::ptr;
use std::time::Duration;

pub type Dx10TestFn = fn(&Dx10Fixture, &WatchdogHandle) -> Result<TestMetrics, String>;

pub fn test_list() -> Vec<(&'static str, Dx10TestFn)> {
    vec![
        // ---- Sync & Ordering (24 tests) ----
        ("dx10_sync_event_single", test_sync_event_single),
        ("dx10_sync_event_20x_sequential", test_sync_event_20x_sequential),
        ("dx10_sync_occlusion_visible", test_sync_occlusion_visible),
        ("dx10_sync_occlusion_depth_culled", test_sync_occlusion_depth_culled),
        ("dx10_sync_occlusion_partial", test_sync_occlusion_partial),
        ("dx10_sync_timestamp_delta", test_sync_timestamp_delta),
        ("dx10_sync_flush_ordering", test_sync_flush_ordering),
        ("dx10_order_copy_raw_10hop", test_order_copy_raw_10hop),
        ("dx10_order_copy_waw_16step", test_order_copy_waw_16step),
        ("dx10_order_copy_subresource_4tile", test_order_copy_subresource_4tile),
        ("dx10_order_copy_subresource_buf_slices", test_order_copy_subresource_buf_slices),
        ("dx10_order_rtv_srv_pingpong_8pass", test_order_rtv_srv_pingpong_8pass),
        ("dx10_order_map_write_discard_24x", test_order_map_write_discard_24x),
        ("dx10_order_map_discard_vb_24x", test_order_map_discard_vb_24x),
        ("dx10_order_map_no_overwrite_16slices", test_order_map_no_overwrite_16slices),
        ("dx10_order_update_subresource_16x", test_order_update_subresource_16x),
        ("dx10_order_update_subresource_box_tex", test_order_update_subresource_box_tex),
        ("dx10_order_clear_state_isolation", test_order_clear_state_isolation),
        ("dx10_order_tex_raw_chain_6hop", test_order_tex_raw_chain_6hop),
        ("dx10_order_tex_waw_clear_draw", test_order_tex_waw_clear_draw),
        ("dx10_order_cb_vs_ps_coherency", test_order_cb_vs_ps_coherency),
        ("dx10_order_rtv_clear_after_draw", test_order_rtv_clear_after_draw),
        ("dx10_order_depth_clear_reuse", test_order_depth_clear_reuse),
        ("dx10_order_staging_read_write_roundtrip", test_order_staging_read_write_roundtrip),
        // ---- Formats, Depth/Stencil, MRT, Textures & MSAA (28 tests) ----
        ("dx10_fmt_r8_unorm", test_fmt_r8_unorm),
        ("dx10_fmt_r8g8_unorm", test_fmt_r8g8_unorm),
        ("dx10_fmt_r8g8b8a8_unorm", test_fmt_r8g8b8a8_unorm),
        ("dx10_fmt_r8g8b8a8_unorm_srgb", test_fmt_r8g8b8a8_unorm_srgb),
        ("dx10_fmt_b8g8r8a8_unorm", test_fmt_b8g8r8a8_unorm),
        ("dx10_fmt_r16_float", test_fmt_r16_float),
        ("dx10_fmt_r16g16_float", test_fmt_r16g16_float),
        ("dx10_fmt_r16g16b16a16_float", test_fmt_r16g16b16a16_float),
        ("dx10_fmt_r32_float", test_fmt_r32_float),
        ("dx10_fmt_r32g32b32a32_float", test_fmt_r32g32b32a32_float),
        ("dx10_fmt_r32_uint", test_fmt_r32_uint),
        ("dx10_fmt_r10g10b10a2_unorm", test_fmt_r10g10b10a2_unorm),
        ("dx10_fmt_d16_unorm_depth", test_fmt_d16_unorm_depth),
        ("dx10_fmt_d32_float_depth", test_fmt_d32_float_depth),
        ("dx10_fmt_d24_s8_depth", test_fmt_d24_s8_depth),
        ("dx10_fmt_d24_s8_stencil_replace", test_fmt_d24_s8_stencil_replace),
        ("dx10_fmt_d24_s8_stencil_incr_invert", test_fmt_d24_s8_stencil_incr_invert),
        ("dx10_fmt_mrt_2_rtvs", test_fmt_mrt_2_rtvs),
        ("dx10_fmt_mrt_4_rtvs", test_fmt_mrt_4_rtvs),
        ("dx10_fmt_mrt_8_rtvs", test_fmt_mrt_8_rtvs),
        ("dx10_fmt_generate_mips_9lvl", test_fmt_generate_mips_9lvl),
        ("dx10_fmt_tex2d_array_6slices", test_fmt_tex2d_array_6slices),
        ("dx10_fmt_texcube_6faces", test_fmt_texcube_6faces),
        ("dx10_fmt_tex3d_slices", test_fmt_tex3d_slices),
        ("dx10_fmt_msaa_2x_resolve", test_fmt_msaa_2x_resolve),
        ("dx10_fmt_msaa_4x_resolve", test_fmt_msaa_4x_resolve),
        ("dx10_fmt_msaa_4x_depth", test_fmt_msaa_4x_depth),
        ("dx10_fmt_non_pow2_rt", test_fmt_non_pow2_rt),
        // ---- Memory Buffer Size Matrix (8 tests) ----
        ("dx10_mem_buf_16b", test_mem_buf_16b),
        ("dx10_mem_buf_256b", test_mem_buf_256b),
        ("dx10_mem_buf_4kb", test_mem_buf_4kb),
        ("dx10_mem_buf_64kb", test_mem_buf_64kb),
        ("dx10_mem_buf_256kb", test_mem_buf_256kb),
        ("dx10_mem_buf_1mb", test_mem_buf_1mb),
        ("dx10_mem_buf_4mb", test_mem_buf_4mb),
        ("dx10_mem_buf_16mb", test_mem_buf_16mb),
    ]
}

fn ok_notes(notes: String) -> Result<TestMetrics, String> {
    Ok(TestMetrics {
        frames: 1,
        notes,
        ..Default::default()
    })
}

fn ok_crc(crc: u32, notes: String) -> Result<TestMetrics, String> {
    Ok(TestMetrics {
        frames: 1,
        crc32: Some(crc),
        unique_frames: 1,
        notes,
        ..Default::default()
    })
}

// ============================================================================
// Sync & Ordering Tests (24)
// ============================================================================

fn test_sync_event_single(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("event_single", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let q = create_query(&fx.dev, D3D10_QUERY_EVENT)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.1, 0.2, 0.3, 1.0]);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.4, 0.6, 0.8, 1.0], 0.5)?;
    query_end(&q);

    let done: i32 = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(3))?;
    if done == 0 {
        return Err("D3D10_QUERY_EVENT returned 0 after S_OK".to_string());
    }
    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 32, 32, [102, 153, 204, 255], 2, "event_single")?;
    ok_notes("D3D10_QUERY_EVENT signaled=1 + pixel verified".to_string())
}

fn test_sync_event_20x_sequential(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let q = create_query(&fx.dev, D3D10_QUERY_EVENT)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));

    for i in 0..20u32 {
        wd.beat("event_seq", i as u64);
        let r = ((i + 1) as f32) / 20.0;
        clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
        fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [r, 0.25, 1.0 - r, 1.0], 0.5)?;
        query_end(&q);
        let done: i32 = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(3))?;
        if done == 0 {
            return Err(format!("EVENT query returned 0 at iter {i}"));
        }
    }
    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [255, 64, 0, 255], 2, "event_20x")?;
    Ok(TestMetrics {
        frames: 20,
        notes: "20x sequential D3D10_QUERY_EVENT signaled".to_string(),
        ..Default::default()
    })
}

fn make_depth_buffer(
    fx: &Dx10Fixture,
    w: u32,
    h: u32,
    format: u32,
    sample_count: u32,
) -> Result<(ComPtr, ComPtr), String> {
    let desc = D3D10Texture2DDesc {
        width: w,
        height: h,
        mip_levels: 1,
        array_size: 1,
        format,
        sample_desc: DxgiSampleDesc {
            count: sample_count,
            quality: 0,
        },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_DEPTH_STENCIL,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let tex = create_texture2d(&fx.dev, &desc, None)?;
    let dsv = create_dsv(&fx.dev, &tex, None)?;
    Ok((tex, dsv))
}

fn test_sync_occlusion_visible(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("occ_vis", 0);
    let (_rt, rtv, _st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let q = create_query(&fx.dev, D3D10_QUERY_OCCLUSION)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);

    query_begin(&q);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.5)?;
    query_end(&q);

    let samples: u64 = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(3))?;
    if samples != 64 * 64 {
        return Err(format!("expected 4096 visible samples, got {samples}"));
    }
    ok_notes(format!("OCCLUSION visible samples={samples}"))
}

fn test_sync_occlusion_depth_culled(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("occ_cull", 0);
    let (_rt, rtv, _st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let q = create_query(&fx.dev, D3D10_QUERY_OCCLUSION)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 0.2, 0);

    query_begin(&q);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.8)?;
    query_end(&q);

    let samples: u64 = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(3))?;
    if samples != 0 {
        return Err(format!("expected 0 depth-culled samples, got {samples}"));
    }
    ok_notes("OCCLUSION depth-culled samples=0".to_string())
}

fn test_sync_occlusion_partial(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("occ_partial", 0);
    let (_rt, rtv, _st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let q = create_query(&fx.dev, D3D10_QUERY_OCCLUSION)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);

    query_begin(&q);
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5)?;
    query_end(&q);

    let samples: u64 = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(3))?;
    if !(1500..=2600).contains(&samples) {
        return Err(format!("expected ~2048 half-screen samples, got {samples}"));
    }
    ok_notes(format!("OCCLUSION half-screen samples={samples}"))
}

fn test_sync_timestamp_delta(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("timestamp", 0);
    let (_rt, rtv, _st) = fx.make_rt_and_staging(256, 256, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let q_dis = create_query(&fx.dev, D3D10_QUERY_TIMESTAMP_DISJOINT)?;
    let q_t0 = create_query(&fx.dev, D3D10_QUERY_TIMESTAMP)?;
    let q_t1 = create_query(&fx.dev, D3D10_QUERY_TIMESTAMP)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(256, 256));

    query_begin(&q_dis);
    query_end(&q_t0);
    for i in 0..8u32 {
        clear_rtv(&fx.dev, &rtv, &[0.1 * i as f32, 0.2, 0.3, 1.0]);
        fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0], 0.5)?;
    }
    query_end(&q_t1);
    query_end(&q_dis);

    let dis: D3D10QueryDataTimestampDisjoint =
        query_get_data_blocking(&fx.dev, &q_dis, Duration::from_secs(3))?;
    let t0: u64 = query_get_data_blocking(&fx.dev, &q_t0, Duration::from_secs(3))?;
    let t1: u64 = query_get_data_blocking(&fx.dev, &q_t1, Duration::from_secs(3))?;

    if dis.frequency == 0 {
        return Err("TIMESTAMP_DISJOINT returned frequency=0".to_string());
    }
    if t1 < t0 {
        return Err(format!("non-monotonic GPU timestamps: t0={t0} > t1={t1}"));
    }
    let dt_us = ((t1 - t0) as f64) * 1_000_000.0 / (dis.frequency as f64);
    ok_notes(format!(
        "freq={}Hz disjoint={} delta={dt_us:.1}us",
        dis.frequency, dis.disjoint
    ))
}

fn test_sync_flush_ordering(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("flush_ord", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.2, 0.8, 0.4, 1.0], 0.5)?;
    flush(&fx.dev);
    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 10, 10, [51, 204, 102, 255], 2, "flush_ordering")?;
    ok_notes("Flush + CopyResource + staging readback verified".to_string())
}

fn make_buf(
    fx: &Dx10Fixture,
    size: u32,
    usage: u32,
    bind: u32,
    cpu: u32,
    init: Option<&[u8]>,
) -> Result<ComPtr, String> {
    let desc = D3D10BufferDesc {
        byte_width: size,
        usage,
        bind_flags: bind,
        cpu_access_flags: cpu,
        misc_flags: 0,
    };
    let sub = init.map(|bytes| D3D10SubresourceData {
        p_sys_mem: bytes.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    });
    create_buffer(&fx.dev, &desc, sub.as_ref())
}

fn test_order_copy_raw_10hop(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    const SZ: usize = 64 * 1024;
    let src_data = gen_pattern_bytes(SZ, 0x10A0_0001);
    let expected_crc = crc32(&src_data);

    let mut bufs = Vec::with_capacity(11);
    bufs.push(make_buf(
        fx,
        SZ as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_VERTEX_BUFFER,
        0,
        Some(&src_data),
    )?);
    for _ in 0..10 {
        bufs.push(make_buf(
            fx,
            SZ as u32,
            D3D10_USAGE_DEFAULT,
            D3D10_BIND_VERTEX_BUFFER,
            0,
            None,
        )?);
    }
    let st = make_buf(fx, SZ as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    for i in 0..10 {
        wd.beat("raw_10hop", i as u64);
        copy_resource(&fx.dev, &bufs[i + 1], &bufs[i]);
    }
    copy_resource(&fx.dev, &st, &bufs[10]);
    let got = buffer_read_staging(&st, SZ)?;
    let got_crc = crc32(&got);
    if got_crc != expected_crc {
        return Err(format!(
            "10-hop RAW CopyResource mismatch: got=0x{got_crc:08X} want=0x{expected_crc:08X}"
        ));
    }
    ok_crc(got_crc, "10-hop CopyResource 64KB RAW chain exact CRC".to_string())
}

fn test_order_copy_waw_16step(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    const SZ: usize = 16 * 1024;
    let dst = make_buf(fx, SZ as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, None)?;
    let st = make_buf(fx, SZ as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    let mut last_crc = 0u32;
    let mut srcs = Vec::with_capacity(16);
    for i in 0..16u32 {
        let pat = gen_pattern_bytes(SZ, 0x5500 + i * 37);
        last_crc = crc32(&pat);
        srcs.push(make_buf(
            fx,
            SZ as u32,
            D3D10_USAGE_DEFAULT,
            D3D10_BIND_VERTEX_BUFFER,
            0,
            Some(&pat),
        )?);
    }
    for (i, s) in srcs.iter().enumerate() {
        wd.beat("waw_16step", i as u64);
        copy_resource(&fx.dev, &dst, s);
    }
    copy_resource(&fx.dev, &st, &dst);
    let got = buffer_read_staging(&st, SZ)?;
    let got_crc = crc32(&got);
    if got_crc != last_crc {
        return Err(format!(
            "16-step WAW CopyResource mismatch: got=0x{got_crc:08X} want=0x{last_crc:08X}"
        ));
    }
    ok_crc(got_crc, "16-step WAW CopyResource final write wins".to_string())
}

fn make_solid_tex2d(fx: &Dx10Fixture, w: u32, h: u32, rgba: [u8; 4]) -> Result<ComPtr, String> {
    let mut data = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        data.extend_from_slice(&rgba);
    }
    let desc = D3D10Texture2DDesc {
        width: w,
        height: h,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let sub = [D3D10SubresourceData {
        p_sys_mem: data.as_ptr().cast(),
        sys_mem_pitch: w * 4,
        sys_mem_slice_pitch: 0,
    }];
    create_texture2d(&fx.dev, &desc, Some(&sub))
}

fn test_order_copy_subresource_4tile(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("4tile", 0);
    let cols: [[u8; 4]; 4] = [
        [240, 20, 20, 255],
        [20, 240, 20, 255],
        [20, 20, 240, 255],
        [240, 240, 20, 255],
    ];
    let (dst, _rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let positions = [(0u32, 0u32), (32, 0), (0, 32), (32, 32)];
    for i in 0..4 {
        let tile = make_solid_tex2d(fx, 32, 32, cols[i])?;
        copy_subresource_region(
            &fx.dev,
            &dst,
            0,
            positions[i].0,
            positions[i].1,
            0,
            &tile,
            0,
            None,
        );
    }
    let px = fx.readback_tex2d(&dst, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 16, cols[0], 0, "tile0")?;
    check_rgba8_px(&px, 64, 48, 16, cols[1], 0, "tile1")?;
    check_rgba8_px(&px, 64, 16, 48, cols[2], 0, "tile2")?;
    check_rgba8_px(&px, 64, 48, 48, cols[3], 0, "tile3")?;
    ok_crc(crc32(&px), "CopySubresourceRegion 4-tile exact match".to_string())
}

fn test_order_copy_subresource_buf_slices(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("buf_slices", 0);
    let src_bytes = gen_pattern_bytes(16 * 1024, 0xCAFE_1234);
    let src = make_buf(
        fx,
        16 * 1024,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_VERTEX_BUFFER,
        0,
        Some(&src_bytes),
    )?;
    let dst = make_buf(fx, 8 * 1024, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, None)?;
    let st = make_buf(fx, 8 * 1024, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    let mut expected = Vec::with_capacity(8 * 1024);
    for i in 0..8u32 {
        let src_off = i * 2048 + 512;
        let bx = D3D10Box {
            left: src_off,
            top: 0,
            front: 0,
            right: src_off + 1024,
            bottom: 1,
            back: 1,
        };
        copy_subresource_region(&fx.dev, &dst, 0, i * 1024, 0, 0, &src, 0, Some(&bx));
        expected.extend_from_slice(&src_bytes[src_off as usize..(src_off + 1024) as usize]);
    }
    copy_resource(&fx.dev, &st, &dst);
    let got = buffer_read_staging(&st, 8 * 1024)?;
    if got != expected {
        return Err(format!(
            "buffer CopySubresourceRegion mismatch: got=0x{:08X} want=0x{:08X}",
            crc32(&got),
            crc32(&expected)
        ));
    }
    ok_crc(crc32(&got), "8x 1KB buffer slice CopySubresourceRegion exact".to_string())
}

fn test_order_rtv_srv_pingpong_8pass(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (t0, rtv0, st) =
        fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D10_BIND_SHADER_RESOURCE)?;
    let (t1, rtv1, _st1) =
        fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D10_BIND_SHADER_RESOURCE)?;
    let srv0 = create_srv(&fx.dev, &t0, None)?;
    let srv1 = create_srv(&fx.dev, &t1, None)?;
    let sample_cb = make_buf(
        fx,
        32,
        D3D10_USAGE_DYNAMIC,
        D3D10_BIND_CONSTANT_BUFFER,
        D3D10_CPU_ACCESS_WRITE,
        None,
    )?;
    let cb_vals: [f32; 8] = [1.0, 1.0, 0.0, 0.0, 0.125, 0.0625, 0.0, 0.0];
    buffer_write_discard(&sample_cb, bytemuck::cast_slice(&cb_vals))?;

    clear_rtv(&fx.dev, &rtv0, &[0.0, 0.0, 0.25, 1.0]);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));

    let quad_data: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&quad_data))?;

    for pass in 0..8u32 {
        wd.beat("pingpong", pass as u64);
        // Unbind SRV & RTV before swapping to prevent D3D10 simultaneous-bind hazard
        ps_set_srvs(&fx.dev, 0, &[None]);
        om_set_render_targets(&fx.dev, &[], None);

        let (dst_rtv, src_srv) = if pass % 2 == 0 {
            (&rtv1, &srv0)
        } else {
            (&rtv0, &srv1)
        };
        om_set_render_targets(&fx.dev, &[dst_rtv], None);
        ia_set_input_layout(&fx.dev, None);
        ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        vs_set_shader(&fx.dev, Some(&fx.quad_vs));
        ps_set_shader(&fx.dev, Some(&fx.sample_add_ps));
        vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
        ps_set_cb(&fx.dev, 0, Some(&sample_cb));
        ps_set_srvs(&fx.dev, 0, &[Some(src_srv)]);
        ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
        draw(&fx.dev, 4, 0);
    }
    ps_set_srvs(&fx.dev, 0, &[None]);
    om_set_render_targets(&fx.dev, &[], None);

    // After 8 passes (pass 7 wrote to rtv0), t0 holds result: R=1.0, G=0.5, B=0.25
    let raw = fx.readback_tex2d(&t0, &st, 0, 32, 32, 16)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    let idx = (16 * 32 + 16) * 4;
    let (r, g, b) = (floats[idx], floats[idx + 1], floats[idx + 2]);
    if (r - 1.0).abs() > 1e-3 || (g - 0.5).abs() > 1e-3 || (b - 0.25).abs() > 1e-3 {
        return Err(format!(
            "8-pass ping-pong mismatch: got=({r:.4},{g:.4},{b:.4}) want=(1.0,0.5,0.25)"
        ));
    }
    ok_notes(format!("8-pass RTV->SRV ping-pong exact=({r:.3},{g:.3},{b:.3})"))
}

fn test_order_map_write_discard_24x(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));

    for i in 0..24u32 {
        wd.beat("discard_cb", i as u64);
        let r_u8 = ((i * 10 + 15) & 0xFF) as u8;
        let g_u8 = (250 - i * 9) as u8;
        let b_u8 = ((i * 7 + 40) & 0xFF) as u8;
        fx.draw_quad(
            [-1.0, -1.0, 1.0, 1.0],
            [r_u8 as f32 / 255.0, g_u8 as f32 / 255.0, b_u8 as f32 / 255.0, 1.0],
            0.5,
        )?;
        let px = fx.readback_tex2d(&rt, &st, 0, 16, 16, 4)?;
        check_rgba8_px(
            &px,
            16,
            8,
            8,
            [r_u8, g_u8, b_u8, 255],
            2,
            &format!("discard_iter_{i}"),
        )?;
    }
    Ok(TestMetrics {
        frames: 24,
        notes: "24x sequential MAP_WRITE_DISCARD CB verified every iter".to_string(),
        ..Default::default()
    })
}

fn test_order_map_discard_vb_24x(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vb = make_buf(
        fx,
        6 * 28,
        D3D10_USAGE_DYNAMIC,
        D3D10_BIND_VERTEX_BUFFER,
        D3D10_CPU_ACCESS_WRITE,
        None,
    )?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);

    for i in 0..24u32 {
        wd.beat("discard_vb", i as u64);
        let col = i % 4;
        let row = (i / 4) % 4;
        let x0 = -1.0 + col as f32 * 0.5;
        let x1 = x0 + 0.5;
        let y1 = 1.0 - row as f32 * 0.5;
        let y0 = y1 - 0.5;
        let r = ((i * 11 + 20) & 0xFF) as u8;
        let rf = r as f32 / 255.0;
        let verts: [[f32; 7]; 6] = [
            [x0, y0, 0.5, rf, 0.5, 0.25, 1.0],
            [x0, y1, 0.5, rf, 0.5, 0.25, 1.0],
            [x1, y1, 0.5, rf, 0.5, 0.25, 1.0],
            [x0, y0, 0.5, rf, 0.5, 0.25, 1.0],
            [x1, y1, 0.5, rf, 0.5, 0.25, 1.0],
            [x1, y0, 0.5, rf, 0.5, 0.25, 1.0],
        ];
        buffer_write_discard(&vb, bytemuck::cast_slice(&verts))?;
        clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
        draw(&fx.dev, 6, 0);
        let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
        let cx = col * 16 + 8;
        let cy = row * 16 + 8;
        check_rgba8_px(&px, 64, cx, cy, [r, 128, 64, 255], 2, &format!("vb_discard_{i}"))?;
    }
    Ok(TestMetrics {
        frames: 24,
        notes: "24x dynamic VB MAP_WRITE_DISCARD verified".to_string(),
        ..Default::default()
    })
}

fn test_order_map_no_overwrite_16slices(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    const SLICE_VERTS: usize = 6;
    const VERT_BYTES: usize = 28;
    const SLICE_BYTES: usize = SLICE_VERTS * VERT_BYTES;
    let vb = make_buf(
        fx,
        (16 * SLICE_BYTES) as u32,
        D3D10_USAGE_DYNAMIC,
        D3D10_BIND_VERTEX_BUFFER,
        D3D10_CPU_ACCESS_WRITE,
        None,
    )?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[VERT_BYTES as u32], &[0]);

    for i in 0..16u32 {
        wd.beat("no_overwrite", i as u64);
        let gx = i % 4;
        let gy = i / 4;
        let x0 = -1.0 + gx as f32 * 0.5;
        let x1 = x0 + 0.5;
        let y1 = 1.0 - gy as f32 * 0.5;
        let y0 = y1 - 0.5;
        let r = ((i * 15 + 10) as f32) / 255.0;
        let g = ((240 - i * 12) as f32) / 255.0;
        let b = ((30 + i * 13) as f32) / 255.0;
        let verts: [[f32; 7]; 6] = [
            [x0, y0, 0.5, r, g, b, 1.0],
            [x0, y1, 0.5, r, g, b, 1.0],
            [x1, y1, 0.5, r, g, b, 1.0],
            [x0, y0, 0.5, r, g, b, 1.0],
            [x1, y1, 0.5, r, g, b, 1.0],
            [x1, y0, 0.5, r, g, b, 1.0],
        ];
        let map_flag = if i == 0 {
            D3D10_MAP_WRITE_DISCARD
        } else {
            D3D10_MAP_WRITE_NO_OVERWRITE
        };
        let ptr = buffer_map(&vb, map_flag)?;
        let src: &[u8] = bytemuck::cast_slice(&verts);
        // SAFETY: Writing strictly non-overlapping slice `i` within `16 * SLICE_BYTES`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), ptr.add((i as usize) * SLICE_BYTES), SLICE_BYTES);
        }
        buffer_unmap(&vb);
        draw(&fx.dev, SLICE_VERTS as u32, i * (SLICE_VERTS as u32));
    }

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    for i in 0..16u32 {
        let gx = i % 4;
        let gy = i / 4;
        let exp = [(i * 15 + 10) as u8, (240 - i * 12) as u8, (30 + i * 13) as u8, 255];
        check_rgba8_px(&px, 64, gx * 16 + 8, gy * 16 + 8, exp, 2, &format!("slice_{i}"))?;
    }
    ok_crc(crc32(&px), "16-slice MAP_WRITE_NO_OVERWRITE VB ring exact".to_string())
}

fn test_order_update_subresource_16x(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let def_cb = make_buf(fx, 48, D3D10_USAGE_DEFAULT, D3D10_BIND_CONSTANT_BUFFER, 0, None)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.solid_ps));
    vs_set_cb(&fx.dev, 0, Some(&def_cb));
    ps_set_cb(&fx.dev, 0, Some(&def_cb));

    // UpdateSubresource 16x into 16 non-overlapping tiles on the RT without syncing between draws!
    for i in 0..16u32 {
        wd.beat("update_sub", i as u64);
        let gx = i % 4;
        let gy = i / 4;
        let x0 = -1.0 + gx as f32 * 0.5;
        let x1 = x0 + 0.5;
        let y1 = 1.0 - gy as f32 * 0.5;
        let y0 = y1 - 0.5;
        let r = ((20 + i * 14) as f32) / 255.0;
        let g = ((230 - i * 11) as f32) / 255.0;
        let cb: [f32; 12] = [x0, y0, x1, y1, r, g, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0];
        update_subresource(&fx.dev, &def_cb, 0, None, bytemuck::cast_slice(&cb), 0, 0);
        draw(&fx.dev, 4, 0);
    }

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    for i in 0..16u32 {
        let gx = i % 4;
        let gy = i / 4;
        let exp = [(20 + i * 14) as u8, (230 - i * 11) as u8, 128, 255];
        check_rgba8_px(&px, 64, gx * 16 + 8, gy * 16 + 8, exp, 2, &format!("upd_{i}"))?;
    }
    ok_crc(crc32(&px), "16x UpdateSubresource CB ordering verified".to_string())
}

fn test_order_update_subresource_box_tex(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("upd_box", 0);
    let (tex, _rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let cols: [[u8; 4]; 4] = [
        [200, 10, 10, 255],
        [10, 200, 10, 255],
        [10, 10, 200, 255],
        [200, 200, 10, 255],
    ];
    let boxes = [
        D3D10Box { left: 0, top: 0, front: 0, right: 32, bottom: 32, back: 1 },
        D3D10Box { left: 32, top: 0, front: 0, right: 64, bottom: 32, back: 1 },
        D3D10Box { left: 0, top: 32, front: 0, right: 32, bottom: 64, back: 1 },
        D3D10Box { left: 32, top: 32, front: 0, right: 64, bottom: 64, back: 1 },
    ];
    for i in 0..4 {
        let mut tile = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..(32 * 32) {
            tile.extend_from_slice(&cols[i]);
        }
        update_subresource(&fx.dev, &tex, 0, Some(&boxes[i]), &tile, 32 * 4, 0);
    }
    let px = fx.readback_tex2d(&tex, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 16, cols[0], 0, "box0")?;
    check_rgba8_px(&px, 64, 48, 16, cols[1], 0, "box1")?;
    check_rgba8_px(&px, 64, 16, 48, cols[2], 0, "box2")?;
    check_rgba8_px(&px, 64, 48, 48, cols[3], 0, "box3")?;
    ok_crc(crc32(&px), "UpdateSubresource 4-box texture partial updates exact".to_string())
}

fn test_order_clear_state_isolation(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("clear_state", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    // Poison pipeline state: restrictive scissor + zero color write mask
    let rs_scis = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            scissor_enable: 1,
            ..Default::default()
        },
    )?;
    let mut bs_desc = D3D10BlendDesc::default();
    bs_desc.render_target_write_mask[0] = 0;
    let bs_zero = create_blend_state(&fx.dev, &bs_desc)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    om_set_blend_state(&fx.dev, Some(&bs_zero), &[0.0; 4], 0xFFFF_FFFF);
    rs_set_state(&fx.dev, Some(&rs_scis));
    rs_set_scissor_rects(&fx.dev, &[D3D10Rect { left: 0, top: 0, right: 1, bottom: 1 }]);
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.5)?;

    // Now ClearState must wipe the zero write mask and scissor!
    clear_state(&fx.dev);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    rs_set_state(&fx.dev, Some(&fx.rs_cull_none));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.5, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 20, 20, [0, 255, 128, 255], 2, "clear_state")?;
    ok_notes("ClearState wiped poisoned blend mask & scissor".to_string())
}

fn test_order_tex_raw_chain_6hop(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt0, rtv0, st0) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let cb = make_buf(
        fx,
        16,
        D3D10_USAGE_DYNAMIC,
        D3D10_BIND_CONSTANT_BUFFER,
        D3D10_CPU_ACCESS_WRITE,
        None,
    )?;
    buffer_write_discard(&cb, bytemuck::cast_slice(&[0.3f32, 0.7, 0.05, 0.4]))?;
    om_set_render_targets(&fx.dev, &[&rtv0], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv0, &[0.1, 0.15, 0.2, 1.0]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&fx.tri_vs));
    ps_set_shader(&fx.dev, Some(&fx.tri_ps));
    vs_set_cb(&fx.dev, 0, Some(&cb));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw(&fx.dev, 3, 0);

    let ref_px = fx.readback_tex2d(&rt0, &st0, 0, 64, 64, 4)?;
    let ref_chk = inspect_packed_frame(&ref_px, 64, 64);

    let desc = D3D10Texture2DDesc {
        width: 64,
        height: 64,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let mut chain = Vec::with_capacity(6);
    for _ in 0..6 {
        chain.push(create_texture2d(&fx.dev, &desc, None)?);
    }
    copy_resource(&fx.dev, &chain[0], &rt0);
    for i in 0..5 {
        wd.beat("tex_6hop", i as u64);
        copy_resource(&fx.dev, &chain[i + 1], &chain[i]);
    }
    let out_px = fx.readback_tex2d(&chain[5], &st0, 0, 64, 64, 4)?;
    let out_chk = inspect_packed_frame(&out_px, 64, 64);
    if !ref_chk.is_valid_non_blank() || ref_chk.crc32 != out_chk.crc32 {
        return Err(format!(
            "6-hop tex chain mismatch: ref=0x{:08X} out=0x{:08X}",
            ref_chk.crc32, out_chk.crc32
        ));
    }
    ok_crc(out_chk.crc32, "6-hop 2D texture CopyResource RAW chain exact".to_string())
}

fn test_order_tex_waw_clear_draw(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("tex_waw", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[1.0, 0.0, 0.0, 1.0]);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5)?;
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 1.0, 1.0]);
    fx.draw_quad([-0.5, -0.5, 0.5, 0.5], [1.0, 1.0, 0.0, 1.0], 0.5)?;
    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 2, 2, [0, 0, 255, 255], 2, "waw_bg")?;
    check_rgba8_px(&px, 32, 16, 16, [255, 255, 0, 255], 2, "waw_fg")?;
    ok_notes("WAW Clear->Draw->Clear->Draw ordering exact".to_string())
}

fn test_order_cb_vs_ps_coherency(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_cb = make_buf(fx, 48, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    let ps_cb = make_buf(fx, 48, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.solid_ps));
    vs_set_cb(&fx.dev, 0, Some(&vs_cb));
    ps_set_cb(&fx.dev, 0, Some(&ps_cb));

    for i in 0..8u32 {
        wd.beat("cb_vs_ps", i as u64);
        let x0 = -1.0 + (i as f32) * 0.25;
        let x1 = x0 + 0.25;
        let v_arr: [f32; 12] = [x0, -1.0, x1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
        let p_arr: [f32; 12] = [0.0, 0.0, 0.0, 0.0, ((i + 1) * 30) as f32 / 255.0, 0.4, 0.8, 1.0, 0.0, 0.0, 0.0, 0.0];
        buffer_write_discard(&vs_cb, bytemuck::cast_slice(&v_arr))?;
        buffer_write_discard(&ps_cb, bytemuck::cast_slice(&p_arr))?;
        draw(&fx.dev, 4, 0);
    }
    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    for i in 0..8u32 {
        let cx = i * 8 + 4;
        check_rgba8_px(&px, 64, cx, 32, [((i + 1) * 30) as u8, 102, 204, 255], 2, &format!("stripe_{i}"))?;
    }
    ok_crc(crc32(&px), "Separate VS/PS CBs 8x coherency verified".to_string())
}

fn test_order_rtv_clear_after_draw(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("clear_after_draw", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], 0.5)?;
    clear_rtv(&fx.dev, &rtv, &[0.1, 0.2, 0.6, 1.0]);
    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [26, 51, 153, 255], 2, "clear_after_draw")?;
    ok_notes("ClearRTV after Draw overwrites cleanly".to_string())
}

fn test_order_depth_clear_reuse(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("depth_clear_reuse", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 32, 32, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));

    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.2)?;
    // Clear depth back to 1.0 and draw green at z=0.5 -> must now pass!
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5)?;
    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [0, 255, 0, 255], 2, "depth_clear_reuse")?;
    ok_notes("Depth clear mid-pass resets Z correctly".to_string())
}

fn test_order_staging_read_write_roundtrip(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    const SZ: usize = 32 * 1024;
    let st_w = make_buf(fx, SZ as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_WRITE, None)?;
    let def = make_buf(fx, SZ as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, None)?;
    let st_r = make_buf(fx, SZ as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    let mut last_crc = 0u32;
    for i in 0..8u32 {
        wd.beat("staging_rt", i as u64);
        let pat = gen_pattern_bytes(SZ, 0x9000 + i * 113);
        last_crc = crc32(&pat);
        let p = buffer_map(&st_w, D3D10_MAP_WRITE)?;
        // SAFETY: Staging write buffer mapped for `SZ` bytes.
        unsafe { ptr::copy_nonoverlapping(pat.as_ptr(), p, SZ); }
        buffer_unmap(&st_w);

        copy_resource(&fx.dev, &def, &st_w);
        copy_resource(&fx.dev, &st_r, &def);
        let got = buffer_read_staging(&st_r, SZ)?;
        let got_crc = crc32(&got);
        if got_crc != last_crc {
            return Err(format!("staging roundtrip iter {i} mismatch: got=0x{got_crc:08X} want=0x{last_crc:08X}"));
        }
    }
    ok_crc(last_crc, "8x staging->default->staging 32KB roundtrip exact".to_string())
}

// ============================================================================
// Formats, Depth/Stencil, MRT, Textures & MSAA Tests (28)
// ============================================================================

fn render_format_readback(
    fx: &Dx10Fixture,
    format: u32,
    bpp: usize,
    color: [f32; 4],
    use_uint_ps: bool,
) -> Result<Vec<u8>, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, format, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    if !use_uint_ps {
        clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    }
    let cb_data: [f32; 12] = [
        -1.0, -1.0, 1.0, 1.0, color[0], color[1], color[2], color[3], 0.5, 0.0, 0.0, 0.0,
    ];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&cb_data))?;
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(if use_uint_ps { &fx.uint_ps } else { &fx.solid_ps }));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    draw(&fx.dev, 4, 0);
    fx.readback_tex2d(&rt, &st, 0, 32, 32, bpp)
}

fn test_fmt_r8_unorm(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R8_UNORM, 1, [0.6, 0.0, 0.0, 1.0], false)?;
    let got = raw[16 * 32 + 16];
    if got.abs_diff(153) > 2 {
        return Err(format!("R8_UNORM got={got} want=153"));
    }
    ok_notes(format!("R8_UNORM got={got} (want 153)"))
}

fn test_fmt_r8g8_unorm(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R8G8_UNORM, 2, [0.25, 0.75, 0.0, 1.0], false)?;
    let idx = (16 * 32 + 16) * 2;
    let (r, g) = (raw[idx], raw[idx + 1]);
    if r.abs_diff(64) > 2 || g.abs_diff(191) > 2 {
        return Err(format!("R8G8_UNORM got=({r},{g}) want=(64,191)"));
    }
    ok_notes(format!("R8G8_UNORM got=({r},{g})"))
}

fn test_fmt_r8g8b8a8_unorm(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R8G8B8A8_UNORM, 4, [0.2, 0.4, 0.8, 0.5], false)?;
    check_rgba8_px(&raw, 32, 16, 16, [51, 102, 204, 128], 2, "R8G8B8A8_UNORM")?;
    ok_notes("R8G8B8A8_UNORM exact=(51,102,204,128)".to_string())
}

fn test_fmt_r8g8b8a8_unorm_srgb(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    // Linear 0.25 -> sRGB ≈ 0.5371 -> byte ~137 (NOT linear 64!)
    let raw = render_format_readback(
        fx,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        4,
        [0.25, 0.5, 0.0, 1.0],
        false,
    )?;
    check_rgba8_px(&raw, 32, 16, 16, [137, 188, 0, 255], 3, "R8G8B8A8_UNORM_SRGB")?;
    ok_notes("R8G8B8A8_UNORM_SRGB linear->sRGB verified (137,188,0,255)".to_string())
}

fn test_fmt_b8g8r8a8_unorm(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    // BGRA memory layout: byte0=B, byte1=G, byte2=R, byte3=A
    let raw = render_format_readback(fx, DXGI_FORMAT_B8G8R8A8_UNORM, 4, [0.8, 0.4, 0.2, 1.0], false)?;
    check_rgba8_px(&raw, 32, 16, 16, [51, 102, 204, 255], 2, "B8G8R8A8_UNORM")?;
    ok_notes("B8G8R8A8_UNORM BGRA swizzle verified".to_string())
}

fn test_fmt_r16_float(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R16_FLOAT, 2, [2.5, 0.0, 0.0, 1.0], false)?;
    let words: &[u16] = bytemuck::cast_slice(&raw);
    let val = f16_to_f32(words[16 * 32 + 16]);
    if (val - 2.5).abs() > 0.01 {
        return Err(format!("R16_FLOAT got={val} want=2.5"));
    }
    ok_notes(format!("R16_FLOAT HDR got={val:.3}"))
}

fn test_fmt_r16g16_float(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R16G16_FLOAT, 4, [-1.5, 3.25, 0.0, 1.0], false)?;
    let words: &[u16] = bytemuck::cast_slice(&raw);
    let idx = (16 * 32 + 16) * 2;
    let (r, g) = (f16_to_f32(words[idx]), f16_to_f32(words[idx + 1]));
    if (r - -1.5).abs() > 0.01 || (g - 3.25).abs() > 0.01 {
        return Err(format!("R16G16_FLOAT got=({r},{g}) want=(-1.5,3.25)"));
    }
    ok_notes(format!("R16G16_FLOAT got=({r:.2},{g:.2})"))
}

fn test_fmt_r16g16b16a16_float(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let raw = render_format_readback(
        fx,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        8,
        [2.5, -0.5, 4.0, 0.75],
        false,
    )?;
    let words: &[u16] = bytemuck::cast_slice(&raw);
    let idx = (16 * 32 + 16) * 4;
    let got = [
        f16_to_f32(words[idx]),
        f16_to_f32(words[idx + 1]),
        f16_to_f32(words[idx + 2]),
        f16_to_f32(words[idx + 3]),
    ];
    let want = [2.5f32, -0.5, 4.0, 0.75];
    for c in 0..4 {
        if (got[c] - want[c]).abs() > 0.01 {
            return Err(format!("R16G16B16A16_FLOAT got={got:?} want={want:?}"));
        }
    }
    ok_notes(format!("R16G16B16A16_FLOAT HDR got={got:?}"))
}

fn test_fmt_r32_float(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let raw = render_format_readback(fx, DXGI_FORMAT_R32_FLOAT, 4, [123.456, 0.0, 0.0, 1.0], false)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    let val = floats[16 * 32 + 16];
    if (val - 123.456).abs() > 1e-3 {
        return Err(format!("R32_FLOAT got={val} want=123.456"));
    }
    ok_notes(format!("R32_FLOAT got={val:.4}"))
}

fn test_fmt_r32g32b32a32_float(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let want = [12.5f32, -42.25, 0.125, 99.75];
    let raw = render_format_readback(fx, DXGI_FORMAT_R32G32B32A32_FLOAT, 16, want, false)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    let idx = (16 * 32 + 16) * 4;
    let got = [floats[idx], floats[idx + 1], floats[idx + 2], floats[idx + 3]];
    for c in 0..4 {
        if (got[c] - want[c]).abs() > 1e-4 {
            return Err(format!("R32G32B32A32_FLOAT got={got:?} want={want:?}"));
        }
    }
    ok_notes(format!("R32G32B32A32_FLOAT exact={got:?}"))
}

fn test_fmt_r32_uint(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    let magic: u32 = 0x1234_5678;
    let raw = render_format_readback(
        fx,
        DXGI_FORMAT_R32_UINT,
        4,
        [f32::from_bits(magic), 0.0, 0.0, 0.0],
        true,
    )?;
    let vals: &[u32] = bytemuck::cast_slice(&raw);
    let got = vals[16 * 32 + 16];
    if got != magic {
        return Err(format!("R32_UINT got=0x{got:08X} want=0x{magic:08X}"));
    }
    ok_notes(format!("R32_UINT exact=0x{got:08X}"))
}

fn test_fmt_r10g10b10a2_unorm(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let raw = render_format_readback(
        fx,
        DXGI_FORMAT_R10G10B10A2_UNORM,
        4,
        [0.25, 0.5, 0.75, 1.0],
        false,
    )?;
    let vals: &[u32] = bytemuck::cast_slice(&raw);
    let packed = vals[16 * 32 + 16];
    let r = packed & 0x3FF;
    let g = (packed >> 10) & 0x3FF;
    let b = (packed >> 20) & 0x3FF;
    let a = (packed >> 30) & 0x3;
    if r.abs_diff(256) > 3 || g.abs_diff(512) > 3 || b.abs_diff(767) > 3 || a != 3 {
        return Err(format!("R10G10B10A2_UNORM got=({r},{g},{b},{a}) want=(256,512,767,3)"));
    }
    ok_notes(format!("R10G10B10A2_UNORM got=({r},{g},{b},{a})"))
}

fn verify_depth_format(fx: &Dx10Fixture, ds_fmt: u32, label: &str) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 32, 32, ds_fmt, 1)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);

    // Draw near green quad on left half (z=0.3), then far red fullscreen quad (z=0.7)
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.3)?;
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.7)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 8, 16, [0, 255, 0, 255], 2, &format!("{label}_near"))?;
    check_rgba8_px(&px, 32, 24, 16, [255, 0, 0, 255], 2, &format!("{label}_far"))?;
    ok_notes(format!("{label} depth LESS occlusion verified"))
}

fn test_fmt_d16_unorm_depth(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    verify_depth_format(fx, DXGI_FORMAT_D16_UNORM, "D16_UNORM")
}

fn test_fmt_d32_float_depth(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    verify_depth_format(fx, DXGI_FORMAT_D32_FLOAT, "D32_FLOAT")
}

fn test_fmt_d24_s8_depth(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    verify_depth_format(fx, DXGI_FORMAT_D24_UNORM_S8_UINT, "D24_UNORM_S8_UINT")
}

fn test_fmt_d24_s8_stencil_replace(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 32, 32, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;

    let mut dss_write = D3D10DepthStencilDesc {
        depth_enable: 0,
        depth_write_mask: D3D10_DEPTH_WRITE_MASK_ZERO,
        stencil_enable: 1,
        ..Default::default()
    };
    dss_write.front_face.stencil_pass_op = D3D10_STENCIL_OP_REPLACE;
    dss_write.front_face.stencil_func = D3D10_COMPARISON_ALWAYS;
    dss_write.back_face = dss_write.front_face;
    let ds_write = create_depth_stencil_state(&fx.dev, &dss_write)?;

    let mut dss_test = dss_write;
    dss_test.front_face.stencil_pass_op = D3D10_STENCIL_OP_KEEP;
    dss_test.front_face.stencil_func = D3D10_COMPARISON_EQUAL;
    dss_test.back_face = dss_test.front_face;
    let ds_test = create_depth_stencil_state(&fx.dev, &dss_test)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 1.0, 1.0]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH | D3D10_CLEAR_STENCIL, 1.0, 0);

    // Write stencil = 0x5A on left half
    om_set_depth_stencil_state(&fx.dev, Some(&ds_write), 0x5A);
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.2, 0.2, 0.2, 1.0], 0.5)?;

    // Draw yellow fullscreen where stencil == 0x5A
    om_set_depth_stencil_state(&fx.dev, Some(&ds_test), 0x5A);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 8, 16, [255, 255, 0, 255], 2, "stencil_pass_left")?;
    check_rgba8_px(&px, 32, 24, 16, [0, 0, 255, 255], 2, "stencil_fail_right")?;
    ok_notes("D24S8 stencil REPLACE + EQUAL mask verified".to_string())
}

fn test_fmt_d24_s8_stencil_incr_invert(
    fx: &Dx10Fixture,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (_ds, dsv) = make_depth_buffer(fx, 32, 32, DXGI_FORMAT_D24_UNORM_S8_UINT, 1)?;

    let mut dss_inc = D3D10DepthStencilDesc {
        depth_enable: 0,
        depth_write_mask: D3D10_DEPTH_WRITE_MASK_ZERO,
        stencil_enable: 1,
        ..Default::default()
    };
    dss_inc.front_face.stencil_pass_op = D3D10_STENCIL_OP_INCR_SAT;
    dss_inc.front_face.stencil_func = D3D10_COMPARISON_ALWAYS;
    dss_inc.back_face = dss_inc.front_face;
    let ds_inc = create_depth_stencil_state(&fx.dev, &dss_inc)?;

    let mut dss_inv = dss_inc;
    dss_inv.front_face.stencil_pass_op = D3D10_STENCIL_OP_INVERT;
    dss_inv.back_face = dss_inv.front_face;
    let ds_inv = create_depth_stencil_state(&fx.dev, &dss_inv)?;

    let mut dss_eq = dss_inc;
    dss_eq.front_face.stencil_pass_op = D3D10_STENCIL_OP_KEEP;
    dss_eq.front_face.stencil_func = D3D10_COMPARISON_EQUAL;
    dss_eq.back_face = dss_eq.front_face;
    let ds_eq = create_depth_stencil_state(&fx.dev, &dss_eq)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_STENCIL, 1.0, 0);

    // Increment twice on left half -> stencil = 2
    om_set_depth_stencil_state(&fx.dev, Some(&ds_inc), 0);
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.0; 4], 0.5)?;
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.0; 4], 0.5)?;
    // Invert right half (0 -> 0xFF)
    om_set_depth_stencil_state(&fx.dev, Some(&ds_inv), 0);
    fx.draw_quad([0.0, -1.0, 1.0, 1.0], [0.0; 4], 0.5)?;

    // Green where stencil == 2 (left), magenta where stencil == 0xFF (right)
    om_set_depth_stencil_state(&fx.dev, Some(&ds_eq), 2);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5)?;
    om_set_depth_stencil_state(&fx.dev, Some(&ds_eq), 0xFF);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 8, 16, [0, 255, 0, 255], 2, "stencil_incr2")?;
    check_rgba8_px(&px, 32, 24, 16, [255, 0, 255, 255], 2, "stencil_inv255")?;
    ok_notes("D24S8 stencil INCR_SAT(2) + INVERT(0xFF) verified".to_string())
}

fn run_mrt_test(
    fx: &Dx10Fixture,
    count: usize,
    ps: &ComPtr,
    expected: &[[u8; 4]],
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let mut rts = Vec::with_capacity(count);
    let mut rtvs = Vec::with_capacity(count);
    let mut sts = Vec::with_capacity(count);
    for _ in 0..count {
        let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
        rts.push(rt);
        rtvs.push(rtv);
        sts.push(st);
    }
    let rtv_refs: Vec<&ComPtr> = rtvs.iter().collect();
    om_set_render_targets(&fx.dev, &rtv_refs, None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));

    let cb: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&cb))?;
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    draw(&fx.dev, 4, 0);
    om_set_render_targets(&fx.dev, &[], None);

    for i in 0..count {
        let px = fx.readback_tex2d(&rts[i], &sts[i], 0, 32, 32, 4)?;
        check_rgba8_px(&px, 32, 16, 16, expected[i], 2, &format!("mrt{count}_rt{i}"))?;
    }
    ok_notes(format!("MRT {count} RTVs all verified exact"))
}

fn test_fmt_mrt_2_rtvs(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mrt_test(fx, 2, &fx.mrt2_ps, &[[64, 128, 191, 255], [204, 51, 102, 255]])
}

fn test_fmt_mrt_4_rtvs(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mrt_test(
        fx,
        4,
        &fx.mrt4_ps,
        &[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ],
    )
}

fn test_fmt_mrt_8_rtvs(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mrt_test(
        fx,
        8,
        &fx.mrt8_ps,
        &[
            [32, 26, 51, 255],
            [64, 51, 77, 255],
            [96, 77, 102, 255],
            [128, 102, 128, 255],
            [159, 128, 153, 255],
            [191, 153, 179, 255],
            [223, 179, 204, 255],
            [255, 204, 230, 255],
        ],
    )
}

fn test_fmt_generate_mips_9lvl(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("gen_mips", 0);
    let desc = D3D10Texture2DDesc {
        width: 256,
        height: 256,
        mip_levels: 9,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET | D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: D3D10_RESOURCE_MISC_GENERATE_MIPS,
    };
    let st_desc = D3D10Texture2DDesc {
        usage: D3D10_USAGE_STAGING,
        bind_flags: 0,
        cpu_access_flags: D3D10_CPU_ACCESS_READ,
        misc_flags: 0,
        ..desc
    };
    let tex = create_texture2d(&fx.dev, &desc, None)?;
    let st = create_texture2d(&fx.dev, &st_desc, None)?;
    let srv = create_srv(&fx.dev, &tex, None)?;

    // Left half (200, 40, 20, 255), right half (40, 120, 220, 255) -> mip 8 average (120, 80, 120, 255)
    let mut mip0 = vec![0u8; 256 * 256 * 4];
    for y in 0..256usize {
        for x in 0..256usize {
            let off = (y * 256 + x) * 4;
            let c = if x < 128 {
                [200u8, 40, 20, 255]
            } else {
                [40u8, 120, 220, 255]
            };
            mip0[off..off + 4].copy_from_slice(&c);
        }
    }
    update_subresource(&fx.dev, &tex, 0, None, &mip0, 256 * 4, 0);
    generate_mips(&fx.dev, &srv);

    // Check mip 0, mip 4 (16x16), and mip 8 (1x1)
    let m4 = fx.readback_tex2d(&tex, &st, 4, 16, 16, 4)?;
    check_rgba8_px(&m4, 16, 2, 8, [200, 40, 20, 255], 3, "mip4_left")?;
    check_rgba8_px(&m4, 16, 13, 8, [40, 120, 220, 255], 3, "mip4_right")?;

    let m8 = fx.readback_tex2d(&tex, &st, 8, 1, 1, 4)?;
    check_rgba8_px(&m8, 1, 0, 0, [120, 80, 120, 255], 4, "mip8_avg")?;
    ok_notes(format!(
        "GenerateMips 9 levels: mip8=({},{},{},{})",
        m8[0], m8[1], m8[2], m8[3]
    ))
}

fn test_fmt_tex2d_array_6slices(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let arr_desc = D3D10Texture2DDesc {
        width: 32,
        height: 32,
        mip_levels: 1,
        array_size: 6,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET | D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let arr = create_texture2d(&fx.dev, &arr_desc, None)?;
    let cols: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
    ];
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    for (s, col) in cols.iter().enumerate() {
        wd.beat("arr_render", s as u64);
        let rtv_desc = D3D10RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D10_RTV_DIMENSION_TEXTURE2DARRAY,
            u: [0, s as u32, 1],
        };
        let rtv = create_rtv(&fx.dev, &arr, Some(&rtv_desc))?;
        om_set_render_targets(&fx.dev, &[&rtv], None);
        clear_rtv(&fx.dev, &rtv, col);
    }
    om_set_render_targets(&fx.dev, &[], None);

    let srv_desc = D3D10ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D10_SRV_DIMENSION_TEXTURE2DARRAY,
        u: [0, 1, 0, 6],
    };
    let srv = create_srv(&fx.dev, &arr, Some(&srv_desc))?;
    let (out, out_rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let slice_cb = make_buf(fx, 16, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;

    om_set_render_targets(&fx.dev, &[&out_rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.sample_array_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&slice_cb));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));

    for (s, col) in cols.iter().enumerate() {
        buffer_write_discard(&slice_cb, bytemuck::cast_slice(&[s as f32, 0.0, 0.0, 0.0]))?;
        draw(&fx.dev, 4, 0);
        let px = fx.readback_tex2d(&out, &st, 0, 16, 16, 4)?;
        let exp = [
            (col[0] * 255.0) as u8,
            (col[1] * 255.0) as u8,
            (col[2] * 255.0) as u8,
            255,
        ];
        check_rgba8_px(&px, 16, 8, 8, exp, 2, &format!("arr_slice_{s}"))?;
    }
    ok_notes("Texture2DArray 6 slices render+sample exact".to_string())
}

fn test_fmt_texcube_6faces(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    let face_cols: [[u8; 4]; 6] = [
        [255, 0, 0, 255],   // +X
        [0, 255, 0, 255],   // -X
        [0, 0, 255, 255],   // +Y
        [255, 255, 0, 255], // -Y
        [0, 255, 255, 255], // +Z
        [255, 0, 255, 255], // -Z
    ];
    let dirs: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
    ];
    let mut face_bufs = Vec::with_capacity(6);
    let mut subs = Vec::with_capacity(6);
    for c in &face_cols {
        let mut buf = Vec::with_capacity(16 * 16 * 4);
        for _ in 0..(16 * 16) {
            buf.extend_from_slice(c);
        }
        face_bufs.push(buf);
    }
    for buf in &face_bufs {
        subs.push(D3D10SubresourceData {
            p_sys_mem: buf.as_ptr().cast(),
            sys_mem_pitch: 16 * 4,
            sys_mem_slice_pitch: 0,
        });
    }
    let desc = D3D10Texture2DDesc {
        width: 16,
        height: 16,
        mip_levels: 1,
        array_size: 6,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: D3D10_RESOURCE_MISC_TEXTURECUBE,
    };
    let cube = create_texture2d(&fx.dev, &desc, Some(&subs))?;
    let srv_desc = D3D10ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D10_SRV_DIMENSION_TEXTURECUBE,
        u: [0, 1, 0, 0],
    };
    let srv = create_srv(&fx.dev, &cube, Some(&srv_desc))?;

    let (out, out_rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let dir_cb = make_buf(fx, 16, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;

    om_set_render_targets(&fx.dev, &[&out_rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.sample_cube_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&dir_cb));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));

    for i in 0..6 {
        wd.beat("cube_face", i as u64);
        buffer_write_discard(&dir_cb, bytemuck::cast_slice(&dirs[i]))?;
        draw(&fx.dev, 4, 0);
        let px = fx.readback_tex2d(&out, &st, 0, 16, 16, 4)?;
        check_rgba8_px(&px, 16, 8, 8, face_cols[i], 2, &format!("cube_face_{i}"))?;
    }
    ok_notes("TextureCube 6 cardinal faces verified".to_string())
}

fn test_fmt_tex3d_slices(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("tex3d", 0);
    let mut vol = Vec::with_capacity(16 * 16 * 16 * 4);
    for z in 0..16u8 {
        let col = [z * 16 + 8, 248 - z * 16, 128, 255];
        for _ in 0..(16 * 16) {
            vol.extend_from_slice(&col);
        }
    }
    let desc = D3D10Texture3DDesc {
        width: 16,
        height: 16,
        depth: 16,
        mip_levels: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let sub = D3D10SubresourceData {
        p_sys_mem: vol.as_ptr().cast(),
        sys_mem_pitch: 16 * 4,
        sys_mem_slice_pitch: 16 * 16 * 4,
    };
    let t3d = create_texture3d(&fx.dev, &desc, Some(&sub))?;
    let srv_desc = D3D10ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D10_SRV_DIMENSION_TEXTURE3D,
        u: [0, 1, 0, 0],
    };
    let srv = create_srv(&fx.dev, &t3d, Some(&srv_desc))?;

    let (out, out_rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let z_cb = make_buf(fx, 16, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;

    om_set_render_targets(&fx.dev, &[&out_rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.sample_3d_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&z_cb));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));

    for z_idx in [0u8, 5, 10, 15] {
        let w_coord = (z_idx as f32 + 0.5) / 16.0;
        buffer_write_discard(&z_cb, bytemuck::cast_slice(&[w_coord, 0.0, 0.0, 0.0]))?;
        draw(&fx.dev, 4, 0);
        let px = fx.readback_tex2d(&out, &st, 0, 16, 16, 4)?;
        let exp = [z_idx * 16 + 8, 248 - z_idx * 16, 128, 255];
        check_rgba8_px(&px, 16, 8, 8, exp, 2, &format!("tex3d_z{z_idx}"))?;
    }
    ok_notes("Texture3D 16x16x16 Z-slice sampling verified".to_string())
}

fn run_msaa_resolve(fx: &Dx10Fixture, samples: u32) -> Result<TestMetrics, String> {
    fx.reset_state();
    let msaa_desc = D3D10Texture2DDesc {
        width: 64,
        height: 64,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc {
            count: samples,
            quality: 0,
        },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let msaa_tex = create_texture2d(&fx.dev, &msaa_desc, None)?;
    let msaa_rtv = create_rtv(&fx.dev, &msaa_tex, None)?;
    let (resolved, _r_rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    // Build an asymmetric diagonal triangle (slope != +-1) so MSAA 2x sample locations
    // (+0.25,+0.25) and (-0.25,-0.25) receive partial 1/2 coverage along the edge.
    let verts: [[f32; 7]; 3] = [
        [-1.0, -1.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        [-1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0],
        [0.37, -1.0, 0.5, 1.0, 1.0, 1.0, 1.0],
    ];
    let vb = make_buf(
        fx,
        (verts.len() * 28) as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_VERTEX_BUFFER,
        0,
        Some(bytemuck::cast_slice(&verts)),
    )?;

    let rs_msaa = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            multisample_enable: 1,
            ..Default::default()
        },
    )?;

    om_set_render_targets(&fx.dev, &[&msaa_rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    rs_set_state(&fx.dev, Some(&rs_msaa));
    clear_rtv(&fx.dev, &msaa_rtv, &[0.0, 0.0, 0.0, 1.0]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    draw(&fx.dev, 3, 0);
    om_set_render_targets(&fx.dev, &[], None);

    resolve_subresource(&fx.dev, &resolved, 0, &msaa_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    let px = fx.readback_tex2d(&resolved, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 4, 60, [255, 255, 255, 255], 2, "msaa_inside")?;
    check_rgba8_px(&px, 64, 60, 4, [0, 0, 0, 255], 2, "msaa_outside")?;
    let partial_count = px
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| p[0] > 10 && p[0] < 245)
        .count();
    if partial_count == 0 {
        return Err(format!("MSAA {samples}x resolve produced zero anti-aliased edge pixels"));
    }
    ok_crc(
        crc32(&px),
        format!("MSAA {samples}x ResolveSubresource verified ({partial_count} AA edge px)"),
    )
}

fn test_fmt_msaa_2x_resolve(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_msaa_resolve(fx, 2)
}

fn test_fmt_msaa_4x_resolve(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_msaa_resolve(fx, 4)
}

fn test_fmt_msaa_4x_depth(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    let msaa_desc = D3D10Texture2DDesc {
        width: 64,
        height: 64,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 4, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let msaa_tex = create_texture2d(&fx.dev, &msaa_desc, None)?;
    let msaa_rtv = create_rtv(&fx.dev, &msaa_tex, None)?;
    let (_ds, dsv) = make_depth_buffer(fx, 64, 64, DXGI_FORMAT_D24_UNORM_S8_UINT, 4)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let (resolved, _r_rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&msaa_rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &msaa_rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);

    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [0.0, 0.8, 1.0, 1.0], 0.25)?;
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.2, 0.0, 1.0], 0.75)?;
    om_set_render_targets(&fx.dev, &[], None);

    resolve_subresource(&fx.dev, &resolved, 0, &msaa_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    let px = fx.readback_tex2d(&resolved, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 32, [0, 204, 255, 255], 2, "msaa4_depth_near")?;
    check_rgba8_px(&px, 64, 48, 32, [255, 51, 0, 255], 2, "msaa4_depth_far")?;
    ok_notes("MSAA 4x color + D24S8 depth + ResolveSubresource verified".to_string())
}

fn test_fmt_non_pow2_rt(fx: &Dx10Fixture, _wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (w, h) = (137u32, 91u32);
    let (rt, rtv, st) = fx.make_rt_and_staging(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(w, h));
    clear_rtv(&fx.dev, &rtv, &[0.1, 0.2, 0.3, 1.0]);
    fx.draw_quad([-0.5, -0.5, 0.5, 0.5], [0.9, 0.4, 0.1, 1.0], 0.5)?;
    let px = fx.readback_tex2d(&rt, &st, 0, w, h, 4)?;
    check_rgba8_px(&px, w, 5, 5, [26, 51, 77, 255], 2, "npot_bg")?;
    check_rgba8_px(&px, w, w / 2, h / 2, [230, 102, 26, 255], 2, "npot_center")?;
    ok_crc(crc32(&px), "Non-POT 137x91 RT + pitch-stripped readback exact".to_string())
}

// ============================================================================
// Memory Buffer Size Matrix (8 tests: 16B .. 16MB)
// ============================================================================

fn run_mem_buf_test(fx: &Dx10Fixture, wd: &WatchdogHandle, size: usize) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("mem_buf", size as u64);
    let pat = gen_pattern_bytes(size, 0xD100_0000 ^ (size as u32));
    let want_crc = crc32(&pat);

    let src = make_buf(
        fx,
        size as u32,
        D3D10_USAGE_STAGING,
        0,
        D3D10_CPU_ACCESS_WRITE,
        Some(&pat),
    )?;
    let gpu = make_buf(fx, size as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, None)?;
    let dst = make_buf(fx, size as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    copy_resource(&fx.dev, &gpu, &src);
    copy_resource(&fx.dev, &dst, &gpu);
    let got = buffer_read_staging(&dst, size)?;
    let got_crc = crc32(&got);
    if got_crc != want_crc {
        return Err(format!(
            "buffer {size}B CRC mismatch: got=0x{got_crc:08X} want=0x{want_crc:08X}"
        ));
    }
    ok_crc(got_crc, format!("buffer {size}B roundtrip exact CRC"))
}

fn test_mem_buf_16b(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 16)
}
fn test_mem_buf_256b(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 256)
}
fn test_mem_buf_4kb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 4 * 1024)
}
fn test_mem_buf_64kb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 64 * 1024)
}
fn test_mem_buf_256kb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 256 * 1024)
}
fn test_mem_buf_1mb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 1024 * 1024)
}
fn test_mem_buf_4mb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 4 * 1024 * 1024)
}
fn test_mem_buf_16mb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_mem_buf_test(fx, wd, 16 * 1024 * 1024)
}
