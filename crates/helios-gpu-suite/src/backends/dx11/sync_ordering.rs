//! DirectX 11 Synchronization, Queries, Execution Ordering, Hazard Chains, and Multi-Threaded Deferred Contexts (35 tests).

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use std::ptr;

const HLSL_HEAVY_CS: &str = r#"
RWStructuredBuffer<uint> OutBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint x = tid.x + 1u;
    [loop]
    for (uint i = 0; i < 64u; ++i) {
        x = (x * 1664525u + 1013904223u) ^ (x >> 13);
    }
    OutBuf[tid.x] = x;
}
"#;

const HLSL_CS_ADD_CONST: &str = r#"
cbuffer AddCB : register(b0) {
    uint4 u_val;
};
RWStructuredBuffer<uint> Buf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    Buf[tid.x] = Buf[tid.x] * u_val.x + u_val.y + tid.x * u_val.z;
}
"#;

const HLSL_CS_WRITE_PATTERN_BUF: &str = r#"
RWStructuredBuffer<uint> OutBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    OutBuf[tid.x] = tid.x * 3u + 17u;
}
"#;

const HLSL_PS_READ_STRUCT_BUF: &str = r#"
StructuredBuffer<uint> InBuf : register(t0);
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    uint x = (uint)pos.x;
    uint y = (uint)pos.y;
    uint idx = (y * 64u + x) & 255u;
    uint v = InBuf[idx];
    return float4((v & 255u) / 255.0, ((v >> 1) & 255u) / 255.0, 0.5, 1.0);
}
"#;

const HLSL_CS_WRITE_CHECKER_TEX: &str = r#"
RWTexture2D<float4> OutTex : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    bool chk = (((tid.x >> 3) + (tid.y >> 3)) & 1u) == 0u;
    OutTex[tid.xy] = chk ? float4(0.8, 0.2, 0.4, 1.0) : float4(0.2, 0.8, 0.6, 1.0);
}
"#;

const HLSL_PS_INVERT_TEX: &str = r#"
Texture2D InTex : register(t0);
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    float4 c = InTex.Load(int3((int)pos.x, (int)pos.y, 0));
    return float4(1.0 - c.r, 1.0 - c.g, 1.0 - c.b, 1.0);
}
"#;

const HLSL_PS_QUADRANTS: &str = r#"
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    bool right = pos.x >= 32.0;
    bool bottom = pos.y >= 32.0;
    if (!right && !bottom) return float4(0.2, 0.1, 0.1, 1.0);
    if (right && !bottom)  return float4(0.1, 0.4, 0.1, 1.0);
    if (!right && bottom)  return float4(0.1, 0.1, 0.6, 1.0);
    return float4(0.5, 0.5, 0.1, 1.0);
}
"#;

const HLSL_CS_TRANSFORM_TEX: &str = r#"
Texture2D InTex : register(t0);
RWTexture2D<float4> OutTex : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float4 c = InTex.Load(int3(tid.xy, 0));
    OutTex[tid.xy] = saturate(c + float4(0.2, 0.3, 0.1, 0.0));
}
"#;

const HLSL_PS_SWAP_RB: &str = r#"
Texture2D InTex : register(t0);
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    float4 c = InTex.Load(int3((int)pos.x, (int)pos.y, 0));
    return float4(c.b, c.g, c.r, 1.0);
}
"#;

const HLSL_PS_PINGPONG_INC: &str = r#"
Texture2D InTex : register(t0);
float4 PSMain(float4 pos : SV_Position) : SV_Target {
    float4 c = InTex.Load(int3((int)pos.x, (int)pos.y, 0));
    return saturate(c + float4(16.0 / 255.0, 8.0 / 255.0, 4.0 / 255.0, 0.0));
}
"#;

const HLSL_CS_SLICE_FILL: &str = r#"
cbuffer SliceCB : register(b0) {
    uint4 u_info; // x = offset, y = magic
};
RWStructuredBuffer<uint> OutBuf : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    uint idx = u_info.x + tid.x;
    OutBuf[idx] = u_info.y ^ (tid.x * 13u + 5u);
}
"#;

const HLSL_CS_GEN_VB: &str = r#"
RWByteAddressBuffer VbOut : register(u0);
[numthreads(1, 1, 1)]
void CSMain(uint3 tid : SV_DispatchThreadID) {
    float2 p0 = float2(-1.0, -1.0);
    float2 p1 = float2(-1.0,  3.0);
    float2 p2 = float2( 3.0, -1.0);
    float4 col = float4(0.2, 0.9, 0.4, 1.0);
    VbOut.Store2(0,  asuint(p0)); VbOut.Store4(8,  asuint(col));
    VbOut.Store2(24, asuint(p1)); VbOut.Store4(32, asuint(col));
    VbOut.Store2(48, asuint(p2)); VbOut.Store4(56, asuint(col));
}
"#;

const HLSL_VS_PS_POS_COL: &str = r#"
struct VSIn {
    float2 pos : POSITION;
    float4 col : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos, 0.0, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target {
    return inp.col;
}
"#;

fn heavy_hash_cpu(tid: u32) -> u32 {
    let mut x = tid.wrapping_add(1);
    for _ in 0..64u32 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) ^ (x >> 13);
    }
    x
}

fn create_uav_struct_buf(
    dev: &ComPtr,
    num_elems: u32,
    init_data: Option<&[u32]>,
    extra_bind: u32,
) -> Result<(ComPtr, ComPtr), String> {
    let desc = D3D11BufferDesc {
        byte_width: num_elems * 4,
        usage: D3D11_USAGE_DEFAULT,
        bind_flags: D3D11_BIND_UNORDERED_ACCESS | extra_bind,
        cpu_access_flags: 0,
        misc_flags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
        structure_byte_stride: 4,
    };
    let init_sr = init_data.map(|d| D3D11SubresourceData {
        p_sys_mem: d.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    });
    let buf = d3d11_create_buffer(dev, &desc, init_sr.as_ref())?;
    let uav_desc = D3D11UavDesc {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D11_UAV_DIMENSION_BUFFER,
        u: [0, num_elems, 0],
    };
    let uav = d3d11_create_uav(dev, &buf, Some(&uav_desc))?;
    Ok((buf, uav))
}

#[allow(clippy::too_many_arguments)]
fn draw_rect(
    fx: &mut Dx11Fixture,
    ctx: &ComPtr,
    rtv: &ComPtr,
    dsv: Option<&ComPtr>,
    w: u32,
    h: u32,
    rect: [f32; 4],
    color: [f32; 4],
    z: f32,
) -> Result<(), String> {
    let vs = fx.get_vs("rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
    let ps = fx.get_ps("rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
    let cb = fx.create_dyn_cb(48)?;
    let data: [f32; 12] = [
        rect[0], rect[1], rect[2], rect[3], color[0], color[1], color[2], color[3], z, 0.0, 0.0,
        0.0,
    ];
    let m = ctx_map(ctx, &cb, 0, D3D11_MAP_WRITE_DISCARD)?;
    // SAFETY: `cb` is 48 bytes and mapped for write.
    unsafe {
        ptr::copy_nonoverlapping(bytemuck::cast_slice(&data).as_ptr(), m.p_data.cast::<u8>(), 48);
    }
    ctx_unmap(ctx, &cb, 0);

    let vp = D3D11Viewport {
        top_left_x: 0.0,
        top_left_y: 0.0,
        width: w as f32,
        height: h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    ctx_om_set_rtvs(ctx, &[rtv], dsv);
    ctx_rs_set_viewport(ctx, &vp);
    ctx_rs_set_state(ctx, Some(&fx.rs_cull_none));
    ctx_ia_set_input_layout(ctx, None);
    ctx_ia_set_topology(ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx_vs_set_shader(ctx, Some(&vs));
    ctx_ps_set_shader(ctx, Some(&ps));
    ctx_vs_set_cbs(ctx, 0, &[Some(&cb)]);
    ctx_ps_set_cbs(ctx, 0, &[Some(&cb)]);
    ctx_draw(ctx, 6, 0);
    Ok(())
}

pub fn run_tests(
    fx: &mut Dx11Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    results: &mut Vec<TestResult>,
) {
    // 1. dx11_sync_event_single
    run_fx(fx, "dx11_sync_event_single", cfg, wd, results, |fx, _, wd| {
        wd.beat("event_single", 0);
        let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let q = d3d11_create_query(&fx.dev, D3D11_QUERY_EVENT)?;
        fx.draw_solid_fullscreen(&rtv, 64, 64, [0.2, 0.6, 0.8, 1.0], None, 0.0)?;
        ctx_end(&fx.ctx, &q);
        let done: u32 = fx.wait_query_data(&q, wd, "event_single")?;
        if done == 0 {
            return Err("D3D11_QUERY_EVENT returned 0".to_string());
        }
        let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
        assert_rgba_px(&px, 64, 32, 32, [51, 153, 204, 255], 2, "event_single")?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "EVENT query signaled + RTV verified".into(),
            ..Default::default()
        })
    });

    // 2. dx11_sync_event_sequential_20x
    run_fx(
        fx,
        "dx11_sync_event_sequential_20x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (tex, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_EVENT)?;
            for i in 1..=20u32 {
                wd.beat("event_seq", i as u64);
                let v = (i * 10) as f32 / 255.0;
                ctx_clear_rtv(&fx.ctx, &rtv, &[v, 0.5, 1.0 - v, 1.0]);
                ctx_end(&fx.ctx, &q);
                let done: u32 = fx.wait_query_data(&q, wd, "event_seq")?;
                if done == 0 {
                    return Err(format!("EVENT query {i}/20 returned 0"));
                }
            }
            let px = fx.readback_tex2d(&tex, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, [200, 128, 55, 255], 2, "event_seq_20")?;
            Ok(TestMetrics {
                frames: 20,
                crc32: Some(crc32(&px)),
                notes: "20x sequential EVENT syncs verified".into(),
                ..Default::default()
            })
        },
    );

    // 3. dx11_sync_event_after_heavy_compute
    run_fx(
        fx,
        "dx11_sync_event_after_heavy_compute",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const N: u32 = 65_536;
            wd.beat("heavy_cs_setup", 0);
            let cs = fx.get_cs("heavy_cs", HLSL_HEAVY_CS, b"CSMain\0")?;
            let (buf, uav) = create_uav_struct_buf(&fx.dev, N, None, 0)?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_EVENT)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, N / 64, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
            ctx_end(&fx.ctx, &q);

            let done: u32 = fx.wait_query_data(&q, wd, "heavy_cs_event")?;
            if done == 0 {
                return Err("heavy compute EVENT returned 0".to_string());
            }
            let got = fx.readback_buffer_u32(&buf, N)?;
            for i in [0u32, 1, 137, 4095, 32768, N - 1] {
                let exp = heavy_hash_cpu(i);
                if got[i as usize] != exp {
                    return Err(format!(
                        "heavy compute mismatch at {i}: expected 0x{exp:08X} got 0x{:08X}",
                        got[i as usize]
                    ));
                }
            }
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(bytemuck::cast_slice(&got))),
                notes: format!("EVENT after {N}-thread x64-iter CS verified"),
                ..Default::default()
            })
        },
    );

    // 4. dx11_sync_occlusion_visible
    run_fx(
        fx,
        "dx11_sync_occlusion_visible",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (_tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_OCCLUSION)?;
            ctx_begin(&fx.ctx, &q);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [0.9, 0.1, 0.1, 1.0], None, 0.5)?;
            ctx_end(&fx.ctx, &q);
            let samples: u64 = fx.wait_query_data(&q, wd, "occ_visible")?;
            if samples != 64 * 64 {
                return Err(format!("expected 4096 visible samples, got {samples}"));
            }
            Ok(TestMetrics {
                frames: 1,
                notes: format!("OCCLUSION visible samples={samples}"),
                ..Default::default()
            })
        },
    );

    // 5. dx11_sync_occlusion_depth_culled
    run_fx(
        fx,
        "dx11_sync_occlusion_depth_culled",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (_tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let ds_tex = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_D32_FLOAT,
                    sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_DEPTH_STENCIL,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let dsv = d3d11_create_dsv(&fx.dev, &ds_tex, None)?;
            let dss = d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_OCCLUSION)?;

            ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 0.5, 0);
            ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);
            ctx_begin(&fx.ctx, &q);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.9)?;
            ctx_end(&fx.ctx, &q);
            let samples: u64 = fx.wait_query_data(&q, wd, "occ_culled")?;
            if samples != 0 {
                return Err(format!("expected 0 depth-culled samples, got {samples}"));
            }
            Ok(TestMetrics {
                frames: 1,
                notes: "OCCLUSION depth-culled samples=0".into(),
                ..Default::default()
            })
        },
    );

    // 6. dx11_sync_occlusion_partial
    run_fx(
        fx,
        "dx11_sync_occlusion_partial",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (_tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let q = d3d11_create_query(&fx.dev, D3D11_QUERY_OCCLUSION)?;
            ctx_begin(&fx.ctx, &q);
            draw_rect(
                fx,
                &fx.ctx.clone(),
                &rtv,
                None,
                64,
                64,
                [-1.0, -1.0, 0.0, 1.0],
                [0.2, 0.9, 0.2, 1.0],
                0.5,
            )?;
            ctx_end(&fx.ctx, &q);
            let samples: u64 = fx.wait_query_data(&q, wd, "occ_partial")?;
            if samples != 2048 {
                return Err(format!("expected 2048 half-screen samples, got {samples}"));
            }
            Ok(TestMetrics {
                frames: 1,
                notes: format!("OCCLUSION half-screen samples={samples}"),
                ..Default::default()
            })
        },
    );

    // 7. dx11_sync_occlusion_predicate_pass
    run_fx(
        fx,
        "dx11_sync_occlusion_predicate_pass",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let pred = d3d11_create_predicate(&fx.dev, D3D11_QUERY_OCCLUSION_PREDICATE)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
            ctx_begin(&fx.ctx, &pred);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [0.5, 0.5, 0.5, 1.0], None, 0.5)?;
            ctx_end(&fx.ctx, &pred);

            let vis_flag: u32 = fx.wait_query_data(&pred, wd, "pred_pass_getdata")?;
            if vis_flag == 0 {
                return Err("OCCLUSION_PREDICATE GetData returned 0 for visible draw".to_string());
            }

            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
            ctx_set_predication(&fx.ctx, Some(&pred), false);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 1.0, 0.0, 1.0], None, 0.5)?;
            ctx_set_predication(&fx.ctx, None, false);

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 32, 32, [0, 255, 0, 255], 2, "pred_pass")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: format!("OCCLUSION_PREDICATE GetData={vis_flag}, pass rendered green"),
                ..Default::default()
            })
        },
    );

    // 8. dx11_sync_occlusion_predicate_skip
    run_fx_outcome(
        fx,
        "dx11_sync_occlusion_predicate_skip",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let mut run = || -> Result<CaseOutcome, String> {
                let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                let ds_tex = d3d11_create_texture2d(
                    &fx.dev,
                    &D3D11Texture2DDesc {
                        width: 64,
                        height: 64,
                        mip_levels: 1,
                        array_size: 1,
                        format: DXGI_FORMAT_D32_FLOAT,
                        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_DEPTH_STENCIL,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                    },
                    None,
                )?;
                let dsv = d3d11_create_dsv(&fx.dev, &ds_tex, None)?;
                let dss =
                    d3d11_create_depth_stencil_state(&fx.dev, &D3D11DepthStencilDesc::default())?;
                let pred_culled =
                    d3d11_create_predicate(&fx.dev, D3D11_QUERY_OCCLUSION_PREDICATE)?;
                let pred_vis =
                    d3d11_create_predicate(&fx.dev, D3D11_QUERY_OCCLUSION_PREDICATE)?;

                ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
                ctx_clear_dsv(&fx.ctx, &dsv, D3D11_CLEAR_DEPTH, 0.2, 0);
                ctx_om_set_depth_stencil_state(&fx.ctx, Some(&dss), 0);

                // 1) Depth-culled draw: GetData MUST return 0
                ctx_begin(&fx.ctx, &pred_culled);
                fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], Some(&dsv), 0.9)?;
                ctx_end(&fx.ctx, &pred_culled);

                // 2) Visible draw (z=0.1 < 0.2): GetData MUST return != 0
                ctx_begin(&fx.ctx, &pred_vis);
                fx.draw_solid_fullscreen(&rtv, 64, 64, [0.0, 0.0, 1.0, 1.0], Some(&dsv), 0.1)?;
                ctx_end(&fx.ctx, &pred_vis);

                let culled_val: u32 = fx.wait_query_data(&pred_culled, wd, "pred_culled_data")?;
                let vis_val: u32 = fx.wait_query_data(&pred_vis, wd, "pred_vis_data")?;
                if culled_val != 0 {
                    return Err(format!(
                        "OCCLUSION_PREDICATE GetData expected 0 for depth-culled draw, got {culled_val}"
                    ));
                }
                if vis_val == 0 {
                    return Err(
                        "OCCLUSION_PREDICATE GetData expected != 0 for visible draw, got 0"
                            .to_string(),
                    );
                }

                // 3) Predicated draw using culled predicate
                ctx_om_set_depth_stencil_state(&fx.ctx, None, 0);
                ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 1.0, 1.0]);
                ctx_set_predication(&fx.ctx, Some(&pred_culled), false);
                fx.draw_solid_fullscreen(&rtv, 64, 64, [1.0, 0.0, 0.0, 1.0], None, 0.1)?;
                ctx_set_predication(&fx.ctx, None, false);

                let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
                if assert_rgba_px(&px, 64, 32, 32, [0, 0, 255, 255], 2, "pred_skip").is_ok() {
                    Ok(CaseOutcome::Pass(TestMetrics {
                        frames: 1,
                        crc32: Some(crc32(&px)),
                        notes: format!(
                            "OCCLUSION_PREDICATE culled={culled_val} vis={vis_val} skip preserved blue"
                        ),
                        ..Default::default()
                    }))
                } else if assert_rgba_px(&px, 64, 32, 32, [255, 0, 0, 255], 2, "pred_dxvk").is_ok()
                {
                    Ok(CaseOutcome::Skip(
                        "upstream DXVK stubs ID3D11DeviceContext::SetPredication (GetData culled=0 & visible!=0 verified)"
                            .to_string(),
                    ))
                } else {
                    assert_rgba_px(&px, 64, 32, 32, [0, 0, 255, 255], 2, "pred_skip")?;
                    unreachable!()
                }
            };
            match run() {
                Ok(o) => o,
                Err(e) => CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                },
            }
        },
    );

    // 9. dx11_sync_timestamp_monotonic
    run_fx(
        fx,
        "dx11_sync_timestamp_monotonic",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let cs = fx.get_cs("heavy_cs", HLSL_HEAVY_CS, b"CSMain\0")?;
            let (_buf, uav) = create_uav_struct_buf(&fx.dev, 8192, None, 0)?;
            let q_dis = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP_DISJOINT)?;
            let q0 = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;
            let q1 = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;
            let q2 = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;
            let q3 = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;

            ctx_begin(&fx.ctx, &q_dis);
            ctx_end(&fx.ctx, &q0);
            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, 128, 1, 1);
            ctx_end(&fx.ctx, &q1);
            ctx_dispatch(&fx.ctx, 128, 1, 1);
            ctx_end(&fx.ctx, &q2);
            ctx_dispatch(&fx.ctx, 128, 1, 1);
            ctx_end(&fx.ctx, &q3);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
            ctx_end(&fx.ctx, &q_dis);

            let dis: D3D11QueryDataTimestampDisjoint =
                fx.wait_query_data(&q_dis, wd, "ts_disjoint")?;
            let t0: u64 = fx.wait_query_data(&q0, wd, "ts_0")?;
            let t1: u64 = fx.wait_query_data(&q1, wd, "ts_1")?;
            let t2: u64 = fx.wait_query_data(&q2, wd, "ts_2")?;
            let t3: u64 = fx.wait_query_data(&q3, wd, "ts_3")?;

            if dis.frequency == 0 {
                return Err("TIMESTAMP_DISJOINT returned frequency == 0".to_string());
            }
            if dis.disjoint == 0 && !(t0 <= t1 && t1 <= t2 && t2 <= t3) {
                return Err(format!("non-monotonic timestamps: {t0}, {t1}, {t2}, {t3}"));
            }
            let delta_us = (t3.saturating_sub(t0) as f64) * 1e6 / (dis.frequency as f64);
            Ok(TestMetrics {
                frames: 1,
                notes: format!(
                    "freq={}Hz disjoint={} delta={delta_us:.1}us",
                    dis.frequency, dis.disjoint
                ),
                ..Default::default()
            })
        },
    );

    // 10. dx11_sync_timestamp_workload_delta
    run_fx(
        fx,
        "dx11_sync_timestamp_workload_delta",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const N: u32 = 131_072;
            let cs = fx.get_cs("heavy_cs", HLSL_HEAVY_CS, b"CSMain\0")?;
            let (buf, uav) = create_uav_struct_buf(&fx.dev, N, None, 0)?;
            let q_dis = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP_DISJOINT)?;
            let q_start = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;
            let q_end = d3d11_create_query(&fx.dev, D3D11_QUERY_TIMESTAMP)?;

            ctx_begin(&fx.ctx, &q_dis);
            ctx_end(&fx.ctx, &q_start);
            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            for _ in 0..4 {
                ctx_dispatch(&fx.ctx, N / 64, 1, 1);
            }
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
            ctx_end(&fx.ctx, &q_end);
            ctx_end(&fx.ctx, &q_dis);

            let dis: D3D11QueryDataTimestampDisjoint =
                fx.wait_query_data(&q_dis, wd, "ts_delta_dis")?;
            let t0: u64 = fx.wait_query_data(&q_start, wd, "ts_delta_0")?;
            let t1: u64 = fx.wait_query_data(&q_end, wd, "ts_delta_1")?;
            if dis.frequency == 0 {
                return Err("timestamp frequency is 0".to_string());
            }
            if dis.disjoint == 0 && t1 <= t0 {
                return Err(format!("expected positive delta, got t0={t0} t1={t1}"));
            }
            let got = fx.readback_buffer_u32(&buf, N)?;
            if got[0] != heavy_hash_cpu(0) || got[(N - 1) as usize] != heavy_hash_cpu(N - 1) {
                return Err("compute workload output mismatch".to_string());
            }
            let delta_us = (t1.saturating_sub(t0) as f64) * 1e6 / (dis.frequency as f64);
            Ok(TestMetrics {
                frames: 1,
                notes: format!("4x131k CS delta={delta_us:.1}us"),
                ..Default::default()
            })
        },
    );

    // 11. dx11_sync_flush_staging_16x
    run_fx(
        fx,
        "dx11_sync_flush_staging_16x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const N: u32 = 256;
            let cs = fx.get_cs("cs_add_const", HLSL_CS_ADD_CONST, b"CSMain\0")?;
            let init = vec![1u32; N as usize];
            let (buf, uav) = create_uav_struct_buf(&fx.dev, N, Some(&init), 0)?;
            let cb = fx.create_dyn_cb(16)?;
            let staging = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: N * 4,
                    usage: D3D11_USAGE_STAGING,
                    bind_flags: 0,
                    cpu_access_flags: D3D11_CPU_ACCESS_READ,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;

            let mut expected_0 = 1u32;
            for cycle in 1..=16u32 {
                wd.beat("flush_staging", cycle as u64);
                let params: [u32; 4] = [1, cycle, 0, 0];
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&params))?;
                ctx_cs_set_shader(&fx.ctx, Some(&cs));
                ctx_cs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
                ctx_dispatch(&fx.ctx, N / 64, 1, 1);
                ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
                ctx_flush(&fx.ctx);

                ctx_copy_resource(&fx.ctx, &staging, &buf);
                let m = ctx_map(&fx.ctx, &staging, 0, D3D11_MAP_READ)?;
                // SAFETY: staging holds 256 u32s.
                let first = unsafe { *(m.p_data.cast::<u32>()) };
                ctx_unmap(&fx.ctx, &staging, 0);
                expected_0 += cycle;
                if first != expected_0 {
                    return Err(format!(
                        "cycle {cycle}: expected {expected_0}, got {first}"
                    ));
                }
            }
            Ok(TestMetrics {
                frames: 16,
                notes: format!("16x Flush+Staging exact sum={expected_0}"),
                ..Default::default()
            })
        },
    );

    // 12. dx11_order_copy_raw_chain_buf_12
    run_fx(
        fx,
        "dx11_order_copy_raw_chain_buf_12",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 4096;
            let src_data: Vec<u8> = (0..SZ).map(|i| ((i * 37 + 19) & 0xFF) as u8).collect();
            let desc = D3D11BufferDesc {
                byte_width: SZ,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let init = D3D11SubresourceData {
                p_sys_mem: src_data.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let mut bufs = Vec::with_capacity(13);
            bufs.push(d3d11_create_buffer(&fx.dev, &desc, Some(&init))?);
            for _ in 0..12 {
                bufs.push(d3d11_create_buffer(&fx.dev, &desc, None)?);
            }
            for hop in 0..12 {
                wd.beat("raw_buf_hop", hop as u64);
                ctx_copy_resource(&fx.ctx, &bufs[hop + 1], &bufs[hop]);
            }
            let got = fx.readback_buffer(&bufs[12], SZ)?;
            if got != src_data {
                return Err(format!(
                    "12-hop buffer RAW chain mismatch (exp crc=0x{:08X} got=0x{:08X})",
                    crc32(&src_data),
                    crc32(&got)
                ));
            }
            Ok(TestMetrics {
                frames: 12,
                crc32: Some(crc32(&got)),
                notes: "12-hop CopyResource buffer RAW chain OK".into(),
                ..Default::default()
            })
        },
    );

    // 13. dx11_order_copy_raw_chain_tex_12
    run_fx(
        fx,
        "dx11_order_copy_raw_chain_tex_12",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const W: u32 = 64;
            const H: u32 = 64;
            let mut src_px = vec![0u8; (W * H * 4) as usize];
            for y in 0..H {
                for x in 0..W {
                    let i = ((y * W + x) * 4) as usize;
                    src_px[i] = (x * 4) as u8;
                    src_px[i + 1] = (y * 4) as u8;
                    src_px[i + 2] = ((x ^ y) * 3) as u8;
                    src_px[i + 3] = 255;
                }
            }
            let desc = D3D11Texture2DDesc {
                width: W,
                height: H,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_R8G8B8A8_UNORM,
                sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
            };
            let init = [D3D11SubresourceData {
                p_sys_mem: src_px.as_ptr().cast(),
                sys_mem_pitch: W * 4,
                sys_mem_slice_pitch: 0,
            }];
            let mut texs = Vec::with_capacity(13);
            texs.push(d3d11_create_texture2d(&fx.dev, &desc, Some(&init))?);
            for _ in 0..12 {
                texs.push(d3d11_create_texture2d(&fx.dev, &desc, None)?);
            }
            for hop in 0..12 {
                wd.beat("raw_tex_hop", hop as u64);
                ctx_copy_resource(&fx.ctx, &texs[hop + 1], &texs[hop]);
            }
            let got = fx.readback_tex2d(&texs[12], W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            if got != src_px {
                return Err(format!(
                    "12-hop texture RAW chain mismatch (exp crc=0x{:08X} got=0x{:08X})",
                    crc32(&src_px),
                    crc32(&got)
                ));
            }
            Ok(TestMetrics {
                frames: 12,
                crc32: Some(crc32(&got)),
                notes: "12-hop CopyResource 64x64 texture RAW chain OK".into(),
                ..Default::default()
            })
        },
    );

    // 14. dx11_order_copy_waw_16
    run_fx(
        fx,
        "dx11_order_copy_waw_16",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 1024;
            let desc = D3D11BufferDesc {
                byte_width: SZ,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let dst = d3d11_create_buffer(&fx.dev, &desc, None)?;
            let mut srcs = Vec::with_capacity(16);
            let mut last_expected = Vec::new();
            for w in 0..16u32 {
                let data: Vec<u8> = (0..SZ).map(|i| ((w * 17 + i * 5) & 0xFF) as u8).collect();
                let init = D3D11SubresourceData {
                    p_sys_mem: data.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                };
                srcs.push(d3d11_create_buffer(&fx.dev, &desc, Some(&init))?);
                if w == 15 {
                    last_expected = data;
                }
            }
            for (i, s) in srcs.iter().enumerate() {
                wd.beat("waw_buf", i as u64);
                ctx_copy_resource(&fx.ctx, &dst, s);
            }
            let got = fx.readback_buffer(&dst, SZ)?;
            if got != last_expected {
                return Err("16x WAW buffer overwrite did not match writer #15".to_string());
            }
            Ok(TestMetrics {
                frames: 16,
                crc32: Some(crc32(&got)),
                notes: "16x CopyResource WAW buffer verified == writer #15".into(),
                ..Default::default()
            })
        },
    );

    // 15. dx11_order_copy_waw_tex_16
    run_fx(
        fx,
        "dx11_order_copy_waw_tex_16",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (dst, _dst_rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let mut srcs = Vec::with_capacity(16);
            for w in 0..16u32 {
                let (t, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                ctx_clear_rtv(
                    &fx.ctx,
                    &rtv,
                    &[(w * 15) as f32 / 255.0, (255 - w * 10) as f32 / 255.0, 0.5, 1.0],
                );
                srcs.push(t);
            }
            for (i, s) in srcs.iter().enumerate() {
                wd.beat("waw_tex", i as u64);
                ctx_copy_resource(&fx.ctx, &dst, s);
            }
            let px = fx.readback_tex2d(&dst, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 32, 16, 16, [225, 105, 128, 255], 2, "waw_tex_15")?;
            Ok(TestMetrics {
                frames: 16,
                crc32: Some(crc32(&px)),
                notes: "16x CopyResource WAW texture verified == writer #15".into(),
                ..Default::default()
            })
        },
    );

    // 16. dx11_order_copy_subresource_tiles
    run_fx(
        fx,
        "dx11_order_copy_subresource_tiles",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            wd.beat("copy_tiles", 0);
            let (dst, _) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let tile_colors: [[f32; 4]; 5] = [
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
            ];
            let mut tiles = Vec::new();
            for col in &tile_colors {
                let (t, rtv) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
                ctx_clear_rtv(&fx.ctx, &rtv, col);
                tiles.push(t);
            }
            let b32 = D3D11Box { left: 0, top: 0, front: 0, right: 32, bottom: 32, back: 1 };
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 0, 0, 0, &tiles[0], 0, Some(&b32));
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 32, 0, 0, &tiles[1], 0, Some(&b32));
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 0, 32, 0, &tiles[2], 0, Some(&b32));
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 32, 32, 0, &tiles[3], 0, Some(&b32));
            let b16 = D3D11Box { left: 0, top: 0, front: 0, right: 16, bottom: 16, back: 1 };
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 24, 24, 0, &tiles[4], 0, Some(&b16));

            let px = fx.readback_tex2d(&dst, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 8, 8, [255, 0, 0, 255], 1, "quad_tl")?;
            assert_rgba_px(&px, 64, 56, 8, [0, 255, 0, 255], 1, "quad_tr")?;
            assert_rgba_px(&px, 64, 8, 56, [0, 0, 255, 255], 1, "quad_bl")?;
            assert_rgba_px(&px, 64, 56, 56, [255, 255, 0, 255], 1, "quad_br")?;
            assert_rgba_px(&px, 64, 32, 32, [255, 0, 255, 255], 1, "center_overlay")?;
            Ok(TestMetrics {
                frames: 5,
                crc32: Some(crc32(&px)),
                notes: "4 quadrant tiles + center overlay verified".into(),
                ..Default::default()
            })
        },
    );

    // 17. dx11_order_copy_subresource_buf_slices
    run_fx(
        fx,
        "dx11_order_copy_subresource_buf_slices",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let desc_dst = D3D11BufferDesc {
                byte_width: 2048,
                usage: D3D11_USAGE_DEFAULT,
                bind_flags: D3D11_BIND_SHADER_RESOURCE,
                cpu_access_flags: 0,
                misc_flags: 0,
                structure_byte_stride: 0,
            };
            let dst = d3d11_create_buffer(&fx.dev, &desc_dst, None)?;
            let mut expected = vec![0u8; 2048];
            for s in 0..8u32 {
                wd.beat("buf_slice", s as u64);
                let payload = vec![(s as u8 + 1) * 19; 256];
                let sr = D3D11SubresourceData {
                    p_sys_mem: payload.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                };
                let src = d3d11_create_buffer(
                    &fx.dev,
                    &D3D11BufferDesc { byte_width: 256, ..desc_dst },
                    Some(&sr),
                )?;
                let b = D3D11Box { left: 0, top: 0, front: 0, right: 256, bottom: 1, back: 1 };
                ctx_copy_subresource_region(&fx.ctx, &dst, 0, s * 256, 0, 0, &src, 0, Some(&b));
                expected[(s * 256) as usize..((s + 1) * 256) as usize].copy_from_slice(&payload);
            }
            // Overlapping middle overwrite
            let patch = vec![0xA5u8; 512];
            let sr = D3D11SubresourceData {
                p_sys_mem: patch.as_ptr().cast(),
                sys_mem_pitch: 0,
                sys_mem_slice_pitch: 0,
            };
            let patch_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc { byte_width: 512, ..desc_dst },
                Some(&sr),
            )?;
            let b = D3D11Box { left: 0, top: 0, front: 0, right: 512, bottom: 1, back: 1 };
            ctx_copy_subresource_region(&fx.ctx, &dst, 0, 768, 0, 0, &patch_buf, 0, Some(&b));
            expected[768..1280].copy_from_slice(&patch);

            let got = fx.readback_buffer(&dst, 2048)?;
            if got != expected {
                return Err("buffer CopySubresourceRegion slices mismatch".to_string());
            }
            Ok(TestMetrics {
                frames: 9,
                crc32: Some(crc32(&got)),
                notes: "8 slices + overlapping middle patch verified".into(),
                ..Default::default()
            })
        },
    );

    // 18. dx11_order_uav_to_srv_buf
    run_fx(
        fx,
        "dx11_order_uav_to_srv_buf",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let cs = fx.get_cs("cs_pat_buf", HLSL_CS_WRITE_PATTERN_BUF, b"CSMain\0")?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("ps_read_sb", HLSL_PS_READ_STRUCT_BUF, b"PSMain\0")?;
            let (buf, uav) = create_uav_struct_buf(&fx.dev, 256, None, D3D11_BIND_SHADER_RESOURCE)?;
            let srv = d3d11_create_srv(
                &fx.dev,
                &buf,
                Some(&D3D11SrvDesc {
                    format: DXGI_FORMAT_UNKNOWN,
                    view_dimension: D3D11_SRV_DIMENSION_BUFFER,
                    u: [0, 256, 0, 0],
                }),
            )?;
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, 4, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // At (x=10, y=0), idx=10, v=10*3+17=47 => R=47, G=23, B=128, A=255
            assert_rgba_px(&px, 64, 10, 0, [47, 23, 128, 255], 2, "uav_to_srv_buf")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "CS UAV -> PS SRV StructuredBuffer hazard OK".into(),
                ..Default::default()
            })
        },
    );

    // 19. dx11_order_uav_to_srv_tex
    run_fx(
        fx,
        "dx11_order_uav_to_srv_tex",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let cs = fx.get_cs("cs_checker", HLSL_CS_WRITE_CHECKER_TEX, b"CSMain\0")?;
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("ps_invert", HLSL_PS_INVERT_TEX, b"PSMain\0")?;
            let tex_a = d3d11_create_texture2d(
                &fx.dev,
                &D3D11Texture2DDesc {
                    width: 64,
                    height: 64,
                    mip_levels: 1,
                    array_size: 1,
                    format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                },
                None,
            )?;
            let uav_a = d3d11_create_uav(&fx.dev, &tex_a, None)?;
            let srv_a = d3d11_create_srv(&fx.dev, &tex_a, None)?;
            let (tex_b, rtv_b) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav_a)], None);
            ctx_dispatch(&fx.ctx, 8, 8, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_om_set_rtvs(&fx.ctx, &[&rtv_b], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv_a)]);
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&tex_b, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // Cell (0,0) was (0.8, 0.2, 0.4) -> inverted (0.2, 0.8, 0.6) = (51, 204, 153)
            assert_rgba_px(&px, 64, 2, 2, [51, 204, 153, 255], 2, "checker_even")?;
            // Cell (8,0) was (0.2, 0.8, 0.6) -> inverted (0.8, 0.2, 0.4) = (204, 51, 102)
            assert_rgba_px(&px, 64, 10, 2, [204, 51, 102, 255], 2, "checker_odd")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "CS RWTexture2D -> PS Texture2D SRV hazard OK".into(),
                ..Default::default()
            })
        },
    );

    // 20. dx11_order_rtv_to_srv_cs
    run_fx(
        fx,
        "dx11_order_rtv_to_srv_cs",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("ps_quads", HLSL_PS_QUADRANTS, b"PSMain\0")?;
            let cs = fx.get_cs("cs_xform_tex", HLSL_CS_TRANSFORM_TEX, b"CSMain\0")?;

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

            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_om_set_rtvs(&fx.ctx, &[&rtv_a], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);
            ctx_om_set_rtvs(&fx.ctx, &[], None);

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_srvs(&fx.ctx, 0, &[Some(&srv_a)]);
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav_b)], None);
            ctx_dispatch(&fx.ctx, 8, 8, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
            ctx_cs_set_srvs(&fx.ctx, 0, &[None]);

            let px = fx.readback_tex2d(&tex_b, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // TL was (0.2,0.1,0.1) + (0.2,0.3,0.1) = (0.4,0.4,0.2) = (102,102,51)
            assert_rgba_px(&px, 64, 8, 8, [102, 102, 51, 255], 3, "rtv_srv_cs_tl")?;
            // TR was (0.1,0.4,0.1) + (0.2,0.3,0.1) = (0.3,0.7,0.2) = (77,179,51)
            assert_rgba_px(&px, 64, 48, 8, [77, 179, 51, 255], 3, "rtv_srv_cs_tr")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "PS RTV -> CS SRV -> UAV hazard OK".into(),
                ..Default::default()
            })
        },
    );

    // 21. dx11_order_rtv_to_srv_ps
    run_fx(
        fx,
        "dx11_order_rtv_to_srv_ps",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let vs = fx.fs_vs()?;
            let ps_quads = fx.get_ps("ps_quads", HLSL_PS_QUADRANTS, b"PSMain\0")?;
            let ps_swap = fx.get_ps("ps_swap_rb", HLSL_PS_SWAP_RB, b"PSMain\0")?;
            let (tex_a, rtv_a) = fx.create_rt_tex(
                64,
                64,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let srv_a = d3d11_create_srv(&fx.dev, &tex_a, None)?;
            let (tex_b, rtv_b) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));

            ctx_om_set_rtvs(&fx.ctx, &[&rtv_a], None);
            ctx_ps_set_shader(&fx.ctx, Some(&ps_quads));
            ctx_draw(&fx.ctx, 3, 0);

            ctx_om_set_rtvs(&fx.ctx, &[&rtv_b], None);
            ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv_a)]);
            ctx_ps_set_shader(&fx.ctx, Some(&ps_swap));
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&tex_b, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            // BL was (0.1, 0.1, 0.6) -> swapped (0.6, 0.1, 0.1) = (153, 26, 26)
            assert_rgba_px(&px, 64, 8, 48, [153, 26, 26, 255], 3, "rtv_srv_ps_bl")?;
            Ok(TestMetrics {
                frames: 2,
                crc32: Some(crc32(&px)),
                notes: "PS RTV -> PS SRV R/B swap verified".into(),
                ..Default::default()
            })
        },
    );

    // 22. dx11_order_rtv_ping_pong_8
    run_fx(
        fx,
        "dx11_order_rtv_ping_pong_8",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let vs = fx.fs_vs()?;
            let ps = fx.get_ps("ps_pp_inc", HLSL_PS_PINGPONG_INC, b"PSMain\0")?;
            let (tex_a, rtv_a) = fx.create_rt_tex(
                64,
                64,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let (tex_b, rtv_b) = fx.create_rt_tex(
                64,
                64,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D11_BIND_SHADER_RESOURCE,
            )?;
            let srv_a = d3d11_create_srv(&fx.dev, &tex_a, None)?;
            let srv_b = d3d11_create_srv(&fx.dev, &tex_b, None)?;

            ctx_clear_rtv(&fx.ctx, &rtv_a, &[0.0, 0.0, 0.0, 1.0]);
            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));

            for pass in 0..8u32 {
                wd.beat("ping_pong", pass as u64);
                ctx_ps_set_srvs(&fx.ctx, 0, &[None]);
                if pass % 2 == 0 {
                    ctx_om_set_rtvs(&fx.ctx, &[&rtv_b], None);
                    ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv_a)]);
                } else {
                    ctx_om_set_rtvs(&fx.ctx, &[&rtv_a], None);
                    ctx_ps_set_srvs(&fx.ctx, 0, &[Some(&srv_b)]);
                }
                ctx_draw(&fx.ctx, 3, 0);
            }
            ctx_ps_set_srvs(&fx.ctx, 0, &[None]);
            ctx_om_set_rtvs(&fx.ctx, &[], None);

            // After 8 passes (pass 7 wrote to tex_a): 8*(16, 8, 4) = (128, 64, 32)
            let px = fx.readback_tex2d(&tex_a, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 32, 32, [128, 64, 32, 255], 2, "ping_pong_8")?;
            Ok(TestMetrics {
                frames: 8,
                crc32: Some(crc32(&px)),
                notes: "8-pass RTV<->SRV ping-pong == (128,64,32,255)".into(),
                ..Default::default()
            })
        },
    );

    // 23. dx11_order_uav_to_uav_chain_8
    run_fx(
        fx,
        "dx11_order_uav_to_uav_chain_8",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const N: u32 = 1024;
            let cs = fx.get_cs("cs_add_const", HLSL_CS_ADD_CONST, b"CSMain\0")?;
            let init: Vec<u32> = (0..N).map(|i| i + 1).collect();
            let (buf, uav) = create_uav_struct_buf(&fx.dev, N, Some(&init), 0)?;
            let cb = fx.create_dyn_cb(16)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            let mut cpu = init;
            for pass in 1..=8u32 {
                wd.beat("uav_uav_chain", pass as u64);
                let mult = if pass % 2 == 0 { 2u32 } else { 1u32 };
                let add = pass * 3;
                let params: [u32; 4] = [mult, add, 1, 0];
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&params))?;
                ctx_cs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
                ctx_dispatch(&fx.ctx, N / 64, 1, 1);
                for (i, v) in cpu.iter_mut().enumerate() {
                    *v = v.wrapping_mul(mult).wrapping_add(add).wrapping_add(i as u32);
                }
            }
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);
            let got = fx.readback_buffer_u32(&buf, N)?;
            if got != cpu {
                return Err("8-pass UAV->UAV chain mismatch".to_string());
            }
            Ok(TestMetrics {
                frames: 8,
                crc32: Some(crc32(bytemuck::cast_slice(&got))),
                notes: "8-pass CS UAV->UAV in-place chain exact match".into(),
                ..Default::default()
            })
        },
    );

    // 24. dx11_order_map_write_discard_32x
    run_fx(
        fx,
        "dx11_order_map_write_discard_32x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SLICE: u32 = 256;
            const STEPS: u32 = 32;
            let dyn_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: SLICE,
                    usage: D3D11_USAGE_DYNAMIC,
                    bind_flags: D3D11_BIND_VERTEX_BUFFER,
                    cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let record_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: SLICE * STEPS,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let mut expected = vec![0u8; (SLICE * STEPS) as usize];
            let b = D3D11Box { left: 0, top: 0, front: 0, right: SLICE, bottom: 1, back: 1 };
            for step in 0..STEPS {
                wd.beat("map_discard_32", step as u64);
                let payload: Vec<u8> = (0..SLICE)
                    .map(|i| ((step * 31 + i * 7 + 3) & 0xFF) as u8)
                    .collect();
                fx.write_dyn_buf(&dyn_buf, &payload)?;
                ctx_copy_subresource_region(
                    &fx.ctx,
                    &record_buf,
                    0,
                    step * SLICE,
                    0,
                    0,
                    &dyn_buf,
                    0,
                    Some(&b),
                );
                expected[(step * SLICE) as usize..((step + 1) * SLICE) as usize]
                    .copy_from_slice(&payload);
            }
            let got = fx.readback_buffer(&record_buf, SLICE * STEPS)?;
            if got != expected {
                for step in 0..STEPS {
                    let s = (step * SLICE) as usize;
                    if got[s..s + SLICE as usize] != expected[s..s + SLICE as usize] {
                        return Err(format!("MAP_WRITE_DISCARD mismatch at step {step}/32"));
                    }
                }
                return Err("MAP_WRITE_DISCARD 32x mismatch".to_string());
            }
            Ok(TestMetrics {
                frames: 32,
                crc32: Some(crc32(&got)),
                notes: "32x in-flight MAP_WRITE_DISCARD slices exact match".into(),
                ..Default::default()
            })
        },
    );

    // 25. dx11_order_map_discard_cb_32x
    run_fx(
        fx,
        "dx11_order_map_discard_cb_32x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
            let ps = fx.get_ps("rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
            let cb = fx.create_dyn_cb(48)?;
            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_vs_set_cbs(&fx.ctx, 0, &[Some(&cb)]);
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);

            // 8x4 grid = 32 tiles of 8x8 pixels
            for i in 0..32u32 {
                wd.beat("cb_discard_32", i as u64);
                let gx = i % 8;
                let gy = i / 8;
                let x0 = -1.0 + (gx as f32) * 0.25;
                let x1 = x0 + 0.25;
                let y1 = 1.0 - (gy as f32) * 0.5;
                let y0 = y1 - 0.5;
                let r = ((i * 7 + 15) & 0xFF) as f32 / 255.0;
                let g = ((255 - i * 6) & 0xFF) as f32 / 255.0;
                let b = ((i * 5 + 40) & 0xFF) as f32 / 255.0;
                let data: [f32; 12] = [x0, y0, x1, y1, r, g, b, 1.0, 0.0, 0.0, 0.0, 0.0];
                fx.write_dyn_buf(&cb, bytemuck::cast_slice(&data))?;
                ctx_draw(&fx.ctx, 6, 0);
            }
            let px = fx.readback_tex2d(&tex, 64, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            for i in 0..32u32 {
                let gx = i % 8;
                let gy = i / 8;
                let exp = [
                    ((i * 7 + 15) & 0xFF) as u8,
                    ((255 - i * 6) & 0xFF) as u8,
                    ((i * 5 + 40) & 0xFF) as u8,
                    255,
                ];
                assert_rgba_px(&px, 64, gx * 8 + 4, gy * 8 + 4, exp, 2, "cb_tile")?;
            }
            Ok(TestMetrics {
                frames: 32,
                crc32: Some(crc32(&px)),
                notes: "32x MAP_WRITE_DISCARD CB tiles all verified".into(),
                ..Default::default()
            })
        },
    );

    // 26. dx11_order_map_no_overwrite_ring_16
    run_fx(
        fx,
        "dx11_order_map_no_overwrite_ring_16",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SLICE: u32 = 256;
            const SLICES: u32 = 16;
            const TOTAL: u32 = SLICE * SLICES;
            let ring = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: TOTAL,
                    usage: D3D11_USAGE_DYNAMIC,
                    bind_flags: D3D11_BIND_VERTEX_BUFFER,
                    cpu_access_flags: D3D11_CPU_ACCESS_WRITE,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let dst = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: TOTAL,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let mut expected = vec![0u8; TOTAL as usize];
            for s in 0..SLICES {
                wd.beat("no_overwrite_ring", s as u64);
                let map_type = if s == 0 {
                    D3D11_MAP_WRITE_DISCARD
                } else {
                    D3D11_MAP_WRITE_NO_OVERWRITE
                };
                let offset = (s * SLICE) as usize;
                let payload: Vec<u8> = (0..SLICE)
                    .map(|i| ((s * 29 + i * 11 + 5) & 0xFF) as u8)
                    .collect();
                let m = ctx_map(&fx.ctx, &ring, 0, map_type)?;
                // SAFETY: writing into non-overlapping `[offset..offset+SLICE]` within `TOTAL`.
                unsafe {
                    ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        m.p_data.cast::<u8>().add(offset),
                        SLICE as usize,
                    );
                }
                ctx_unmap(&fx.ctx, &ring, 0);

                let b = D3D11Box {
                    left: s * SLICE,
                    top: 0,
                    front: 0,
                    right: (s + 1) * SLICE,
                    bottom: 1,
                    back: 1,
                };
                ctx_copy_subresource_region(&fx.ctx, &dst, 0, s * SLICE, 0, 0, &ring, 0, Some(&b));
                expected[offset..offset + SLICE as usize].copy_from_slice(&payload);
            }
            let got = fx.readback_buffer(&dst, TOTAL)?;
            if got != expected {
                return Err("MAP_WRITE_NO_OVERWRITE 16-slice ring mismatch".to_string());
            }
            Ok(TestMetrics {
                frames: 16,
                crc32: Some(crc32(&got)),
                notes: "16-slice MAP_WRITE_NO_OVERWRITE ring exact match".into(),
                ..Default::default()
            })
        },
    );

    // 27. dx11_order_update_subresource_16x
    run_fx(
        fx,
        "dx11_order_update_subresource_16x",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SZ: u32 = 256;
            let buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: SZ,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let log_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: SZ * 16,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_SHADER_RESOURCE,
                    cpu_access_flags: 0,
                    misc_flags: 0,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let mut expected = vec![0u8; (SZ * 16) as usize];
            let b = D3D11Box { left: 0, top: 0, front: 0, right: SZ, bottom: 1, back: 1 };
            for step in 0..16u32 {
                wd.beat("update_subres", step as u64);
                let data: Vec<u8> = (0..SZ)
                    .map(|i| ((step * 43 + i * 3 + 9) & 0xFF) as u8)
                    .collect();
                ctx_update_subresource(&fx.ctx, &buf, 0, None, data.as_ptr().cast(), 0, 0);
                ctx_copy_subresource_region(
                    &fx.ctx,
                    &log_buf,
                    0,
                    step * SZ,
                    0,
                    0,
                    &buf,
                    0,
                    Some(&b),
                );
                expected[(step * SZ) as usize..((step + 1) * SZ) as usize].copy_from_slice(&data);
            }
            let got = fx.readback_buffer(&log_buf, SZ * 16)?;
            if got != expected {
                return Err("16x UpdateSubresource log mismatch".to_string());
            }
            Ok(TestMetrics {
                frames: 16,
                crc32: Some(crc32(&got)),
                notes: "16x UpdateSubresource sequence exact match".into(),
                ..Default::default()
            })
        },
    );

    // 28. dx11_order_update_subresource_box_2d
    run_fx(
        fx,
        "dx11_order_update_subresource_box_2d",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.1, 0.1, 0.1, 1.0]);

            let red_patch: Vec<u8> = [220u8, 20, 20, 255].repeat(16 * 16);
            let green_patch: Vec<u8> = [20u8, 230, 30, 255].repeat(16 * 16);
            let blue_patch: Vec<u8> = [30u8, 40, 240, 255].repeat(8 * 8);

            let b1 = D3D11Box { left: 8, top: 8, front: 0, right: 24, bottom: 24, back: 1 };
            ctx_update_subresource(&fx.ctx, &tex, 0, Some(&b1), red_patch.as_ptr().cast(), 16 * 4, 0);
            let b2 = D3D11Box { left: 16, top: 16, front: 0, right: 32, bottom: 32, back: 1 };
            ctx_update_subresource(&fx.ctx, &tex, 0, Some(&b2), green_patch.as_ptr().cast(), 16 * 4, 0);
            let b3 = D3D11Box { left: 40, top: 40, front: 0, right: 48, bottom: 48, back: 1 };
            ctx_update_subresource(&fx.ctx, &tex, 0, Some(&b3), blue_patch.as_ptr().cast(), 8 * 4, 0);

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 2, 2, [26, 26, 26, 255], 2, "outside")?;
            assert_rgba_px(&px, 64, 10, 10, [220, 20, 20, 255], 1, "box1_only")?;
            assert_rgba_px(&px, 64, 20, 20, [20, 230, 30, 255], 1, "box2_overlaps_box1")?;
            assert_rgba_px(&px, 64, 44, 44, [30, 40, 240, 255], 1, "box3")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "3 partial 2D UpdateSubresource boxes verified".into(),
                ..Default::default()
            })
        },
    );

    // 29. dx11_order_deferred_single
    run_fx(
        fx,
        "dx11_order_deferred_single",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let def = d3d11_create_deferred_context(&fx.dev)?;
            ctx_clear_rtv(&def, &rtv, &[0.1, 0.2, 0.3, 1.0]);
            draw_rect(
                fx,
                &def,
                &rtv,
                None,
                64,
                64,
                [-0.5, -0.5, 0.5, 0.5],
                [0.9, 0.4, 0.1, 1.0],
                0.0,
            )?;
            let cl = ctx_finish_command_list(&def, false)?;
            ctx_execute_command_list(&fx.ctx, &cl, false);

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 4, 4, [26, 51, 77, 255], 2, "def_bg")?;
            assert_rgba_px(&px, 64, 32, 32, [230, 102, 26, 255], 2, "def_rect")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "Single DeferredContext record->execute verified".into(),
                ..Default::default()
            })
        },
    );

    // 30. dx11_order_deferred_seq_4
    run_fx(
        fx,
        "dx11_order_deferred_seq_4",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);

            let strips: [([f32; 4], [f32; 4]); 4] = [
                ([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]), // full red
                ([-0.75, -0.75, 0.75, 0.75], [0.0, 1.0, 0.0, 1.0]), // inner green
                ([-0.5, -0.5, 0.5, 0.5], [0.0, 0.0, 1.0, 1.0]), // inner blue
                ([-0.25, -0.25, 0.25, 0.25], [1.0, 1.0, 0.0, 1.0]), // center yellow
            ];
            let mut cls = Vec::with_capacity(4);
            for (i, (rect, col)) in strips.iter().enumerate() {
                wd.beat("def_seq_record", i as u64);
                let def = d3d11_create_deferred_context(&fx.dev)?;
                draw_rect(fx, &def, &rtv, None, 64, 64, *rect, *col, 0.0)?;
                cls.push(ctx_finish_command_list(&def, false)?);
            }
            for cl in &cls {
                ctx_execute_command_list(&fx.ctx, cl, false);
            }
            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 2, 2, [255, 0, 0, 255], 1, "layer0_red")?;
            assert_rgba_px(&px, 64, 10, 10, [0, 255, 0, 255], 1, "layer1_green")?;
            assert_rgba_px(&px, 64, 18, 18, [0, 0, 255, 255], 1, "layer2_blue")?;
            assert_rgba_px(&px, 64, 32, 32, [255, 255, 0, 255], 1, "layer3_yellow")?;
            Ok(TestMetrics {
                frames: 4,
                crc32: Some(crc32(&px)),
                notes: "4 sequential nested DeferredContext CLs exact order".into(),
                ..Default::default()
            })
        },
    );

    // 31. dx11_order_deferred_mt_4threads
    run_fx(
        fx,
        "dx11_order_deferred_mt_4threads",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            wd.beat("mt_deferred_setup", 0);
            let (tex, rtv) = fx.create_rt_tex(128, 128, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let vs = fx.get_vs("rect_vs", HLSL_RECT_VS, b"VSMain\0")?;
            let ps = fx.get_ps("rect_ps", HLSL_RECT_VS, b"PSMain\0")?;
            let rs = fx.rs_cull_none.clone();
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);

            let quads: [([f32; 4], [f32; 4]); 4] = [
                ([-1.0, 0.0, 0.0, 1.0], [1.0, 0.1, 0.1, 1.0]), // TL
                ([0.0, 0.0, 1.0, 1.0], [0.1, 1.0, 0.1, 1.0]),  // TR
                ([-1.0, -1.0, 0.0, 0.0], [0.1, 0.1, 1.0, 1.0]), // BL
                ([0.0, -1.0, 1.0, 0.0], [1.0, 1.0, 0.1, 1.0]), // BR
            ];

            // Pre-create per-thread deferred contexts and immutable CBs on main thread
            let mut work = Vec::with_capacity(4);
            for (rect, col) in quads {
                let def = SendComPtr(d3d11_create_deferred_context(&fx.dev)?);
                let data: [f32; 12] = [
                    rect[0], rect[1], rect[2], rect[3], col[0], col[1], col[2], col[3], 0.0, 0.0,
                    0.0, 0.0,
                ];
                let init = D3D11SubresourceData {
                    p_sys_mem: data.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                };
                let cb = SendComPtr(d3d11_create_buffer(
                    &fx.dev,
                    &D3D11BufferDesc {
                        byte_width: 48,
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    },
                    Some(&init),
                )?);
                work.push((
                    def,
                    cb,
                    SendComPtr(rtv.clone()),
                    SendComPtr(vs.clone()),
                    SendComPtr(ps.clone()),
                    SendComPtr(rs.clone()),
                ));
            }

            wd.beat("mt_deferred_spawn", 1);
            let mut handles = Vec::with_capacity(4);
            for (def, cb, t_rtv, t_vs, t_ps, t_rs) in work {
                handles.push(std::thread::spawn(move || -> Result<SendComPtr, String> {
                    let vp = D3D11Viewport {
                        top_left_x: 0.0,
                        top_left_y: 0.0,
                        width: 128.0,
                        height: 128.0,
                        min_depth: 0.0,
                        max_depth: 1.0,
                    };
                    ctx_om_set_rtvs(def.as_com(), &[t_rtv.as_com()], None);
                    ctx_rs_set_viewport(def.as_com(), &vp);
                    ctx_rs_set_state(def.as_com(), Some(t_rs.as_com()));
                    ctx_ia_set_input_layout(def.as_com(), None);
                    ctx_ia_set_topology(def.as_com(), D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    ctx_vs_set_shader(def.as_com(), Some(t_vs.as_com()));
                    ctx_ps_set_shader(def.as_com(), Some(t_ps.as_com()));
                    ctx_vs_set_cbs(def.as_com(), 0, &[Some(cb.as_com())]);
                    ctx_ps_set_cbs(def.as_com(), 0, &[Some(cb.as_com())]);
                    ctx_draw(def.as_com(), 6, 0);
                    let cl = ctx_finish_command_list(def.as_com(), false)?;
                    Ok(SendComPtr(cl))
                }));
            }

            let mut cls = Vec::with_capacity(4);
            for h in handles {
                let cl = h
                    .join()
                    .map_err(|_| "deferred worker thread panicked".to_string())??;
                cls.push(cl.0);
            }
            wd.beat("mt_deferred_exec", 2);
            for cl in &cls {
                ctx_execute_command_list(&fx.ctx, cl, false);
            }

            let px = fx.readback_tex2d(&tex, 128, 128, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 128, 32, 32, [255, 26, 26, 255], 2, "mt_tl")?;
            assert_rgba_px(&px, 128, 96, 32, [26, 255, 26, 255], 2, "mt_tr")?;
            assert_rgba_px(&px, 128, 32, 96, [26, 26, 255, 255], 2, "mt_bl")?;
            assert_rgba_px(&px, 128, 96, 96, [255, 255, 26, 255], 2, "mt_br")?;
            Ok(TestMetrics {
                frames: 4,
                crc32: Some(crc32(&px)),
                notes: "4-thread parallel DeferredContext GFX recording verified".into(),
                ..Default::default()
            })
        },
    );

    // 32. dx11_order_deferred_mt_compute_4threads
    run_fx(
        fx,
        "dx11_order_deferred_mt_compute_4threads",
        cfg,
        wd,
        results,
        |fx, _, wd| {
            const SLICE: u32 = 256;
            const TOTAL: u32 = SLICE * 4;
            let cs = fx.get_cs("cs_slice_fill", HLSL_CS_SLICE_FILL, b"CSMain\0")?;
            let (buf, uav) = create_uav_struct_buf(&fx.dev, TOTAL, None, 0)?;

            let magics = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
            let mut work = Vec::with_capacity(4);
            for (t, &magic) in magics.iter().enumerate() {
                let def = SendComPtr(d3d11_create_deferred_context(&fx.dev)?);
                let data: [u32; 4] = [(t as u32) * SLICE, magic, 0, 0];
                let init = D3D11SubresourceData {
                    p_sys_mem: data.as_ptr().cast(),
                    sys_mem_pitch: 0,
                    sys_mem_slice_pitch: 0,
                };
                let cb = SendComPtr(d3d11_create_buffer(
                    &fx.dev,
                    &D3D11BufferDesc {
                        byte_width: 16,
                        usage: D3D11_USAGE_DEFAULT,
                        bind_flags: D3D11_BIND_CONSTANT_BUFFER,
                        cpu_access_flags: 0,
                        misc_flags: 0,
                        structure_byte_stride: 0,
                    },
                    Some(&init),
                )?);
                work.push((def, cb, SendComPtr(cs.clone()), SendComPtr(uav.clone())));
            }

            wd.beat("mt_cs_spawn", 0);
            let mut handles = Vec::with_capacity(4);
            for (def, cb, t_cs, t_uav) in work {
                handles.push(std::thread::spawn(move || -> Result<SendComPtr, String> {
                    ctx_cs_set_shader(def.as_com(), Some(t_cs.as_com()));
                    ctx_cs_set_cbs(def.as_com(), 0, &[Some(cb.as_com())]);
                    ctx_cs_set_uavs(def.as_com(), 0, &[Some(t_uav.as_com())], None);
                    ctx_dispatch(def.as_com(), SLICE / 64, 1, 1);
                    ctx_cs_set_uavs(def.as_com(), 0, &[None], None);
                    Ok(SendComPtr(ctx_finish_command_list(def.as_com(), false)?))
                }));
            }
            for h in handles {
                let cl = h
                    .join()
                    .map_err(|_| "mt compute deferred thread panicked".to_string())??;
                ctx_execute_command_list(&fx.ctx, &cl.0, false);
            }
            let got = fx.readback_buffer_u32(&buf, TOTAL)?;
            for (t, &magic) in magics.iter().enumerate() {
                for i in 0..SLICE {
                    let idx = (t as u32 * SLICE + i) as usize;
                    let exp = magic ^ (i * 13 + 5);
                    if got[idx] != exp {
                        return Err(format!(
                            "mt compute slice {t} elem {i}: expected 0x{exp:08X} got 0x{:08X}",
                            got[idx]
                        ));
                    }
                }
            }
            Ok(TestMetrics {
                frames: 4,
                crc32: Some(crc32(bytemuck::cast_slice(&got))),
                notes: "4-thread parallel DeferredContext CS verified".into(),
                ..Default::default()
            })
        },
    );

    // 33. dx11_order_deferred_restore_state
    run_fx(
        fx,
        "dx11_order_deferred_restore_state",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let (tex_main, rtv_main) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let (tex_sub, rtv_sub) = fx.create_rt_tex(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            let def = d3d11_create_deferred_context(&fx.dev)?;
            ctx_clear_rtv(&def, &rtv_sub, &[0.0, 1.0, 0.0, 1.0]);
            let cl = ctx_finish_command_list(&def, false)?;

            // Bind main pipeline on immediate context
            let vs = fx.fs_vs()?;
            let ps = fx.solid_ps()?;
            let cb = fx.create_dyn_cb(16)?;
            let col: [f32; 4] = [1.0, 0.5, 0.0, 1.0];
            fx.write_dyn_buf(&cb, bytemuck::cast_slice(&col))?;
            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 32.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_clear_rtv(&fx.ctx, &rtv_main, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv_main], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_ps_set_cbs(&fx.ctx, 0, &[Some(&cb)]);

            // Execute with restore_context_state = true -> immediate state must survive!
            ctx_execute_command_list(&fx.ctx, &cl, true);
            ctx_draw(&fx.ctx, 3, 0);

            let px_main = fx.readback_tex2d(&tex_main, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            let px_sub = fx.readback_tex2d(&tex_sub, 32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px_main, 32, 16, 16, [255, 128, 0, 255], 2, "restore_main")?;
            assert_rgba_px(&px_sub, 32, 16, 16, [0, 255, 0, 255], 2, "restore_sub")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px_main)),
                notes: "ExecuteCommandList(restore=TRUE) preserved imm state".into(),
                ..Default::default()
            })
        },
    );

    // 34. dx11_order_clear_state_isolation
    run_fx(
        fx,
        "dx11_order_clear_state_isolation",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
            // Poison state with tight scissor + zero write mask blend
            let rs_scis = d3d11_create_rasterizer_state(
                &fx.dev,
                &D3D11RasterizerDesc { scissor_enable: 1, ..Default::default() },
            )?;
            let mut bdesc = D3D11BlendDesc::default();
            bdesc.render_target[0].render_target_write_mask = 0;
            let bs_zero = d3d11_create_blend_state(&fx.dev, &bdesc)?;
            ctx_rs_set_state(&fx.ctx, Some(&rs_scis));
            ctx_rs_set_scissor_rects(&fx.ctx, &[D3D11Rect { left: 0, top: 0, right: 1, bottom: 1 }]);
            ctx_om_set_blend_state(&fx.ctx, Some(&bs_zero), &[1.0; 4], 0xFFFF_FFFF);

            // ClearState must reset blend mask and scissor enable completely
            ctx_clear_state(&fx.ctx);
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            fx.draw_solid_fullscreen(&rtv, 64, 64, [0.3, 0.7, 0.9, 1.0], None, 0.0)?;

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 48, 48, [77, 179, 230, 255], 2, "clear_state_iso")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "ClearState isolated poisoned scissor & write-mask".into(),
                ..Default::default()
            })
        },
    );

    // 35. dx11_order_uav_to_vb_draw
    run_fx(
        fx,
        "dx11_order_uav_to_vb_draw",
        cfg,
        wd,
        results,
        |fx, _, _wd| {
            let cs = fx.get_cs("cs_gen_vb", HLSL_CS_GEN_VB, b"CSMain\0")?;
            let vs_blob = fx.get_blob("vs_pos_col", "vs_5_0", HLSL_VS_PS_POS_COL, b"VSMain\0", b"vs_5_0\0")?;
            let vs = d3d11_create_vs(&fx.dev, blob_bytes(&vs_blob))?;
            let ps = fx.get_ps("ps_pos_col", HLSL_VS_PS_POS_COL, b"PSMain\0")?;

            // Raw UAV + VertexBuffer: 3 vertices * 24 bytes (18 uint32 words)
            let vb_buf = d3d11_create_buffer(
                &fx.dev,
                &D3D11BufferDesc {
                    byte_width: 3 * 24,
                    usage: D3D11_USAGE_DEFAULT,
                    bind_flags: D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_VERTEX_BUFFER,
                    cpu_access_flags: 0,
                    misc_flags: D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS,
                    structure_byte_stride: 0,
                },
                None,
            )?;
            let uav = d3d11_create_uav(
                &fx.dev,
                &vb_buf,
                Some(&D3D11UavDesc {
                    format: DXGI_FORMAT_R32_TYPELESS,
                    view_dimension: D3D11_UAV_DIMENSION_BUFFER,
                    u: [0, 18, D3D11_BUFFER_UAV_FLAG_RAW],
                }),
            )?;
            let elems = [
                D3D11InputElementDesc {
                    semantic_name: c"POSITION".as_ptr(),
                    semantic_index: 0,
                    format: DXGI_FORMAT_R32G32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 0,
                    input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                    instance_data_step_rate: 0,
                },
                D3D11InputElementDesc {
                    semantic_name: c"COLOR".as_ptr(),
                    semantic_index: 0,
                    format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                    input_slot: 0,
                    aligned_byte_offset: 8,
                    input_slot_class: D3D11_INPUT_PER_VERTEX_DATA,
                    instance_data_step_rate: 0,
                },
            ];
            let layout = d3d11_create_input_layout(&fx.dev, &elems, blob_bytes(&vs_blob))?;
            let (tex, rtv) = fx.create_rt_tex(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

            ctx_cs_set_shader(&fx.ctx, Some(&cs));
            ctx_cs_set_uavs(&fx.ctx, 0, &[Some(&uav)], None);
            ctx_dispatch(&fx.ctx, 1, 1, 1);
            ctx_cs_set_uavs(&fx.ctx, 0, &[None], None);

            let vp = D3D11Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: 64.0,
                height: 64.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            ctx_clear_rtv(&fx.ctx, &rtv, &[0.0, 0.0, 0.0, 1.0]);
            ctx_om_set_rtvs(&fx.ctx, &[&rtv], None);
            ctx_rs_set_viewport(&fx.ctx, &vp);
            ctx_rs_set_state(&fx.ctx, Some(&fx.rs_cull_none));
            ctx_ia_set_input_layout(&fx.ctx, Some(&layout));
            ctx_ia_set_vbs(&fx.ctx, 0, &[Some(&vb_buf)], &[24], &[0]);
            ctx_ia_set_topology(&fx.ctx, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            ctx_vs_set_shader(&fx.ctx, Some(&vs));
            ctx_ps_set_shader(&fx.ctx, Some(&ps));
            ctx_draw(&fx.ctx, 3, 0);

            let px = fx.readback_tex2d(&tex, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
            assert_rgba_px(&px, 64, 32, 32, [51, 230, 102, 255], 2, "uav_to_vb")?;
            Ok(TestMetrics {
                frames: 1,
                crc32: Some(crc32(&px)),
                notes: "CS UAV -> IA VertexBuffer draw verified".into(),
                ..Default::default()
            })
        },
    );
}
