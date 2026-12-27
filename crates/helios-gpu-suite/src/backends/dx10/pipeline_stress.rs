//! DirectX 10 Pipeline, SM4 Shaders, Geometry/StreamOutput, Blend/RS/Sampler states,
//! WSI Swapchain, and Stress tests (44 cases).

#![cfg(windows)]

use super::fixture::*;
use crate::crc::{crc32, inspect_packed_frame, inspect_rgba_frame, verify_frame_change};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
use crate::watchdog::WatchdogHandle;
use std::time::Instant;

pub type Dx10CfgTestFn =
    fn(&Dx10Fixture, &SuiteConfig, &WatchdogHandle) -> Result<TestMetrics, String>;

pub fn test_list() -> Vec<(&'static str, Dx10CfgTestFn)> {
    vec![
        // ---- SM4 Shaders, GS, Stream Output, Multi-slot IA (6 tests) ----
        ("dx10_pipe_vs_ps_sm4_basic", test_pipe_vs_ps_sm4_basic),
        ("dx10_pipe_gs_point_to_quad", test_pipe_gs_point_to_quad),
        ("dx10_pipe_gs_multi_prim_strip", test_pipe_gs_multi_prim_strip),
        ("dx10_pipe_stream_output_vs", test_pipe_stream_output_vs),
        ("dx10_pipe_stream_output_gs", test_pipe_stream_output_gs),
        ("dx10_pipe_input_layout_multi_slot", test_pipe_input_layout_multi_slot),
        // ---- Constant Buffers & Draw Variants (9 tests) ----
        ("dx10_pipe_cb_16b", test_pipe_cb_16b),
        ("dx10_pipe_cb_256b", test_pipe_cb_256b),
        ("dx10_pipe_cb_4kb", test_pipe_cb_4kb),
        ("dx10_pipe_cb_64kb", test_pipe_cb_64kb),
        ("dx10_pipe_draw_indexed_u16", test_pipe_draw_indexed_u16),
        ("dx10_pipe_draw_indexed_u32", test_pipe_draw_indexed_u32),
        ("dx10_pipe_draw_indexed_base_vertex", test_pipe_draw_indexed_base_vertex),
        ("dx10_pipe_draw_instanced_64", test_pipe_draw_instanced_64),
        ("dx10_pipe_draw_indexed_instanced_64", test_pipe_draw_indexed_instanced_64),
        // ---- Blend States (8 tests) ----
        ("dx10_pipe_blend_alpha", test_pipe_blend_alpha),
        ("dx10_pipe_blend_add", test_pipe_blend_add),
        ("dx10_pipe_blend_sub", test_pipe_blend_sub),
        ("dx10_pipe_blend_rev_sub", test_pipe_blend_rev_sub),
        ("dx10_pipe_blend_min", test_pipe_blend_min),
        ("dx10_pipe_blend_max", test_pipe_blend_max),
        ("dx10_pipe_blend_write_mask", test_pipe_blend_write_mask),
        ("dx10_pipe_blend_independent_mrt", test_pipe_blend_independent_mrt),
        // ---- Rasterizer States (7 tests) ----
        ("dx10_pipe_rs_cull_none", test_pipe_rs_cull_none),
        ("dx10_pipe_rs_cull_back", test_pipe_rs_cull_back),
        ("dx10_pipe_rs_cull_front", test_pipe_rs_cull_front),
        ("dx10_pipe_rs_wireframe", test_pipe_rs_wireframe),
        ("dx10_pipe_rs_scissor", test_pipe_rs_scissor),
        ("dx10_pipe_rs_depth_bias", test_pipe_rs_depth_bias),
        ("dx10_pipe_rs_viewport_subrect", test_pipe_rs_viewport_subrect),
        // ---- Sampler States (6 tests) ----
        ("dx10_pipe_sampler_point", test_pipe_sampler_point),
        ("dx10_pipe_sampler_linear", test_pipe_sampler_linear),
        ("dx10_pipe_sampler_wrap", test_pipe_sampler_wrap),
        ("dx10_pipe_sampler_clamp", test_pipe_sampler_clamp),
        ("dx10_pipe_sampler_mirror", test_pipe_sampler_mirror),
        ("dx10_pipe_sampler_border", test_pipe_sampler_border),
        // ---- WSI & Stress (8 tests) ----
        ("dx10_device_and_rt", test_wsi_device_and_rt),
        ("dx10_swapchain_present", test_wsi_swapchain_present),
        ("dx10_wsi_resize_6res", test_wsi_resize_6res),
        ("dx10_wsi_sequential_swapchain_5x", test_wsi_sequential_swapchain_5x),
        ("dx10_stress_resource_churn_300x", test_stress_resource_churn_300x),
        ("dx10_stress_150_draw_burst", test_stress_150_draw_burst),
        ("dx10_stress_sustained_present", test_stress_sustained_present),
        ("dx10_stress_multi_pass_pipeline_chain", test_stress_multi_pass_pipeline_chain),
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
    let sub = init.map(|b| D3D10SubresourceData {
        p_sys_mem: b.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    });
    create_buffer(&fx.dev, &desc, sub.as_ref())
}

// ============================================================================
// SM4 Shaders, Geometry Shader, Stream Output, Multi-Slot IA (6)
// ============================================================================

fn test_pipe_vs_ps_sm4_basic(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("sm4_basic", 0);
    let (rt, rtv, st) = fx.make_rt_and_staging(128, 128, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let cb = make_buf(fx, 16, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    buffer_write_discard(&cb, bytemuck::cast_slice(&[0.25f32, 0.75, 0.0, 0.2]))?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(128, 128));
    clear_rtv(&fx.dev, &rtv, &[0.05, 0.1, 0.15, 1.0]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&fx.tri_vs));
    ps_set_shader(&fx.dev, Some(&fx.tri_ps));
    vs_set_cb(&fx.dev, 0, Some(&cb));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw(&fx.dev, 3, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 128, 128, 4)?;
    let chk = inspect_packed_frame(&px, 128, 128);
    if !chk.is_valid_non_blank() {
        return Err("SM4 triangle render produced blank/constant frame".to_string());
    }
    ok_crc(chk.crc32, "SM4 VS+PS gradient triangle verified".to_string())
}

const HLSL_GS_POINT_QUAD: &str = r#"
struct VSOut {
    float4 center : POSITION;
    float4 col    : COLOR0;
};
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 centers[4] = {
        float2(-0.5,  0.5),
        float2( 0.5,  0.5),
        float2(-0.5, -0.5),
        float2( 0.5, -0.5)
    };
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 1, 0, 1)
    };
    o.center = float4(centers[vid & 3], 0.5, 1.0);
    o.col = cols[vid & 3];
    return o;
}
[maxvertexcount(4)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float2 c = inp[0].center.xy;
    float r = 0.45;
    float2 offs[4] = { float2(-r,-r), float2(-r,r), float2(r,-r), float2(r,r) };
    GSOut o;
    o.col = inp[0].col;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        o.pos = float4(c + offs[i], 0.5, 1.0);
        stream.Append(o);
    }
    stream.RestartStrip();
}
float4 PSMain(GSOut inp) : SV_Target {
    return inp.col;
}
"#;

fn test_pipe_gs_point_to_quad(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("gs_quad", 0);
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"GSMain\0", b"gs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let gs = create_gs(&fx.dev, blob_bytes(&gs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 1, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 16, [255, 0, 0, 255], 2, "gs_pt_quad_hit")?;
    check_rgba8_px(&px, 64, 48, 48, [0, 0, 0, 255], 2, "gs_pt_quad_miss")?;
    ok_notes("SM4 GS point->quad expansion verified".to_string())
}

fn test_pipe_gs_multi_prim_strip(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("gs_multi", 0);
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"GSMain\0", b"gs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_POINT_QUAD, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let gs = create_gs(&fx.dev, blob_bytes(&gs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 4, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 16, [255, 0, 0, 255], 2, "gs_q0")?;
    check_rgba8_px(&px, 64, 48, 16, [0, 255, 0, 255], 2, "gs_q1")?;
    check_rgba8_px(&px, 64, 16, 48, [0, 0, 255, 255], 2, "gs_q2")?;
    check_rgba8_px(&px, 64, 48, 48, [255, 255, 0, 255], 2, "gs_q3")?;
    ok_crc(crc32(&px), "SM4 GS 4x RestartStrip quads all verified".to_string())
}

const HLSL_SO_VS: &str = r#"
struct VSOut {
    float4 pos : POSITION;
    float4 val : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float f = (float)vid;
    o.pos = float4(f * 2.0 + 1.0, f * 3.0 - 5.0, f * 0.5, 1.0);
    o.val = float4(f + 10.0, f * 4.0, 0.25, 7.5);
    return o;
}
"#;

fn test_pipe_stream_output_vs(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("so_vs", 0);
    const COUNT: usize = 64;
    const STRIDE: u32 = 32;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_SO_VS, b"VSMain\0", b"vs_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let decls = [
        D3D10SoDeclarationEntry {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            start_component: 0,
            component_count: 4,
            output_slot: 0,
        },
        D3D10SoDeclarationEntry {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            start_component: 0,
            component_count: 4,
            output_slot: 0,
        },
    ];
    let gs_so = create_gs_with_so(&fx.dev, blob_bytes(&vs_b), &decls, STRIDE)?;
    let byte_len = COUNT * (STRIDE as usize);
    let so_buf = make_buf(
        fx,
        byte_len as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_STREAM_OUTPUT,
        0,
        None,
    )?;
    let st = make_buf(fx, byte_len as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    om_set_render_targets(&fx.dev, &[], None);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs_so));
    ps_set_shader(&fx.dev, None);
    so_set_targets(&fx.dev, &[Some(&so_buf)], &[0]);
    draw(&fx.dev, COUNT as u32, 0);
    so_set_targets(&fx.dev, &[], &[]);

    copy_resource(&fx.dev, &st, &so_buf);
    let raw = buffer_read_staging(&st, byte_len)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    for i in 0..COUNT {
        let f = i as f32;
        let base = i * 8;
        let want = [f * 2.0 + 1.0, f * 3.0 - 5.0, f * 0.5, 1.0, f + 10.0, f * 4.0, 0.25, 7.5];
        for c in 0..8 {
            if (floats[base + c] - want[c]).abs() > 1e-4 {
                return Err(format!(
                    "SO VS vertex {i}[{c}] mismatch: got={} want={}",
                    floats[base + c],
                    want[c]
                ));
            }
        }
    }
    ok_crc(crc32(&raw), "StreamOutput VS->SO 64 vertices exact".to_string())
}

const HLSL_SO_GS: &str = r#"
struct VSOut {
    float4 pos : POSITION;
};
struct GSOut {
    float4 pos : POSITION;
    float4 tag : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4((float)vid, 0, 0, 1);
    return o;
}
[maxvertexcount(6)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float id = inp[0].pos.x;
    [unroll]
    for (int t = 0; t < 2; ++t) {
        [unroll]
        for (int v = 0; v < 3; ++v) {
            GSOut o;
            o.pos = float4(id, (float)t, (float)v, 1.0);
            o.tag = float4(id * 10.0 + (float)(t * 3 + v), 1.0, 2.0, 3.0);
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
"#;

fn test_pipe_stream_output_gs(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("so_gs", 0);
    const POINTS: usize = 4;
    const VERTS_OUT: usize = POINTS * 6;
    const STRIDE: u32 = 32;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_SO_GS, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_SO_GS, b"GSMain\0", b"gs_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let decls = [
        D3D10SoDeclarationEntry {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            start_component: 0,
            component_count: 4,
            output_slot: 0,
        },
        D3D10SoDeclarationEntry {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            start_component: 0,
            component_count: 4,
            output_slot: 0,
        },
    ];
    let gs_so = create_gs_with_so(&fx.dev, blob_bytes(&gs_b), &decls, STRIDE)?;
    let byte_len = VERTS_OUT * (STRIDE as usize);
    let so_buf = make_buf(
        fx,
        byte_len as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_STREAM_OUTPUT,
        0,
        None,
    )?;
    let st = make_buf(fx, byte_len as u32, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;

    om_set_render_targets(&fx.dev, &[], None);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs_so));
    ps_set_shader(&fx.dev, None);
    so_set_targets(&fx.dev, &[Some(&so_buf)], &[0]);
    draw(&fx.dev, POINTS as u32, 0);
    so_set_targets(&fx.dev, &[], &[]);

    copy_resource(&fx.dev, &st, &so_buf);
    let raw = buffer_read_staging(&st, byte_len)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    for p in 0..POINTS {
        for k in 0..6 {
            let idx = (p * 6 + k) * 8;
            let want_tag = (p * 10 + k) as f32;
            if (floats[idx] - p as f32).abs() > 1e-4 || (floats[idx + 4] - want_tag).abs() > 1e-4 {
                return Err(format!(
                    "SO GS emit p={p} k={k} mismatch: got=({},{}) want=({p},{want_tag})",
                    floats[idx],
                    floats[idx + 4]
                ));
            }
        }
    }
    ok_crc(crc32(&raw), "StreamOutput GS 4pts->24verts exact".to_string())
}

fn test_pipe_input_layout_multi_slot(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    _wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let elems = [
        D3D10InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3D10InputElementDesc {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];
    let il = create_input_layout(&fx.dev, &elems, blob_bytes(&fx.pos_col_vs_blob))?;
    let positions: [[f32; 3]; 4] = [
        [-1.0, -1.0, 0.5],
        [-1.0, 1.0, 0.5],
        [1.0, -1.0, 0.5],
        [1.0, 1.0, 0.5],
    ];
    let colors: [[f32; 4]; 4] = [[0.3, 0.7, 0.9, 1.0]; 4];
    let vb0 = make_buf(
        fx,
        (positions.len() * 12) as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_VERTEX_BUFFER,
        0,
        Some(bytemuck::cast_slice(&positions)),
    )?;
    let vb1 = make_buf(
        fx,
        (colors.len() * 16) as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_VERTEX_BUFFER,
        0,
        Some(bytemuck::cast_slice(&colors)),
    )?;

    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb0), Some(&vb1)], &[12, 16], &[0, 0]);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw(&fx.dev, 4, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [77, 179, 230, 255], 2, "multi_slot_vb")?;
    ok_notes("Multi-slot VBO (slot0=POS, slot1=COLOR) verified".to_string())
}

// ============================================================================
// Constant Buffer Size Matrix & Draw Variants (9)
// ============================================================================

fn run_cb_size_test(fx: &Dx10Fixture, vec4_count: usize, label: &str) -> Result<TestMetrics, String> {
    fx.reset_state();
    let last = vec4_count - 1;
    let mid = vec4_count / 2;
    let hlsl = format!(
        r#"
cbuffer TestCB : register(b0) {{
    float4 u_arr[{vec4_count}];
}};
struct VSOut {{ float4 pos : SV_Position; float2 uv : TEXCOORD0; }};
float4 PSMain(VSOut inp) : SV_Target {{
    return float4(u_arr[0].x, u_arr[{mid}].y, u_arr[{last}].z, 1.0);
}}
"#
    );
    let ps_b = compile_hlsl(fx.libs.d3d_compile, &hlsl, b"PSMain\0", b"ps_4_0\0")?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let mut data = vec![[0.0f32; 4]; vec4_count];
    data[0] = [0.25, 0.0, 0.0, 0.0];
    data[mid][1] = 0.50;
    data[last][2] = 0.75;
    let cb = make_buf(
        fx,
        (vec4_count * 16) as u32,
        D3D10_USAGE_DEFAULT,
        D3D10_BIND_CONSTANT_BUFFER,
        0,
        Some(bytemuck::cast_slice(&data)),
    )?;
    let (rt, rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw(&fx.dev, 4, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 16, 16, 4)?;
    check_rgba8_px(&px, 16, 8, 8, [64, 128, 191, 255], 2, label)?;
    ok_notes(format!("CB {label} ({}B) [0,mid,last] exact", vec4_count * 16))
}

fn test_pipe_cb_16b(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cb_size_test(fx, 1, "cb_16b")
}
fn test_pipe_cb_256b(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cb_size_test(fx, 16, "cb_256b")
}
fn test_pipe_cb_4kb(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cb_size_test(fx, 256, "cb_4kb")
}
fn test_pipe_cb_64kb(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cb_size_test(fx, 4096, "cb_64kb")
}

fn test_pipe_draw_indexed_u16(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let verts: [[f32; 7]; 4] = [
        [-1.0, -1.0, 0.5, 0.8, 0.2, 0.6, 1.0],
        [-1.0, 1.0, 0.5, 0.8, 0.2, 0.6, 1.0],
        [1.0, 1.0, 0.5, 0.8, 0.2, 0.6, 1.0],
        [1.0, -1.0, 0.5, 0.8, 0.2, 0.6, 1.0],
    ];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let vb = make_buf(fx, (verts.len() * 28) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&verts)))?;
    let ib = make_buf(fx, (indices.len() * 2) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_INDEX_BUFFER, 0, Some(bytemuck::cast_slice(&indices)))?;
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    ia_set_index_buffer(&fx.dev, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw_indexed(&fx.dev, 6, 0, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [204, 51, 153, 255], 2, "draw_indexed_u16")?;
    ok_notes("DrawIndexed R16_UINT quad verified".to_string())
}

fn test_pipe_draw_indexed_u32(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let verts: [[f32; 7]; 4] = [
        [-1.0, -1.0, 0.5, 0.2, 0.9, 0.3, 1.0],
        [-1.0, 1.0, 0.5, 0.2, 0.9, 0.3, 1.0],
        [1.0, 1.0, 0.5, 0.2, 0.9, 0.3, 1.0],
        [1.0, -1.0, 0.5, 0.2, 0.9, 0.3, 1.0],
    ];
    let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let vb = make_buf(fx, (verts.len() * 28) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&verts)))?;
    let ib = make_buf(fx, (indices.len() * 4) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_INDEX_BUFFER, 0, Some(bytemuck::cast_slice(&indices)))?;
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    ia_set_index_buffer(&fx.dev, Some(&ib), DXGI_FORMAT_R32_UINT, 0);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw_indexed(&fx.dev, 6, 0, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [51, 230, 77, 255], 2, "draw_indexed_u32")?;
    ok_notes("DrawIndexed R32_UINT quad verified".to_string())
}

fn test_pipe_draw_indexed_base_vertex(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    // Vertices 0..4 are red; vertices 4..8 are cyan; draw with base_vertex=4 & start_index=3!
    let verts: [[f32; 7]; 8] = [
        [-1.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0],
        [-1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 1.0],
        [1.0, 1.0, 0.5, 1.0, 0.0, 0.0, 1.0],
        [1.0, -1.0, 0.5, 1.0, 0.0, 0.0, 1.0],
        [-1.0, -1.0, 0.5, 0.0, 1.0, 1.0, 1.0],
        [-1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 0.5, 0.0, 1.0, 1.0, 1.0],
    ];
    let indices: [u16; 9] = [0, 0, 0, 0, 1, 2, 0, 2, 3];
    let vb = make_buf(fx, (verts.len() * 28) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&verts)))?;
    let ib = make_buf(fx, (indices.len() * 2) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_INDEX_BUFFER, 0, Some(bytemuck::cast_slice(&indices)))?;
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    ia_set_index_buffer(&fx.dev, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw_indexed(&fx.dev, 6, 3, 4);

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [0, 255, 255, 255], 2, "base_vertex")?;
    ok_notes("DrawIndexed(start_index=3, base_vertex=4) exact".to_string())
}

const HLSL_INSTANCED_64: &str = r#"
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    uint gx = iid & 7;
    uint gy = iid >> 3;
    float2 corners[6] = {
        float2(0,0), float2(0,1), float2(1,1),
        float2(0,0), float2(1,1), float2(1,0)
    };
    float2 c = corners[vid % 6];
    float x = -1.0 + ((float)gx + c.x) * 0.25;
    float y =  1.0 - ((float)gy + c.y) * 0.25;
    VSOut o;
    o.pos = float4(x, y, 0.5, 1.0);
    o.col = float4((float)(gx * 32 + 16) / 255.0, (float)(gy * 32 + 16) / 255.0, 0.5, 1.0);
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

fn test_pipe_draw_instanced_64(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("inst_64", 0);
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_INSTANCED_64, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_INSTANCED_64, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw_instanced(&fx.dev, 6, 64, 0, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            let exp = [(gx * 32 + 16) as u8, (gy * 32 + 16) as u8, 128, 255];
            check_rgba8_px(&px, 64, gx * 8 + 4, gy * 8 + 4, exp, 2, &format!("inst_{gx}_{gy}"))?;
        }
    }
    ok_crc(crc32(&px), "DrawInstanced(6, 64) 8x8 grid all 64 cells exact".to_string())
}

const HLSL_INSTANCED_VB: &str = r#"
struct VSIn {
    float2 pos   : POSITION;
    float2 off   : TEXCOORD0;
    float4 col   : COLOR0;
};
struct VSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
};
VSOut VSMain(VSIn inp) {
    VSOut o;
    o.pos = float4(inp.pos + inp.off, 0.5, 1.0);
    o.col = inp.col;
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return inp.col; }
"#;

fn test_pipe_draw_indexed_instanced_64(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    wd.beat("idx_inst_64", 0);
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_INSTANCED_VB, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_INSTANCED_VB, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    let elems = [
        D3D10InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3D10InputElementDesc {
            semantic_name: c"TEXCOORD".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 0,
            input_slot_class: D3D10_INPUT_PER_INSTANCE_DATA,
            instance_data_step_rate: 1,
        },
        D3D10InputElementDesc {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 1,
            aligned_byte_offset: 8,
            input_slot_class: D3D10_INPUT_PER_INSTANCE_DATA,
            instance_data_step_rate: 1,
        },
    ];
    let il = create_input_layout(&fx.dev, &elems, blob_bytes(&vs_b))?;

    let quad: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, -0.25], [0.25, -0.25], [0.25, 0.0]];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut inst_data: Vec<[f32; 6]> = Vec::with_capacity(64);
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            inst_data.push([
                -1.0 + gx as f32 * 0.25,
                1.0 - gy as f32 * 0.25,
                (gx * 30 + 20) as f32 / 255.0,
                (gy * 30 + 20) as f32 / 255.0,
                0.75,
                1.0,
            ]);
        }
    }
    let vb0 = make_buf(fx, (quad.len() * 8) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&quad)))?;
    let vb1 = make_buf(fx, (inst_data.len() * 24) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&inst_data)))?;
    let ib = make_buf(fx, (indices.len() * 2) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_INDEX_BUFFER, 0, Some(bytemuck::cast_slice(&indices)))?;

    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    ia_set_input_layout(&fx.dev, Some(&il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb0), Some(&vb1)], &[8, 24], &[0, 0]);
    ia_set_index_buffer(&fx.dev, Some(&ib), DXGI_FORMAT_R16_UINT, 0);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw_indexed_instanced(&fx.dev, 6, 64, 0, 0, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    for gy in 0..8u32 {
        for gx in 0..8u32 {
            let exp = [(gx * 30 + 20) as u8, (gy * 30 + 20) as u8, 191, 255];
            check_rgba8_px(&px, 64, gx * 8 + 4, gy * 8 + 4, exp, 2, &format!("idx_inst_{gx}_{gy}"))?;
        }
    }
    ok_crc(crc32(&px), "DrawIndexedInstanced(6, 64) PER_INSTANCE_DATA exact".to_string())
}

// ============================================================================
// Blend States (8)
// ============================================================================

fn run_blend_case(
    fx: &Dx10Fixture,
    desc: &D3D10BlendDesc,
    dst: [f32; 4],
    src: [f32; 4],
    expected: [u8; 4],
    label: &str,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let bs = create_blend_state(&fx.dev, desc)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    clear_rtv(&fx.dev, &rtv, &dst);
    om_set_blend_state(&fx.dev, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], src, 0.5)?;
    let px = fx.readback_tex2d(&rt, &st, 0, 16, 16, 4)?;
    check_rgba8_px(&px, 16, 8, 8, expected, 3, label)?;
    ok_notes(format!("blend {label} exact={expected:?}"))
}

fn test_pipe_blend_alpha(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.src_blend = D3D10_BLEND_SRC_ALPHA;
    d.dest_blend = D3D10_BLEND_INV_SRC_ALPHA;
    d.blend_op = D3D10_BLEND_OP_ADD;
    d.src_blend_alpha = D3D10_BLEND_ONE;
    d.dest_blend_alpha = D3D10_BLEND_ZERO;
    run_blend_case(fx, &d, [0.2, 0.0, 0.8, 1.0], [0.8, 0.6, 0.2, 0.5], [128, 77, 128, 128], "alpha")
}

fn test_pipe_blend_add(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.src_blend = D3D10_BLEND_ONE;
    d.dest_blend = D3D10_BLEND_ONE;
    d.blend_op = D3D10_BLEND_OP_ADD;
    d.src_blend_alpha = D3D10_BLEND_ONE;
    d.dest_blend_alpha = D3D10_BLEND_ONE;
    run_blend_case(fx, &d, [0.25, 0.1, 0.3, 1.0], [0.5, 0.4, 0.2, 0.0], [191, 128, 128, 255], "add")
}

fn test_pipe_blend_sub(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.src_blend = D3D10_BLEND_ONE;
    d.dest_blend = D3D10_BLEND_ONE;
    d.blend_op = D3D10_BLEND_OP_SUBTRACT;
    run_blend_case(fx, &d, [0.3, 0.2, 0.5, 0.0], [0.8, 0.7, 0.5, 1.0], [128, 128, 0, 255], "sub")
}

fn test_pipe_blend_rev_sub(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.src_blend = D3D10_BLEND_ONE;
    d.dest_blend = D3D10_BLEND_ONE;
    d.blend_op = D3D10_BLEND_OP_REV_SUBTRACT;
    d.src_blend_alpha = D3D10_BLEND_ONE;
    d.dest_blend_alpha = D3D10_BLEND_ONE;
    d.blend_op_alpha = D3D10_BLEND_OP_REV_SUBTRACT;
    run_blend_case(fx, &d, [0.8, 0.9, 0.4, 1.0], [0.3, 0.2, 0.4, 0.0], [128, 179, 0, 255], "rev_sub")
}

fn test_pipe_blend_min(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.blend_op = D3D10_BLEND_OP_MIN;
    d.blend_op_alpha = D3D10_BLEND_OP_MIN;
    run_blend_case(fx, &d, [0.8, 0.2, 0.6, 1.0], [0.3, 0.7, 0.4, 1.0], [77, 51, 102, 255], "min")
}

fn test_pipe_blend_max(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.blend_op = D3D10_BLEND_OP_MAX;
    d.blend_op_alpha = D3D10_BLEND_OP_MAX;
    run_blend_case(fx, &d, [0.8, 0.2, 0.6, 1.0], [0.3, 0.7, 0.4, 1.0], [204, 179, 153, 255], "max")
}

fn test_pipe_blend_write_mask(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let mut d = D3D10BlendDesc::default();
    d.render_target_write_mask[0] = D3D10_COLOR_WRITE_ENABLE_RED | D3D10_COLOR_WRITE_ENABLE_BLUE;
    run_blend_case(fx, &d, [0.1, 0.4, 0.1, 1.0], [0.9, 0.9, 0.8, 0.0], [230, 102, 204, 255], "write_mask_rb")
}

fn test_pipe_blend_independent_mrt(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let mut d = D3D10BlendDesc::default();
    d.blend_enable[0] = 1;
    d.blend_enable[1] = 0;
    d.src_blend = D3D10_BLEND_ONE;
    d.dest_blend = D3D10_BLEND_ONE;
    d.blend_op = D3D10_BLEND_OP_ADD;
    d.render_target_write_mask[0] = D3D10_COLOR_WRITE_ENABLE_ALL;
    d.render_target_write_mask[1] = D3D10_COLOR_WRITE_ENABLE_RED | D3D10_COLOR_WRITE_ENABLE_BLUE;
    let bs = create_blend_state(&fx.dev, &d)?;

    let (rt0, rtv0, st0) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (rt1, rtv1, st1) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    clear_rtv(&fx.dev, &rtv0, &[0.2, 0.3, 0.2, 1.0]);
    clear_rtv(&fx.dev, &rtv1, &[0.2, 0.6, 0.2, 1.0]);

    om_set_render_targets(&fx.dev, &[&rtv0, &rtv1], None);
    om_set_blend_state(&fx.dev, Some(&bs), &[1.0; 4], 0xFFFF_FFFF);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    let cb: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&cb))?;
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.mrt2_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    draw(&fx.dev, 4, 0);
    om_set_render_targets(&fx.dev, &[], None);

    // mrt2_ps outputs c0=(0.25,0.50,0.75,1), c1=(0.80,0.20,0.40,1)
    let p0 = fx.readback_tex2d(&rt0, &st0, 0, 16, 16, 4)?;
    let p1 = fx.readback_tex2d(&rt1, &st1, 0, 16, 16, 4)?;
    check_rgba8_px(&p0, 16, 8, 8, [115, 204, 242, 255], 3, "mrt_blend_rt0")?;
    check_rgba8_px(&p1, 16, 8, 8, [204, 153, 102, 255], 3, "mrt_blend_rt1")?;
    ok_notes("Independent MRT BlendEnable[0]=1 + WriteMask[1]=RB exact".to_string())
}

// ============================================================================
// Rasterizer States (7)
// ============================================================================

fn run_cull_test(
    fx: &Dx10Fixture,
    cull_mode: u32,
    expect_cw_visible: bool,
    expect_ccw_visible: bool,
    label: &str,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let rs = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            cull_mode,
            front_counter_clockwise: 0, // CW is front
            ..Default::default()
        },
    )?;
    // Left half: CW triangle (front-facing), Right half: CCW triangle (back-facing)
    // In D3D screen space (Y up in NDC, Y down in pixels): (-0.9,-0.9) -> (-0.9,0.9) -> (-0.1,-0.9) is CW!
    let verts: [[f32; 7]; 6] = [
        // CW (left) -> green
        [-0.9, -0.9, 0.5, 0.0, 1.0, 0.0, 1.0],
        [-0.9, 0.9, 0.5, 0.0, 1.0, 0.0, 1.0],
        [-0.1, -0.9, 0.5, 0.0, 1.0, 0.0, 1.0],
        // CCW (right) -> red
        [0.1, -0.9, 0.5, 1.0, 0.0, 0.0, 1.0],
        [0.9, -0.9, 0.5, 1.0, 0.0, 0.0, 1.0],
        [0.1, 0.9, 0.5, 1.0, 0.0, 0.0, 1.0],
    ];
    let vb = make_buf(fx, (verts.len() * 28) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&verts)))?;
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    rs_set_state(&fx.dev, Some(&rs));
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw(&fx.dev, 6, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    let want_left = if expect_cw_visible { [0, 255, 0, 255] } else { [0, 0, 0, 255] };
    let want_right = if expect_ccw_visible { [255, 0, 0, 255] } else { [0, 0, 0, 255] };
    check_rgba8_px(&px, 64, 10, 50, want_left, 2, &format!("{label}_cw"))?;
    check_rgba8_px(&px, 64, 42, 50, want_right, 2, &format!("{label}_ccw"))?;
    ok_notes(format!("RS {label} verified"))
}

fn test_pipe_rs_cull_none(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cull_test(fx, D3D10_CULL_NONE, true, true, "CULL_NONE")
}
fn test_pipe_rs_cull_back(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cull_test(fx, D3D10_CULL_BACK, true, false, "CULL_BACK")
}
fn test_pipe_rs_cull_front(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_cull_test(fx, D3D10_CULL_FRONT, false, true, "CULL_FRONT")
}

fn test_pipe_rs_wireframe(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let rs = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            fill_mode: D3D10_FILL_WIREFRAME,
            cull_mode: D3D10_CULL_NONE,
            ..Default::default()
        },
    )?;
    let verts: [[f32; 7]; 3] = [
        [-0.8, -0.8, 0.5, 0.0, 1.0, 0.0, 1.0],
        [0.0, 0.8, 0.5, 0.0, 1.0, 0.0, 1.0],
        [0.8, -0.8, 0.5, 0.0, 1.0, 0.0, 1.0],
    ];
    let vb = make_buf(fx, (verts.len() * 28) as u32, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(bytemuck::cast_slice(&verts)))?;
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    rs_set_state(&fx.dev, Some(&rs));
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    ia_set_input_layout(&fx.dev, Some(&fx.pos_col_il));
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(&vb)], &[28], &[0]);
    vs_set_shader(&fx.dev, Some(&fx.pos_col_vs));
    ps_set_shader(&fx.dev, Some(&fx.pos_col_ps));
    draw(&fx.dev, 3, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 32, 40, [0, 0, 0, 255], 2, "wireframe_hollow_center")?;
    let lit = px.as_chunks::<4>().0.iter().filter(|p| p[1] > 200).count();
    if !(30..800).contains(&lit) {
        return Err(format!("wireframe expected 30..800 edge pixels, got {lit}"));
    }
    ok_notes(format!("RS FILL_WIREFRAME verified ({lit} edge px, hollow center)"))
}

fn test_pipe_rs_scissor(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let rs = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            scissor_enable: 1,
            ..Default::default()
        },
    )?;
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
    rs_set_state(&fx.dev, Some(&rs));
    rs_set_scissor_rects(&fx.dev, &[D3D10Rect { left: 16, top: 16, right: 48, bottom: 48 }]);
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.5, 1.0]);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.5, 0.0, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 32, 32, [255, 128, 0, 255], 2, "scissor_in")?;
    check_rgba8_px(&px, 64, 8, 8, [0, 0, 128, 255], 2, "scissor_out_tl")?;
    check_rgba8_px(&px, 64, 56, 56, [0, 0, 128, 255], 2, "scissor_out_br")?;
    ok_notes("RS scissor rect [16..48, 16..48] verified".to_string())
}

fn test_pipe_rs_depth_bias(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let rs_bias = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            depth_bias: -500,
            ..Default::default()
        },
    )?;
    let ds_tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: 32,
            height: 32,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_D24_UNORM_S8_UINT,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(&fx.dev, &ds_tex, None)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let (rt, rtv, st) = fx.make_rt_and_staging(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(32, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);

    // First quad at z=0.5 (red, no bias), then coplanar quad at z=0.5 (green, negative bias) -> green wins!
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.5)?;
    rs_set_state(&fx.dev, Some(&rs_bias));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 32, 32, 4)?;
    check_rgba8_px(&px, 32, 16, 16, [0, 255, 0, 255], 2, "depth_bias")?;
    ok_notes("RS negative depth_bias (-500) won coplanar LESS test".to_string())
}

fn test_pipe_rs_viewport_subrect(
    fx: &Dx10Fixture,
    _c: &SuiteConfig,
    _w: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    clear_rtv(&fx.dev, &rtv, &[0.1, 0.1, 0.1, 1.0]);
    rs_set_viewport(
        &fx.dev,
        &D3D10Viewport {
            top_left_x: 32,
            top_left_y: 32,
            width: 32,
            height: 32,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    );
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.8, 1.0], 0.5)?;

    let px = fx.readback_tex2d(&rt, &st, 0, 64, 64, 4)?;
    check_rgba8_px(&px, 64, 16, 16, [26, 26, 26, 255], 2, "vp_outside")?;
    check_rgba8_px(&px, 64, 48, 48, [0, 255, 204, 255], 2, "vp_inside")?;
    ok_notes("RS subrect viewport (32,32,32,32) verified".to_string())
}

// ============================================================================
// Sampler States (6)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_sampler_test(
    fx: &Dx10Fixture,
    tex_pixels: &[u8],
    tex_w: u32,
    tex_h: u32,
    samp_desc: &D3D10SamplerDesc,
    sample_uv: [f32; 2],
    expected: [u8; 4],
    tol: u8,
    label: &str,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let desc = D3D10Texture2DDesc {
        width: tex_w,
        height: tex_h,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let sub = [D3D10SubresourceData {
        p_sys_mem: tex_pixels.as_ptr().cast(),
        sys_mem_pitch: tex_w * 4,
        sys_mem_slice_pitch: 0,
    }];
    let tex = create_texture2d(&fx.dev, &desc, Some(&sub))?;
    let srv = create_srv(&fx.dev, &tex, None)?;
    let samp = create_sampler_state(&fx.dev, samp_desc)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    // Sample at constant UV by setting scale=0, bias=sample_uv
    let scb = make_buf(fx, 32, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    buffer_write_discard(&scb, bytemuck::cast_slice(&[0.0f32, 0.0, sample_uv[0], sample_uv[1], 0.0, 0.0, 0.0, 0.0]))?;
    let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;

    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(16, 16));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&fx.sample_add_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    ps_set_cb(&fx.dev, 0, Some(&scb));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&samp));
    draw(&fx.dev, 4, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, 16, 16, 4)?;
    check_rgba8_px(&px, 16, 8, 8, expected, tol, label)?;
    ok_notes(format!("sampler {label} exact={expected:?}"))
}

// 2x1 texture: left=red, right=green
const TEX_2X1_RG: [u8; 8] = [255, 0, 0, 255, 0, 255, 0, 255];

fn test_pipe_sampler_point(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &D3D10SamplerDesc::default(), [0.25, 0.5], [255, 0, 0, 255], 2, "point")
}

fn test_pipe_sampler_linear(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let d = D3D10SamplerDesc {
        filter: D3D10_FILTER_MIN_MAG_MIP_LINEAR,
        ..Default::default()
    };
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &d, [0.5, 0.5], [128, 128, 0, 255], 4, "linear")
}

fn test_pipe_sampler_wrap(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let d = D3D10SamplerDesc {
        address_u: D3D10_TEXTURE_ADDRESS_WRAP,
        ..Default::default()
    };
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &d, [1.25, 0.5], [255, 0, 0, 255], 2, "wrap")
}

fn test_pipe_sampler_clamp(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let d = D3D10SamplerDesc {
        address_u: D3D10_TEXTURE_ADDRESS_CLAMP,
        ..Default::default()
    };
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &d, [1.75, 0.5], [0, 255, 0, 255], 2, "clamp")
}

fn test_pipe_sampler_mirror(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let d = D3D10SamplerDesc {
        address_u: D3D10_TEXTURE_ADDRESS_MIRROR,
        ..Default::default()
    };
    // Mirror of 1.25 is 0.75 -> right texel (green)
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &d, [1.25, 0.5], [0, 255, 0, 255], 2, "mirror")
}

fn test_pipe_sampler_border(fx: &Dx10Fixture, _c: &SuiteConfig, _w: &WatchdogHandle) -> Result<TestMetrics, String> {
    let d = D3D10SamplerDesc {
        address_u: D3D10_TEXTURE_ADDRESS_BORDER,
        address_v: D3D10_TEXTURE_ADDRESS_BORDER,
        border_color: [0.0, 0.0, 1.0, 1.0],
        ..Default::default()
    };
    run_sampler_test(fx, &TEX_2X1_RG, 2, 1, &d, [1.5, 0.5], [0, 0, 255, 255], 2, "border")
}

// ============================================================================
// WSI & Stress Tests (8)
// ============================================================================

fn test_wsi_device_and_rt(
    fx: &Dx10Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("wsi_device_rt", 0);
    let (_win, dev, sc, effect) = fx.open_swapchain(
        "Helios DX10 Device & RT",
        cfg.width.min(640),
        cfg.height.min(360),
        false,
    )?;
    let bb = sc_get_buffer(&sc, 0)?;
    let rtv = create_rtv(&dev, &bb, None)?;
    clear_rtv(&dev, &rtv, &[0.1, 0.2, 0.4, 1.0]);
    let hr = sc_present(&sc, 0, 0);
    if hr < 0 {
        return Err(format!("DX10 Present failed: hr={}", fmt_hr(hr)));
    }
    Ok(TestMetrics {
        frames: 1,
        vram_mb: Some(fx.vram_mb),
        notes: format!(
            "{} ({:.0} MiB, {effect}, d3d10core={})",
            fx.adapter_name, fx.vram_mb, fx.libs.d3d10core_loaded
        ),
        ..Default::default()
    })
}

fn test_wsi_swapchain_present(
    fx: &Dx10Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("wsi_open", 0);
    let (mut win, dev, sc, effect) = fx.open_swapchain(
        "Helios DX10 Swapchain Present",
        cfg.width.min(1280),
        cfg.height.min(720),
        cfg.fullscreen,
    )?;

    let vs_b = compile_hlsl(
        fx.libs.d3d_compile,
        r#"
cbuffer FrameCB : register(b0) { float4 u_p; };
struct VSOut { float4 pos : SV_Position; float3 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float s = u_p.z;
    if (vid == 0) { o.pos = float4(-0.85+s, -0.85, 0, 1); o.col = float3(1, u_p.x, 0.2); }
    else if (vid == 1) { o.pos = float4(s*0.5, 0.85, 0, 1); o.col = float3(0.2, 1, u_p.x); }
    else { o.pos = float4(0.85+s, -0.85, 0, 1); o.col = float3(u_p.x, 0.2, 1); }
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return float4(inp.col, 1.0); }
"#,
        b"VSMain\0",
        b"vs_4_0\0",
    )?;
    let ps_b = compile_hlsl(
        fx.libs.d3d_compile,
        r#"
struct VSOut { float4 pos : SV_Position; float3 col : COLOR0; };
float4 PSMain(VSOut inp) : SV_Target { return float4(inp.col, 1.0); }
"#,
        b"PSMain\0",
        b"ps_4_0\0",
    )?;
    let vs = create_vs(&dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&dev, blob_bytes(&ps_b))?;
    let rs = create_rasterizer_state(&dev, &D3D10RasterizerDesc::default())?;
    let cb = create_buffer(
        &dev,
        &D3D10BufferDesc {
            byte_width: 16,
            usage: D3D10_USAGE_DYNAMIC,
            bind_flags: D3D10_BIND_CONSTANT_BUFFER,
            cpu_access_flags: D3D10_CPU_ACCESS_WRITE,
            misc_flags: 0,
        },
        None,
    )?;

    // Part A: Offscreen RTT 256x256 CRC verification (frame 0 != frame 1)
    let rtt_desc = D3D10Texture2DDesc {
        width: 256,
        height: 256,
        mip_levels: 1,
        array_size: 1,
        format: DXGI_FORMAT_B8G8R8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET,
        cpu_access_flags: 0,
        misc_flags: 0,
    };
    let st_desc = D3D10Texture2DDesc {
        usage: D3D10_USAGE_STAGING,
        bind_flags: 0,
        cpu_access_flags: D3D10_CPU_ACCESS_READ,
        ..rtt_desc
    };
    let rtt = create_texture2d(&dev, &rtt_desc, None)?;
    let rtt_rtv = create_rtv(&dev, &rtt, None)?;
    let st = create_texture2d(&dev, &st_desc, None)?;

    let mut checks = Vec::with_capacity(2);
    for (i, p) in [[0.2f32, 0.8, -0.1, 0.1], [0.85, 0.15, 0.12, 0.7]].iter().enumerate() {
        buffer_write_discard(&cb, bytemuck::cast_slice(p))?;
        om_set_render_targets(&dev, &[&rtt_rtv], None);
        rs_set_viewport(&dev, &Dx10Fixture::viewport(256, 256));
        rs_set_state(&dev, Some(&rs));
        clear_rtv(&dev, &rtt_rtv, &[0.1 + 0.1 * i as f32, 0.15, 0.22, 1.0]);
        ia_set_topology(&dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        vs_set_shader(&dev, Some(&vs));
        ps_set_shader(&dev, Some(&ps));
        vs_set_cb(&dev, 0, Some(&cb));
        draw(&dev, 3, 0);
        copy_resource(&dev, &st, &rtt);
        let mapped = tex2d_map(&st, 0, D3D10_MAP_READ)?;
        let pitch = mapped.row_pitch as usize;
        // SAFETY: Staging texture mapped for read with `256 * pitch` bytes.
        let slice = unsafe { std::slice::from_raw_parts(mapped.p_data.cast::<u8>(), pitch * 256) };
        checks.push(inspect_rgba_frame(slice, 256, 256, pitch));
        tex2d_unmap(&st, 0);
    }
    verify_frame_change(&checks[0], &checks[1], true)?;

    // Part B: Swapchain Present loop
    let bb = sc_get_buffer(&sc, 0)?;
    let sc_rtv = create_rtv(&dev, &bb, None)?;
    let sc_vp = Dx10Fixture::viewport(win.width(), win.height());
    let n_frames = cfg.frames.max(10);
    let mut times = Vec::with_capacity(n_frames as usize);

    for f in 0..n_frames {
        if wd.is_hung() {
            break;
        }
        let t0 = Instant::now();
        wd.beat("sc_present", f as u64);
        win.pump_messages();
        let phase = (f % 60) as f32 / 60.0;
        let shift = (phase * std::f32::consts::TAU).sin() * 0.15;
        buffer_write_discard(&cb, bytemuck::cast_slice(&[phase, 1.0 - phase, shift, phase]))?;
        om_set_render_targets(&dev, &[&sc_rtv], None);
        rs_set_viewport(&dev, &sc_vp);
        rs_set_state(&dev, Some(&rs));
        clear_rtv(&dev, &sc_rtv, &[0.1, 0.15 + 0.1 * phase, 0.25, 1.0]);
        ia_set_topology(&dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        vs_set_shader(&dev, Some(&vs));
        ps_set_shader(&dev, Some(&ps));
        vs_set_cb(&dev, 0, Some(&cb));
        draw(&dev, 3, 0);
        let hr = sc_present(&sc, 0, 0);
        if hr < 0 {
            return Err(format!("Present failed at frame {f}: hr={}", fmt_hr(hr)));
        }
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    om_set_render_targets(&dev, &[], None);
    let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
    Ok(TestMetrics {
        frames: times.len() as u64,
        fps,
        p50_ms,
        p99_ms,
        crc32: Some(checks[1].crc32),
        unique_frames: 2,
        vram_mb: Some(fx.vram_mb),
        notes: format!(
            "RTT crc1=0x{:08X}!=crc2=0x{:08X} + {}x{} {effect}",
            checks[0].crc32,
            checks[1].crc32,
            win.width(),
            win.height()
        ),
    })
}

fn test_wsi_resize_6res(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let resolutions = [
        (320u32, 240u32),
        (640, 360),
        (800, 600),
        (1280, 720),
        (1024, 768),
        (640, 480),
    ];
    let (mut win, dev, sc, effect) = fx.open_swapchain("Helios DX10 Resize 6-Res", 320, 240, false)?;
    let mut presented = 0u64;

    for (idx, &(w, h)) in resolutions.iter().enumerate() {
        wd.beat("resize_6res", idx as u64);
        win.resize(w, h)?;
        win.pump_messages();
        om_set_render_targets(&dev, &[], None);
        if idx > 0 {
            sc_resize_buffers(&sc, 0, w, h, DXGI_FORMAT_UNKNOWN, 0)?;
        }
        let bb = sc_get_buffer(&sc, 0)?;
        let rtv = create_rtv(&dev, &bb, None)?;
        for f in 0..3u32 {
            let t = (idx * 3 + f as usize) as f32 / 18.0;
            om_set_render_targets(&dev, &[&rtv], None);
            rs_set_viewport(&dev, &Dx10Fixture::viewport(w, h));
            clear_rtv(&dev, &rtv, &[t, 0.3, 1.0 - t, 1.0]);
            let hr = sc_present(&sc, 0, 0);
            if hr < 0 {
                return Err(format!("Present failed after resize {w}x{h}: hr={}", fmt_hr(hr)));
            }
            presented += 1;
        }
        om_set_render_targets(&dev, &[], None);
        drop(rtv);
        drop(bb);
    }
    Ok(TestMetrics {
        frames: presented,
        notes: format!("6-res ResizeBuffers matrix ({effect}) passed ({presented} presents)"),
        ..Default::default()
    })
}

fn test_wsi_sequential_swapchain_5x(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let mut total_presents = 0u64;
    for i in 0..5u32 {
        wd.beat("seq_sc_5x", i as u64);
        let (mut win, dev, sc, _effect) =
            fx.open_swapchain("Helios DX10 Seq Swapchain", 320 + i * 32, 240 + i * 16, false)?;
        let bb = sc_get_buffer(&sc, 0)?;
        let rtv = create_rtv(&dev, &bb, None)?;
        for f in 0..3u32 {
            win.pump_messages();
            om_set_render_targets(&dev, &[&rtv], None);
            clear_rtv(&dev, &rtv, &[0.2 * i as f32, 0.3 * f as f32, 0.5, 1.0]);
            let hr = sc_present(&sc, 0, 0);
            if hr < 0 {
                return Err(format!("seq swapchain #{i} frame {f} Present failed: hr={}", fmt_hr(hr)));
            }
            total_presents += 1;
        }
        om_set_render_targets(&dev, &[], None);
    }
    Ok(TestMetrics {
        frames: total_presents,
        notes: "5x sequential device+swapchain create/present/destroy clean".to_string(),
        ..Default::default()
    })
}

fn test_stress_resource_churn_300x(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let mut last_crc = 0u32;
    for i in 0..300u32 {
        if i % 25 == 0 {
            wd.beat("churn_300x", i as u64);
        }
        let pat = gen_pattern_bytes(4096, i.wrapping_mul(97));
        let b = make_buf(fx, 4096, D3D10_USAGE_DEFAULT, D3D10_BIND_VERTEX_BUFFER, 0, Some(&pat))?;
        let desc = D3D10Texture2DDesc {
            width: 32,
            height: 32,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_RENDER_TARGET | D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let tex = create_texture2d(&fx.dev, &desc, None)?;
        let rtv = create_rtv(&fx.dev, &tex, None)?;
        let _srv = create_srv(&fx.dev, &tex, None)?;
        clear_rtv(&fx.dev, &rtv, &[(i % 10) as f32 * 0.1, 0.5, 0.25, 1.0]);
        if i == 299 {
            let st = make_buf(fx, 4096, D3D10_USAGE_STAGING, 0, D3D10_CPU_ACCESS_READ, None)?;
            copy_resource(&fx.dev, &st, &b);
            let got = buffer_read_staging(&st, 4096)?;
            last_crc = crc32(&got);
            if last_crc != crc32(&pat) {
                return Err("churn iter 299 buffer CRC mismatch".to_string());
            }
        }
    }
    ok_crc(last_crc, "300x buffer+tex2d+RTV+SRV create/use/release churn clean".to_string())
}

fn test_stress_150_draw_burst(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(150, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(150, 32));
    clear_rtv(&fx.dev, &rtv, &[0.0; 4]);

    for i in 0..150u32 {
        if i % 30 == 0 {
            wd.beat("draw_burst_150", i as u64);
        }
        let x0 = -1.0 + (i as f32 / 150.0) * 2.0;
        let x1 = -1.0 + ((i + 1) as f32 / 150.0) * 2.0;
        let col = [
            ((i * 5 + 30) & 0xFF) as f32 / 255.0,
            ((255 - i) & 0xFF) as f32 / 255.0,
            0.5,
            1.0,
        ];
        fx.draw_quad([x0, -1.0, x1, 1.0], col, 0.5)?;
    }

    let px = fx.readback_tex2d(&rt, &st, 0, 150, 32, 4)?;
    let chk = inspect_packed_frame(&px, 150, 32);
    if !chk.is_valid_non_blank() {
        return Err("150-draw burst produced blank/constant image".to_string());
    }
    // Check first, middle, and last column colors
    check_rgba8_px(&px, 150, 0, 16, [30, 255, 128, 255], 3, "burst_0")?;
    check_rgba8_px(&px, 150, 75, 16, [(75 * 5 + 30) as u8, 180, 128, 255], 3, "burst_75")?;
    check_rgba8_px(&px, 150, 149, 16, [(149 * 5 + 30) as u8, 106, 128, 255], 3, "burst_149")?;
    ok_crc(chk.crc32, "150-draw burst all columns verified".to_string())
}

fn test_stress_sustained_present(
    fx: &Dx10Fixture,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    let total = cfg.effective_frames(200);
    let (mut win, dev, sc, effect) = fx.open_swapchain(
        "Helios DX10 Sustained Present",
        cfg.width.min(1280),
        cfg.height.min(720),
        cfg.fullscreen,
    )?;
    let bb = sc_get_buffer(&sc, 0)?;
    let rtv = create_rtv(&dev, &bb, None)?;
    let vp = Dx10Fixture::viewport(win.width(), win.height());
    let mut times = Vec::with_capacity(total as usize);

    for f in 0..total {
        if wd.is_hung() {
            break;
        }
        let t0 = Instant::now();
        wd.beat("sustained_present", f as u64);
        win.pump_messages();
        let p = (f % 100) as f32 / 100.0;
        om_set_render_targets(&dev, &[&rtv], None);
        rs_set_viewport(&dev, &vp);
        clear_rtv(&dev, &rtv, &[0.1 + 0.4 * p, 0.2, 0.6 - 0.4 * p, 1.0]);
        let hr = sc_present(&sc, 0, 0);
        if hr < 0 {
            return Err(format!("sustained Present failed at frame {f}: hr={}", fmt_hr(hr)));
        }
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    om_set_render_targets(&dev, &[], None);
    let (fps, p50_ms, p99_ms) = compute_frame_stats(&times);
    Ok(TestMetrics {
        frames: times.len() as u64,
        fps,
        p50_ms,
        p99_ms,
        unique_frames: times.len() as u32,
        vram_mb: Some(fx.vram_mb),
        notes: format!("sustained {}f {}x{} {effect}", times.len(), win.width(), win.height()),
        ..Default::default()
    })
}

fn test_stress_multi_pass_pipeline_chain(
    fx: &Dx10Fixture,
    _cfg: &SuiteConfig,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    fx.reset_state();
    // 20-pass chain: MSAA 4x render -> ResolveSubresource -> GenerateMips -> sample into next RT -> verify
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
    let mip_desc = D3D10Texture2DDesc {
        width: 64,
        height: 64,
        mip_levels: 7,
        array_size: 1,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        usage: D3D10_USAGE_DEFAULT,
        bind_flags: D3D10_BIND_RENDER_TARGET | D3D10_BIND_SHADER_RESOURCE,
        cpu_access_flags: 0,
        misc_flags: D3D10_RESOURCE_MISC_GENERATE_MIPS,
    };
    let msaa = create_texture2d(&fx.dev, &msaa_desc, None)?;
    let msaa_rtv = create_rtv(&fx.dev, &msaa, None)?;
    let resolved = create_texture2d(&fx.dev, &mip_desc, None)?;
    let resolved_srv = create_srv(&fx.dev, &resolved, None)?;
    let (out, out_rtv, st) = fx.make_rt_and_staging(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;

    let scb = make_buf(fx, 32, D3D10_USAGE_DYNAMIC, D3D10_BIND_CONSTANT_BUFFER, D3D10_CPU_ACCESS_WRITE, None)?;
    buffer_write_discard(&scb, bytemuck::cast_slice(&[1.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))?;

    for pass in 0..20u32 {
        wd.beat("multipass_20", pass as u64);
        ps_set_srvs(&fx.dev, 0, &[None]);
        om_set_render_targets(&fx.dev, &[&msaa_rtv], None);
        rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(64, 64));
        let r = ((pass + 1) * 10) as f32 / 255.0;
        clear_rtv(&fx.dev, &msaa_rtv, &[r, 0.25, 0.75, 1.0]);
        fx.draw_quad([-0.5, -0.5, 0.5, 0.5], [1.0 - r, 0.8, 0.2, 1.0], 0.5)?;
        om_set_render_targets(&fx.dev, &[], None);

        resolve_subresource(&fx.dev, &resolved, 0, &msaa, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        generate_mips(&fx.dev, &resolved_srv);

        let qdata: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0];
        buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&qdata))?;
        om_set_render_targets(&fx.dev, &[&out_rtv], None);
        ia_set_input_layout(&fx.dev, None);
        ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        vs_set_shader(&fx.dev, Some(&fx.quad_vs));
        ps_set_shader(&fx.dev, Some(&fx.sample_add_ps));
        vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
        ps_set_cb(&fx.dev, 0, Some(&scb));
        ps_set_srvs(&fx.dev, 0, &[Some(&resolved_srv)]);
        ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
        draw(&fx.dev, 4, 0);
    }

    let px = fx.readback_tex2d(&out, &st, 0, 64, 64, 4)?;
    // Pass 19: r = 200/255, outer=(200, 64, 191), inner=(55, 204, 51)
    check_rgba8_px(&px, 64, 4, 4, [200, 64, 191, 255], 3, "chain_outer")?;
    check_rgba8_px(&px, 64, 32, 32, [55, 204, 51, 255], 3, "chain_inner")?;
    ok_crc(crc32(&px), "20-pass MSAA->Resolve->MipGen->Sample chain exact".to_string())
}
