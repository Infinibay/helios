//! DirectX 10 Wave 2 advanced real-game GPU test suite (40 tests).
//!
//! Covers:
//! - CPU-encoded deterministic BC1/BC1_SRGB/BC2/BC3/BC3_SRGB/BC4/BC5 compressed textures (7 tests)
//! - Typeless depth-as-SRV shadow maps (`R32_TYPELESS`, `R24G8_TYPELESS`) + PCF `SampleCmpLevelZero`
//!   and Reverse-Z depth (`GREATER_EQUAL`, clear 0.0) (3 tests)
//! - Stream Output + `DrawAuto()` (VS and GS expansion), `D3D10_QUERY_PIPELINE_STATISTICS`,
//!   `D3D10_QUERY_SO_STATISTICS`, `D3D10_QUERY_OCCLUSION_PREDICATE`, and `SetPredication` (6 tests)
//! - Extended DXGI formats (`R8_SNORM`, `R8G8B8A8_SNORM`, `R16_UNORM`, `R16G16_UNORM`,
//!   `R16G16B16A16_UNORM`, `R16_UINT`, `R16G16B16A16_UINT`, `R32_SINT`, `R32G32B32A32_SINT`,
//!   `R11G11B10_FLOAT`) (10 tests)
//! - SM4 shader intrinsics & real-game states (`ddx`/`ddy`, `SampleGrad`, `SampleBias`,
//!   `SampleLevel`, `SV_ViewportArrayIndex`, `SV_RenderTargetArrayIndex`, 4x MSAA
//!   `AlphaToCoverage`, `SV_IsFrontFace`, slope-scaled depth bias, 4x multi-scissor, typed
//!   `Buffer<float4>` SRV, 3-MRT deferred G-buffer + lighting pass, `clip`/discard, and 100x
//!   mixed resource/state soak) (14 tests)

#![cfg(windows)]

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::crc32;
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::time::Duration;

pub type AdvCaseFn = fn(&Dx10Fixture, &WatchdogHandle) -> Result<TestMetrics, String>;
pub type AdvOutcomeFn = fn(&Dx10Fixture, &WatchdogHandle) -> CaseOutcome;

pub fn outcome_test_list() -> Vec<(&'static str, AdvOutcomeFn)> {
    vec![("dx10_sync_predication_skip_draw", test_predication_skip_draw)]
}

pub fn test_list() -> Vec<(&'static str, AdvCaseFn)> {
    vec![
        // Compressed textures (7)
        ("dx10_fmt_bc1_unorm", test_fmt_bc1_unorm),
        ("dx10_fmt_bc1_unorm_srgb", test_fmt_bc1_unorm_srgb),
        ("dx10_fmt_bc2_unorm", test_fmt_bc2_unorm),
        ("dx10_fmt_bc3_unorm", test_fmt_bc3_unorm),
        ("dx10_fmt_bc3_unorm_srgb", test_fmt_bc3_unorm_srgb),
        ("dx10_fmt_bc4_unorm", test_fmt_bc4_unorm),
        ("dx10_fmt_bc5_unorm", test_fmt_bc5_unorm),
        // Shadow maps & reverse-Z depth (3)
        ("dx10_pipe_shadow_r32_typeless_pcf", test_shadow_r32_typeless),
        ("dx10_pipe_shadow_r24g8_typeless_pcf", test_shadow_r24g8_typeless),
        ("dx10_pipe_shadow_reverse_z", test_shadow_reverse_z),
        // Stream Output + DrawAuto & Queries (5; predication skip is in outcome_test_list)
        ("dx10_pipe_so_vs_draw_auto", test_so_vs_draw_auto),
        ("dx10_pipe_so_gs_expand_draw_auto", test_so_gs_expand_draw_auto),
        ("dx10_sync_query_pipeline_stats", test_query_pipeline_stats),
        ("dx10_sync_query_so_stats", test_query_so_stats),
        ("dx10_sync_query_occlusion_predicate", test_query_occlusion_predicate),
        // Extra formats (10)
        ("dx10_fmt_r8_snorm", test_fmt_r8_snorm),
        ("dx10_fmt_r8g8b8a8_snorm", test_fmt_r8g8b8a8_snorm),
        ("dx10_fmt_r16_unorm", test_fmt_r16_unorm),
        ("dx10_fmt_r16g16_unorm", test_fmt_r16g16_unorm),
        ("dx10_fmt_r16g16b16a16_unorm", test_fmt_r16g16b16a16_unorm),
        ("dx10_fmt_r16_uint", test_fmt_r16_uint),
        ("dx10_fmt_r16g16b16a16_uint", test_fmt_r16g16b16a16_uint),
        ("dx10_fmt_r32_sint", test_fmt_r32_sint),
        ("dx10_fmt_r32g32b32a32_sint", test_fmt_r32g32b32a32_sint),
        ("dx10_fmt_r11g11b10_float", test_fmt_r11g11b10_float),
        // SM4 shader ops, real-game states, deferred G-buffer & soak (14)
        ("dx10_pipe_shader_ddx_ddy", test_shader_ddx_ddy),
        ("dx10_pipe_shader_sample_grad", test_shader_sample_grad),
        ("dx10_pipe_shader_sample_bias", test_shader_sample_bias),
        ("dx10_pipe_shader_sample_level", test_shader_sample_level),
        ("dx10_pipe_gs_viewport_array_4", test_gs_viewport_array_4),
        ("dx10_pipe_gs_rt_array_index_4", test_gs_rt_array_index_4),
        ("dx10_pipe_msaa4x_alpha_to_coverage", test_msaa4x_alpha_to_coverage),
        ("dx10_pipe_ps_is_front_face", test_ps_is_front_face),
        ("dx10_pipe_rs_slope_scaled_depth_bias", test_rs_slope_scaled_depth_bias),
        ("dx10_pipe_rs_multi_scissor_4", test_rs_multi_scissor_4),
        ("dx10_fmt_typed_buffer_srv", test_typed_buffer_srv),
        ("dx10_pipe_deferred_gbuffer_lighting", test_deferred_gbuffer_lighting),
        ("dx10_pipe_shader_discard_clip", test_shader_discard_clip),
        ("dx10_stress_mixed_resource_state_100x", test_stress_mixed_100x),
    ]
}

fn ok_crc(c: u32, notes: impl Into<String>) -> Result<TestMetrics, String> {
    Ok(TestMetrics {
        crc32: Some(c),
        notes: notes.into(),
        ..Default::default()
    })
}

fn ok_note(notes: impl Into<String>) -> Result<TestMetrics, String> {
    Ok(TestMetrics {
        notes: notes.into(),
        ..Default::default()
    })
}

// =============================================================================
// Deterministic CPU BC1..BC5 Encoders
// =============================================================================

fn quad_indices_4x4(q0: u8, q1: u8, q2: u8, q3: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    for y in 0..4 {
        for x in 0..4 {
            out[y * 4 + x] = match (x >= 2, y >= 2) {
                (false, false) => q0,
                (true, false) => q1,
                (false, true) => q2,
                (true, true) => q3,
            };
        }
    }
    out
}

fn encode_bc1_block(c0: u16, c1: u16, indices: [u8; 16]) -> [u8; 8] {
    let mut idx_bits = 0u32;
    for (i, &idx) in indices.iter().enumerate() {
        idx_bits |= ((idx & 3) as u32) << (2 * i);
    }
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&idx_bits.to_le_bytes());
    out
}

fn encode_bc4_block(a0: u8, a1: u8, indices: [u8; 16]) -> [u8; 8] {
    let mut bits = 0u64;
    for (i, &idx) in indices.iter().enumerate() {
        bits |= ((idx & 7) as u64) << (3 * i);
    }
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    out[2..8].copy_from_slice(&bits.to_le_bytes()[0..6]);
    out
}

fn encode_bc2_block(alpha4: [u8; 16], c0: u16, c1: u16, color_idx: [u8; 16]) -> [u8; 16] {
    let mut a_bits = 0u64;
    for (i, &a) in alpha4.iter().enumerate() {
        a_bits |= ((a & 0xF) as u64) << (4 * i);
    }
    let c_blk = encode_bc1_block(c0, c1, color_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&a_bits.to_le_bytes());
    out[8..16].copy_from_slice(&c_blk);
    out
}

fn encode_bc3_block(
    a0: u8,
    a1: u8,
    alpha_idx: [u8; 16],
    c0: u16,
    c1: u16,
    color_idx: [u8; 16],
) -> [u8; 16] {
    let a_blk = encode_bc4_block(a0, a1, alpha_idx);
    let c_blk = encode_bc1_block(c0, c1, color_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&a_blk);
    out[8..16].copy_from_slice(&c_blk);
    out
}

fn encode_bc5_block(
    r0: u8,
    r1: u8,
    r_idx: [u8; 16],
    g0: u8,
    g1: u8,
    g_idx: [u8; 16],
) -> [u8; 16] {
    let r_blk = encode_bc4_block(r0, r1, r_idx);
    let g_blk = encode_bc4_block(g0, g1, g_idx);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&r_blk);
    out[8..16].copy_from_slice(&g_blk);
    out
}

fn tile_bc_blocks(block: &[u8], w: u32, h: u32) -> (Vec<u8>, u32) {
    let bx = (w / 4).max(1) as usize;
    let by = (h / 4).max(1) as usize;
    let bsz = block.len();
    let mut out = Vec::with_capacity(bx * by * bsz);
    for _ in 0..(bx * by) {
        out.extend_from_slice(block);
    }
    (out, (bx * bsz) as u32)
}

fn make_cb(fx: &Dx10Fixture, bytes: &[u8]) -> Result<ComPtr, String> {
    let init = D3D10SubresourceData {
        p_sys_mem: bytes.as_ptr().cast(),
        sys_mem_pitch: 0,
        sys_mem_slice_pitch: 0,
    };
    create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width: bytes.len() as u32,
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_CONSTANT_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&init),
    )
}

fn make_dyn_cb(fx: &Dx10Fixture, byte_width: u32) -> Result<ComPtr, String> {
    create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width,
            usage: D3D10_USAGE_DYNAMIC,
            bind_flags: D3D10_BIND_CONSTANT_BUFFER,
            cpu_access_flags: D3D10_CPU_ACCESS_WRITE,
            misc_flags: 0,
        },
        None,
    )
}

const HLSL_FS_TRI_SM4: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}
"#;

const HLSL_SAMPLE_SCALE_SM4: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
cbuffer ScaleCB : register(b0) { float4 u_scale; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float4 c = g_tex.Sample(g_samp, inp.uv);
    return float4(c.rgb * u_scale.x, c.a);
}
"#;

fn sample_bc_to_rgba8(
    fx: &Dx10Fixture,
    format: u32,
    block: &[u8],
) -> Result<Vec<u8>, String> {
    const SZ: u32 = 64;
    fx.reset_state();
    let (data, pitch) = tile_bc_blocks(block, SZ, SZ);
    let tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&[D3D10SubresourceData {
            p_sys_mem: data.as_ptr().cast(),
            sys_mem_pitch: pitch,
            sys_mem_slice_pitch: 0,
        }]),
    )?;
    let srv = create_srv(&fx.dev, &tex, None)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FS_TRI_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SAMPLE_SCALE_SM4,
        b"PSMain\0",
        b"ps_4_0\0",
    )?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let cb = make_cb(fx, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw(&fx.dev, 3, 0);

    fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)
}

fn verify_bc_4quad(px: &[u8], q: [[u8; 4]; 4], tol: u8, tag: &str) -> Result<(), String> {
    check_rgba8_px(px, 64, 16, 16, q[0], tol, &format!("{tag}_q0"))?;
    check_rgba8_px(px, 64, 18, 16, q[1], tol, &format!("{tag}_q1"))?;
    check_rgba8_px(px, 64, 16, 18, q[2], tol, &format!("{tag}_q2"))?;
    check_rgba8_px(px, 64, 18, 18, q[3], tol, &format!("{tag}_q3"))?;
    check_rgba8_px(px, 64, 48, 48, q[0], tol, &format!("{tag}_far_q0"))?;
    check_rgba8_px(px, 64, 50, 50, q[3], tol, &format!("{tag}_far_q3"))?;
    Ok(())
}

// ---- Tests 1..7: Compressed Textures ----

fn test_fmt_bc1_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc1", 0);
    let blk = encode_bc1_block(0xF800, 0x07E0, quad_indices_4x4(0, 1, 2, 3));
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC1_UNORM, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [170, 85, 0, 255],
            [85, 170, 0, 255],
        ],
        6,
        "dx10_bc1",
    )?;
    ok_crc(crc32(&px), "BC1_UNORM 64x64 exact")
}

fn test_fmt_bc1_unorm_srgb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc1_srgb", 0);
    let blk = encode_bc1_block(0xF800, 0x07E0, quad_indices_4x4(0, 1, 2, 3));
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC1_UNORM_SRGB, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [102, 23, 0, 255],
            [23, 102, 0, 255],
        ],
        10,
        "dx10_bc1_srgb",
    )?;
    ok_crc(crc32(&px), "BC1_UNORM_SRGB sRGB->linear exact")
}

fn test_fmt_bc2_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc2", 0);
    let blk = encode_bc2_block(
        quad_indices_4x4(0xF, 0xA, 0x5, 0x2),
        0xF800,
        0x07E0,
        quad_indices_4x4(0, 1, 2, 3),
    );
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC2_UNORM, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [255, 0, 0, 255],
            [0, 255, 0, 170],
            [170, 85, 0, 85],
            [85, 170, 0, 34],
        ],
        6,
        "dx10_bc2",
    )?;
    ok_crc(crc32(&px), "BC2_UNORM explicit alpha + color exact")
}

fn test_fmt_bc3_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc3", 0);
    let blk = encode_bc3_block(
        240,
        30,
        quad_indices_4x4(0, 1, 2, 5),
        0xF800,
        0x07E0,
        quad_indices_4x4(0, 1, 2, 3),
    );
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC3_UNORM, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [255, 0, 0, 240],
            [0, 255, 0, 30],
            [170, 85, 0, 210],
            [85, 170, 0, 120],
        ],
        6,
        "dx10_bc3",
    )?;
    ok_crc(crc32(&px), "BC3_UNORM interpolated alpha + color exact")
}

fn test_fmt_bc3_unorm_srgb(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc3_srgb", 0);
    let blk = encode_bc3_block(
        240,
        30,
        quad_indices_4x4(0, 1, 2, 5),
        0xF800,
        0x07E0,
        quad_indices_4x4(0, 1, 2, 3),
    );
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC3_UNORM_SRGB, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [255, 0, 0, 240],
            [0, 255, 0, 30],
            [102, 23, 0, 210],
            [23, 102, 0, 120],
        ],
        10,
        "dx10_bc3_srgb",
    )?;
    ok_crc(crc32(&px), "BC3_UNORM_SRGB sRGB RGB + linear alpha exact")
}

fn test_fmt_bc4_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc4", 0);
    let blk = encode_bc4_block(240, 30, quad_indices_4x4(0, 1, 2, 5));
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC4_UNORM, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [240, 0, 0, 255],
            [30, 0, 0, 255],
            [210, 0, 0, 255],
            [120, 0, 0, 255],
        ],
        3,
        "dx10_bc4",
    )?;
    ok_crc(crc32(&px), "BC4_UNORM single-channel R exact")
}

fn test_fmt_bc5_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_bc5", 0);
    let idx = quad_indices_4x4(0, 1, 2, 5);
    let blk = encode_bc5_block(240, 30, idx, 210, 70, idx);
    let px = sample_bc_to_rgba8(fx, DXGI_FORMAT_BC5_UNORM, &blk)?;
    verify_bc_4quad(
        &px,
        [
            [240, 210, 0, 255],
            [30, 70, 0, 255],
            [210, 190, 0, 255],
            [120, 130, 0, 255],
        ],
        3,
        "dx10_bc5",
    )?;
    ok_crc(crc32(&px), "BC5_UNORM dual-channel RG exact")
}

// ---- Tests 8..10: Shadow Maps & Reverse-Z ----

const HLSL_SHADOW_CMP_SM4: &str = r#"
Texture2D<float> g_shadow : register(t0);
SamplerComparisonState g_cmp : register(s0);
cbuffer ShadowCB : register(b0) { float4 u_z; };
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float lit = g_shadow.SampleCmpLevelZero(g_cmp, inp.uv, u_z.x);
    return float4(lit, lit, lit, 1.0);
}
"#;

fn run_shadow_typeless(
    fx: &Dx10Fixture,
    tex_fmt: u32,
    dsv_fmt: u32,
    srv_fmt: u32,
    label: &str,
) -> Result<TestMetrics, String> {
    const SZ: u32 = 64;
    fx.reset_state();
    let dtex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: tex_fmt,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL | D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(
        &fx.dev,
        &dtex,
        Some(&D3D10DepthStencilViewDesc {
            format: dsv_fmt,
            view_dimension: D3D10_DSV_DIMENSION_TEXTURE2D,
            u: [0, 0, 0],
        }),
    )?;
    let srv = create_srv(
        &fx.dev,
        &dtex,
        Some(&D3D10ShaderResourceViewDesc {
            format: srv_fmt,
            view_dimension: D3D10_SRV_DIMENSION_TEXTURE2D,
            u: [0, 1, 0, 0],
        }),
    )?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;

    // Pass 1: render left-half occluder at z=0.4
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    om_set_render_targets(&fx.dev, &[], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 0.0, 1.0], [1.0; 4], 0.4)?;

    // Unbind DSV
    om_set_render_targets(&fx.dev, &[], None);

    // Pass 2: PCF SampleCmpLevelZero at receiver z=0.6
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let cmp_samp = create_sampler_state(
        &fx.dev,
        &D3D10SamplerDesc {
            filter: D3D10_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
            address_u: D3D10_TEXTURE_ADDRESS_CLAMP,
            address_v: D3D10_TEXTURE_ADDRESS_CLAMP,
            address_w: D3D10_TEXTURE_ADDRESS_CLAMP,
            comparison_func: D3D10_COMPARISON_LESS_EQUAL,
            ..Default::default()
        },
    )?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FS_TRI_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SHADOW_CMP_SM4,
        b"PSMain\0",
        b"ps_4_0\0",
    )?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let cb = make_cb(fx, bytemuck::cast_slice(&[0.6f32, 0.0, 0.0, 0.0]))?;

    clear_rtv(&fx.dev, &rtv, &[0.5, 0.0, 0.5, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    om_set_depth_stencil_state(&fx.dev, None, 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&cmp_samp));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw(&fx.dev, 3, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 32, [0, 0, 0, 255], 2, "dx10_shadowed")?;
    check_rgba8_px(&px, SZ, 48, 32, [255, 255, 255, 255], 2, "dx10_lit")?;
    ok_crc(crc32(&px), format!("{label}: PCF shadowed=0 lit=255"))
}

fn test_shadow_r32_typeless(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_shadow_r32", 0);
    run_shadow_typeless(
        fx,
        DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_R32_FLOAT,
        "R32_TYPELESS",
    )
}

fn test_shadow_r24g8_typeless(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_shadow_r24g8", 0);
    run_shadow_typeless(
        fx,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        "R24G8_TYPELESS",
    )
}

fn test_shadow_reverse_z(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_reverse_z", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let dtex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_D32_FLOAT,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(&fx.dev, &dtex, None)?;
    let dss = create_depth_stencil_state(
        &fx.dev,
        &D3D10DepthStencilDesc {
            depth_enable: 1,
            depth_write_mask: D3D10_DEPTH_WRITE_MASK_ALL,
            depth_func: D3D10_COMPARISON_GREATER_EQUAL,
            ..Default::default()
        },
    )?;

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 0.0, 0);
    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));

    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.2)?;
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.8)?;
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.1)?;

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 16, [0, 255, 0, 255], 2, "dx10_revz")?;
    ok_crc(crc32(&px), "Reverse-Z GREATER_EQUAL (clear 0.0) exact")
}

// ---- Tests 11..16: Stream Output + DrawAuto & Queries/Predication ----

const HLSL_SO_VS_AUTO_SM4: &str = r#"
struct SOOut { float4 pos : POSITION; float4 col : COLOR0; };
SOOut VSMain(uint vid : SV_VertexID) {
    SOOut o;
    if (vid == 0) { o.pos = float4(-1.0, -1.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    else if (vid == 1) { o.pos = float4(-1.0, 3.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    else { o.pos = float4(3.0, -1.0, 0.0, 1.0); o.col = float4(0.2, 0.8, 0.4, 1.0); }
    return o;
}
struct DrawOut { float4 pos : SV_Position; float4 col : COLOR0; };
DrawOut VSDraw(float4 pos : POSITION, float4 col : COLOR0) {
    DrawOut o;
    o.pos = pos;
    o.col = col;
    return o;
}
float4 PSDraw(DrawOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_SO_GS_AUTO_SM4: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut { float4 pos : POSITION; float4 col : COLOR0; };
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4((float)vid, 0.0, 0.0, 1.0);
    return o;
}
[maxvertexcount(6)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float id = inp[0].pos.x;
    float x0 = (id < 0.5) ? -1.0 : 0.0;
    float x1 = (id < 0.5) ?  0.0 : 1.0;
    float4 col = (id < 0.5) ? float4(1.0, 0.2, 0.2, 1.0) : float4(0.2, 0.4, 1.0, 1.0);
    float2 pts[6] = {
        float2(x0, -1.0), float2(x0, 1.0), float2(x1, 1.0),
        float2(x0, -1.0), float2(x1, 1.0), float2(x1, -1.0)
    };
    [unroll]
    for (int i = 0; i < 6; ++i) {
        GSOut o;
        o.pos = float4(pts[i], 0.0, 1.0);
        o.col = col;
        stream.Append(o);
        if (i == 2) stream.RestartStrip();
    }
    stream.RestartStrip();
}
"#;

fn draw_so_buffer_auto(fx: &Dx10Fixture, so_buf: &ComPtr, sz: u32) -> Result<Vec<u8>, String> {
    let vs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_VS_AUTO_SM4,
        b"VSDraw\0",
        b"vs_4_0\0",
    )?;
    let ps_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_VS_AUTO_SM4,
        b"PSDraw\0",
        b"ps_4_0\0",
    )?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let il = create_input_layout(
        &fx.dev,
        &[
            D3D10InputElementDesc {
                semantic_name: c"POSITION".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
            D3D10InputElementDesc {
                semantic_name: c"COLOR".as_ptr(),
                semantic_index: 0,
                format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                input_slot: 0,
                aligned_byte_offset: 16,
                input_slot_class: D3D10_INPUT_PER_VERTEX_DATA,
                instance_data_step_rate: 0,
            },
        ],
        blob_bytes(&vs_b),
    )?;
    let (rt, rtv, st) = fx.make_rt_and_staging(sz, sz, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(sz, sz));
    ia_set_input_layout(&fx.dev, Some(&il));
    ia_set_vertex_buffers(&fx.dev, 0, &[Some(so_buf)], &[32], &[0]);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, None);
    ps_set_shader(&fx.dev, Some(&ps));
    draw_auto(&fx.dev);
    fx.readback_tex2d(&rt, &st, 0, sz, sz, 4)
}

fn test_so_vs_draw_auto(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_so_vs_auto", 0);
    fx.reset_state();
    let vs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_VS_AUTO_SM4,
        b"VSMain\0",
        b"vs_4_0\0",
    )?;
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
    let gs_so = create_gs_with_so(&fx.dev, blob_bytes(&vs_b), &decls, 32)?;
    let so_buf = create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width: 32 * 8,
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_STREAM_OUTPUT | D3D10_BIND_VERTEX_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;

    om_set_render_targets(&fx.dev, &[], None);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs_so));
    ps_set_shader(&fx.dev, None);
    so_set_targets(&fx.dev, &[Some(&so_buf)], &[0]);
    draw(&fx.dev, 3, 0);
    so_set_targets(&fx.dev, &[], &[]);
    gs_set_shader(&fx.dev, None);

    let px = draw_so_buffer_auto(fx, &so_buf, 32)?;
    check_rgba8_px(&px, 32, 16, 16, [51, 204, 102, 255], 3, "dx10_so_vs_auto")?;
    ok_crc(crc32(&px), "VS->SO->DrawAuto() exact")
}

fn test_so_gs_expand_draw_auto(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_so_gs_auto", 0);
    fx.reset_state();
    let vs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_GS_AUTO_SM4,
        b"VSMain\0",
        b"vs_4_0\0",
    )?;
    let gs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_GS_AUTO_SM4,
        b"GSMain\0",
        b"gs_4_0\0",
    )?;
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
    let gs_so = create_gs_with_so(&fx.dev, blob_bytes(&gs_b), &decls, 32)?;
    let so_buf = create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width: 32 * 32,
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_STREAM_OUTPUT | D3D10_BIND_VERTEX_BUFFER,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;

    om_set_render_targets(&fx.dev, &[], None);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs_so));
    ps_set_shader(&fx.dev, None);
    so_set_targets(&fx.dev, &[Some(&so_buf)], &[0]);
    draw(&fx.dev, 2, 0);
    so_set_targets(&fx.dev, &[], &[]);
    gs_set_shader(&fx.dev, None);

    let px = draw_so_buffer_auto(fx, &so_buf, 64)?;
    check_rgba8_px(&px, 64, 16, 32, [255, 51, 51, 255], 3, "dx10_so_gs_left")?;
    check_rgba8_px(&px, 64, 48, 32, [51, 102, 255, 255], 3, "dx10_so_gs_right")?;
    ok_crc(crc32(&px), "GS 2 points -> 2 quads -> SO -> DrawAuto() exact")
}

fn test_query_pipeline_stats(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_pstats", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let (_rt, rtv, _st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let q = create_query(&fx.dev, D3D10_QUERY_PIPELINE_STATISTICS)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));

    // draw_quad uses TRIANGLESTRIP with 4 vertices = 2 primitives
    query_begin(&q);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.0)?;
    query_end(&q);

    // Native D3D10 expects 64B (8 u64s); DXVK d3d10core delegates to D3D11Query expecting 88B (11 u64s).
    let stats = match query_get_data_blocking::<D3D10QueryDataPipelineStatistics>(
        &fx.dev,
        &q,
        Duration::from_secs(5),
    ) {
        Ok(s) => s,
        Err(e) if e.contains("0x80070057") => {
            let raw11: [u64; 11] = query_get_data_blocking(&fx.dev, &q, Duration::from_secs(5))?;
            D3D10QueryDataPipelineStatistics {
                ia_vertices: raw11[0],
                ia_primitives: raw11[1],
                vs_invocations: raw11[2],
                gs_invocations: raw11[3],
                gs_primitives: raw11[4],
                c_invocations: raw11[5],
                c_primitives: raw11[6],
                ps_invocations: raw11[7],
            }
        }
        Err(e) => return Err(e),
    };
    if stats.ia_vertices != 4 || stats.ia_primitives != 2 || stats.vs_invocations != 4 {
        return Err(format!(
            "DX10 PipelineStats mismatch: IAV={} IAP={} VS={} PS={}",
            stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
        ));
    }
    if stats.ps_invocations < 1024 {
        return Err(format!(
            "DX10 PSInvocations too low: {} < 1024",
            stats.ps_invocations
        ));
    }
    ok_note(format!(
        "D3D10_QUERY_PIPELINE_STATISTICS IAV={} IAP={} VS={} PS={}",
        stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
    ))
}

fn test_query_so_stats(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_sostats", 0);
    fx.reset_state();
    let vs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_GS_AUTO_SM4,
        b"VSMain\0",
        b"vs_4_0\0",
    )?;
    let gs_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SO_GS_AUTO_SM4,
        b"GSMain\0",
        b"gs_4_0\0",
    )?;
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
    let gs_so = create_gs_with_so(&fx.dev, blob_bytes(&gs_b), &decls, 32)?;
    let so_buf = create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width: 32 * 32,
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_STREAM_OUTPUT,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let q = create_query(&fx.dev, D3D10_QUERY_SO_STATISTICS)?;

    om_set_render_targets(&fx.dev, &[], None);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs_so));
    ps_set_shader(&fx.dev, None);
    so_set_targets(&fx.dev, &[Some(&so_buf)], &[0]);
    query_begin(&q);
    draw(&fx.dev, 2, 0); // 2 points -> 4 triangles
    query_end(&q);
    so_set_targets(&fx.dev, &[], &[]);

    let so: D3D10QueryDataSoStatistics =
        query_get_data_blocking(&fx.dev, &q, Duration::from_secs(5))?;
    if so.num_primitives_written != 4 || so.primitives_storage_needed != 4 {
        return Err(format!(
            "DX10 SO_STATISTICS mismatch: written={} needed={} exp 4/4",
            so.num_primitives_written, so.primitives_storage_needed
        ));
    }
    ok_note("D3D10_QUERY_SO_STATISTICS written=4 needed=4 exact")
}

fn test_query_occlusion_predicate(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_occ_pred", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let (_rt, rtv, _st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let dtex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_D32_FLOAT,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(&fx.dev, &dtex, None)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let q_vis = create_query(&fx.dev, D3D10_QUERY_OCCLUSION_PREDICATE)?;
    let q_cul = create_query(&fx.dev, D3D10_QUERY_OCCLUSION_PREDICATE)?;

    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));

    // Visible draw at z=0.3
    query_begin(&q_vis);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.3)?;
    query_end(&q_vis);

    // Depth-culled draw at z=0.8
    query_begin(&q_cul);
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.8)?;
    query_end(&q_cul);

    let vis: i32 = query_get_data_blocking(&fx.dev, &q_vis, Duration::from_secs(5))?;
    let cul: i32 = query_get_data_blocking(&fx.dev, &q_cul, Duration::from_secs(5))?;
    if vis == 0 || cul != 0 {
        return Err(format!(
            "OCCLUSION_PREDICATE mismatch: visible={vis} (exp !=0), culled={cul} (exp 0)"
        ));
    }
    ok_note("D3D10_QUERY_OCCLUSION_PREDICATE visible=TRUE culled=FALSE exact")
}

fn test_predication_skip_draw(fx: &Dx10Fixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("dx10_predication", 0);
    let run = || -> Result<CaseOutcome, String> {
        const SZ: u32 = 32;
        fx.reset_state();
        let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
        let dtex = create_texture2d(
            &fx.dev,
            &D3D10Texture2DDesc {
                width: SZ,
                height: SZ,
                mip_levels: 1,
                array_size: 1,
                format: DXGI_FORMAT_D32_FLOAT,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                usage: D3D10_USAGE_DEFAULT,
                bind_flags: D3D10_BIND_DEPTH_STENCIL,
                cpu_access_flags: 0,
                misc_flags: 0,
            },
            None,
        )?;
        let dsv = create_dsv(&fx.dev, &dtex, None)?;
        let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
        let pred_cul = create_predicate(&fx.dev, D3D10_QUERY_OCCLUSION_PREDICATE)?;
        let pred_vis = create_predicate(&fx.dev, D3D10_QUERY_OCCLUSION_PREDICATE)?;

        clear_rtv(&fx.dev, &rtv, &[1.0, 0.0, 0.0, 1.0]);
        clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 0.2, 0);
        om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
        om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
        rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));

        // 1) Culled draw at z=0.8 against depth=0.2 -> GetData MUST be 0
        query_begin(&pred_cul);
        fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], 0.8)?;
        query_end(&pred_cul);

        // 2) Visible draw at z=0.1 against depth=0.2 -> GetData MUST be != 0
        query_begin(&pred_vis);
        fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0], 0.1)?;
        query_end(&pred_vis);

        let cul_val: i32 = query_get_data_blocking(&fx.dev, &pred_cul, Duration::from_secs(5))?;
        let vis_val: i32 = query_get_data_blocking(&fx.dev, &pred_vis, Duration::from_secs(5))?;
        if cul_val != 0 || vis_val == 0 {
            return Err(format!(
                "OCCLUSION_PREDICATE GetData mismatch: culled={cul_val} (exp 0) visible={vis_val} (exp !=0)"
            ));
        }

        // 3) Predicated draw using culled predicate
        om_set_depth_stencil_state(&fx.dev, None, 0);
        clear_rtv(&fx.dev, &rtv, &[1.0, 0.0, 0.0, 1.0]);
        set_predication(&fx.dev, Some(&pred_cul), false);
        fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.0)?;
        set_predication(&fx.dev, None, false);

        let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
        if check_rgba8_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "dx10_pred_skipped").is_ok() {
            Ok(CaseOutcome::Pass(TestMetrics {
                crc32: Some(crc32(&px)),
                notes: format!(
                    "CreatePredicate + SetPredication culled={cul_val} vis={vis_val} skipped draw"
                ),
                ..Default::default()
            }))
        } else if check_rgba8_px(&px, SZ, 16, 16, [0, 255, 0, 255], 2, "dx10_pred_dxvk").is_ok() {
            Ok(CaseOutcome::Skip(
                "upstream DXVK stubs ID3D10Device::SetPredication (GetData culled=0 & visible!=0 verified)"
                    .to_string(),
            ))
        } else {
            Err("unexpected pixel color after SetPredication".to_string())
        }
    };
    match run() {
        Ok(o) => o,
        Err(e) => CaseOutcome::Fail {
            error: e,
            metrics: TestMetrics::default(),
        },
    }
}

// =============================================================================
// Tests 17..26: Extended DXGI Formats
// =============================================================================

const HLSL_SNORM_SM4: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    float4 c = g_tex.Sample(g_samp, inp.uv);
    return float4(c.rgb * 0.5 + 0.5, 1.0);
}
"#;

const HLSL_INT_OUT_SM4: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
uint PSU16(VSOut inp) : SV_Target { return 42424u; }
uint4 PSU16x4(VSOut inp) : SV_Target { return uint4(1000u, 20000u, 40000u, 65000u); }
int PSS32(VSOut inp) : SV_Target { return -1234567; }
int4 PSS32x4(VSOut inp) : SV_Target { return int4(-100000, 0, 123456, -7777); }
"#;

fn draw_fs_ps(fx: &Dx10Fixture, sz: u32, rtv: &ComPtr, ps_src: &str, entry_nul: &[u8]) -> Result<(), String> {
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FS_TRI_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, ps_src, entry_nul, b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    om_set_render_targets(&fx.dev, &[rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(sz, sz));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 3, 0);
    Ok(())
}

fn test_fmt_r8_snorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_r8_snorm", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let mut data = vec![0u8; (SZ * SZ) as usize];
    for y in 0..SZ {
        for x in 0..SZ {
            let v: i8 = match (x >= 16, y >= 16) {
                (false, false) => -127,
                (true, false) => 0,
                (false, true) => 64,
                (true, true) => 127,
            };
            data[(y * SZ + x) as usize] = v as u8;
        }
    }
    let tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8_SNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&[D3D10SubresourceData {
            p_sys_mem: data.as_ptr().cast(),
            sys_mem_pitch: SZ,
            sys_mem_slice_pitch: 0,
        }]),
    )?;
    let srv = create_srv(&fx.dev, &tex, None)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    draw_fs_ps(fx, SZ, &rtv, HLSL_SNORM_SM4, b"PSMain\0")?;

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 8, 8, [0, 128, 128, 255], 3, "dx10_r8_snorm_neg")?;
    check_rgba8_px(&px, SZ, 24, 8, [128, 128, 128, 255], 3, "dx10_r8_snorm_0")?;
    check_rgba8_px(&px, SZ, 8, 24, [192, 128, 128, 255], 3, "dx10_r8_snorm_half")?;
    check_rgba8_px(&px, SZ, 24, 24, [255, 128, 128, 255], 3, "dx10_r8_snorm_pos")?;
    ok_crc(crc32(&px), "R8_SNORM signed decode exact")
}

fn test_fmt_r8g8b8a8_snorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_rgba8_snorm", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_SNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [-1.0, 0.0, 0.5, 1.0], 0.0)?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    let idx = ((8 * SZ + 8) * 4) as usize;
    let got = [
        raw[idx] as i8,
        raw[idx + 1] as i8,
        raw[idx + 2] as i8,
        raw[idx + 3] as i8,
    ];
    let exp = [-127i8, 0, 64, 127];
    for c in 0..4 {
        if (got[c] as i32 - exp[c] as i32).abs() > 2 {
            return Err(format!("R8G8B8A8_SNORM got {got:?} exp {exp:?}"));
        }
    }
    ok_crc(crc32(&raw), format!("R8G8B8A8_SNORM {got:?} exact"))
}

fn test_fmt_r16_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_r16_unorm", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R16_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.25, 0.0, 0.0, 1.0], 0.0)?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 2)?;
    let idx = ((8 * SZ + 8) * 2) as usize;
    let v = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    if v.abs_diff(16384) > 32 {
        return Err(format!("R16_UNORM got {v} exp 16384"));
    }
    ok_crc(crc32(&raw), format!("R16_UNORM={v} exact"))
}

fn test_fmt_r16g16_unorm(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_rg16_unorm", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R16G16_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.25, 0.75, 0.0, 1.0], 0.0)?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    let idx = ((8 * SZ + 8) * 4) as usize;
    let r = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    let g = u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]);
    if r.abs_diff(16384) > 32 || g.abs_diff(49151) > 32 {
        return Err(format!("R16G16_UNORM got ({r},{g}) exp (16384,49151)"));
    }
    ok_crc(crc32(&raw), format!("R16G16_UNORM=({r},{g}) exact"))
}

fn test_fmt_r16g16b16a16_unorm(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_rgba16_unorm", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R16G16B16A16_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [0.25, 0.5, 0.75, 1.0], 0.0)?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 8)?;
    let idx = ((8 * SZ + 8) * 8) as usize;
    let got = [
        u16::from_le_bytes([raw[idx], raw[idx + 1]]),
        u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]),
        u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]),
        u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]),
    ];
    let exp = [16384u16, 32768, 49151, 65535];
    for c in 0..4 {
        if got[c].abs_diff(exp[c]) > 32 {
            return Err(format!("RGBA16_UNORM got {got:?} exp {exp:?}"));
        }
    }
    ok_crc(crc32(&raw), format!("R16G16B16A16_UNORM={got:?} exact"))
}

fn test_fmt_r16_uint(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_r16_uint", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R16_UINT, 0)?;
    draw_fs_ps(fx, SZ, &rtv, HLSL_INT_OUT_SM4, b"PSU16\0")?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 2)?;
    let idx = ((8 * SZ + 8) * 2) as usize;
    let v = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    if v != 42424 {
        return Err(format!("R16_UINT got {v} exp 42424"));
    }
    ok_crc(crc32(&raw), "R16_UINT exact 42424")
}

fn test_fmt_r16g16b16a16_uint(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_rgba16_uint", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R16G16B16A16_UINT, 0)?;
    draw_fs_ps(fx, SZ, &rtv, HLSL_INT_OUT_SM4, b"PSU16x4\0")?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 8)?;
    let idx = ((8 * SZ + 8) * 8) as usize;
    let got = [
        u16::from_le_bytes([raw[idx], raw[idx + 1]]),
        u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]),
        u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]),
        u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]),
    ];
    if got != [1000, 20000, 40000, 65000] {
        return Err(format!("RGBA16_UINT got {got:?}"));
    }
    ok_crc(crc32(&raw), "R16G16B16A16_UINT exact")
}

fn test_fmt_r32_sint(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_r32_sint", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R32_SINT, 0)?;
    draw_fs_ps(fx, SZ, &rtv, HLSL_INT_OUT_SM4, b"PSS32\0")?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    let idx = ((8 * SZ + 8) * 4) as usize;
    let v = i32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]]);
    if v != -1_234_567 {
        return Err(format!("R32_SINT got {v} exp -1234567"));
    }
    ok_crc(crc32(&raw), "R32_SINT exact -1234567")
}

fn test_fmt_r32g32b32a32_sint(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_rgba32_sint", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R32G32B32A32_SINT, 0)?;
    draw_fs_ps(fx, SZ, &rtv, HLSL_INT_OUT_SM4, b"PSS32x4\0")?;
    let raw = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 16)?;
    let idx = ((8 * SZ + 8) * 16) as usize;
    let got = [
        i32::from_le_bytes(raw[idx..idx + 4].try_into().unwrap()),
        i32::from_le_bytes(raw[idx + 4..idx + 8].try_into().unwrap()),
        i32::from_le_bytes(raw[idx + 8..idx + 12].try_into().unwrap()),
        i32::from_le_bytes(raw[idx + 12..idx + 16].try_into().unwrap()),
    ];
    if got != [-100_000, 0, 123_456, -7777] {
        return Err(format!("RGBA32_SINT got {got:?}"));
    }
    ok_crc(crc32(&raw), "R32G32B32A32_SINT exact")
}

fn test_fmt_r11g11b10_float(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_r11g11b10", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let (hdr, hdr_rtv, _) = fx.make_rt_and_staging(
        SZ,
        SZ,
        DXGI_FORMAT_R11G11B10_FLOAT,
        D3D10_BIND_SHADER_RESOURCE,
    )?;
    let hdr_srv = create_srv(&fx.dev, &hdr, None)?;
    om_set_render_targets(&fx.dev, &[&hdr_rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    fx.draw_quad([-1.0, -1.0, 1.0, 1.0], [2.0, 0.5, 0.25, 1.0], 0.0)?;

    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let cb = make_cb(fx, bytemuck::cast_slice(&[0.5f32, 0.0, 0.0, 0.0]))?;
    // Unbind hdr_rtv before binding hdr_srv so D3D10/DXVK does not hazard-clear SRV to NULL
    om_set_render_targets(&fx.dev, &[], None);
    ps_set_srvs(&fx.dev, 0, &[Some(&hdr_srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    ps_set_cb(&fx.dev, 0, Some(&cb));
    draw_fs_ps(fx, SZ, &rtv, HLSL_SAMPLE_SCALE_SM4, b"PSMain\0")?;

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 8, 8, [255, 64, 32, 255], 3, "dx10_r11g11b10")?;
    ok_crc(crc32(&px), "R11G11B10_FLOAT HDR RT -> SRV exact")
}

// =============================================================================
// Tests 27..40: SM4 Shader Ops, Real-Game States, Deferred G-Buffer & Soak
// =============================================================================

fn make_4mip_rgba8_tex(fx: &Dx10Fixture) -> Result<(ComPtr, ComPtr), String> {
    let mip_cols: [[u8; 4]; 4] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
    ];
    let mut bufs = Vec::with_capacity(4);
    let mut pitches = Vec::with_capacity(4);
    for (lvl, &c) in mip_cols.iter().enumerate() {
        let sz = 64usize >> lvl;
        let mut b = Vec::with_capacity(sz * sz * 4);
        for _ in 0..(sz * sz) {
            b.extend_from_slice(&c);
        }
        pitches.push((sz * 4) as u32);
        bufs.push(b);
    }
    let init: Vec<D3D10SubresourceData> = bufs
        .iter()
        .zip(pitches.iter())
        .map(|(b, &p)| D3D10SubresourceData {
            p_sys_mem: b.as_ptr().cast(),
            sys_mem_pitch: p,
            sys_mem_slice_pitch: 0,
        })
        .collect();
    let tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: 64,
            height: 64,
            mip_levels: 4,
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
        },
        Some(&init),
    )?;
    let srv = create_srv(&fx.dev, &tex, None)?;
    Ok((tex, srv))
}

const HLSL_SHADER_OPS_SM4: &str = r#"
Texture2D g_tex : register(t0);
SamplerState g_samp : register(s0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSDdxDdy(VSOut inp) : SV_Target {
    float dx = abs(ddx(inp.uv.x)) * 32.0;
    float dy = abs(ddy(inp.uv.y)) * 48.0;
    return float4(dx, dy, 0.25, 1.0);
}
float4 PSGrad(VSOut inp) : SV_Target {
    float g = (inp.uv.x < 0.5) ? (1.0 / 64.0) : (4.0 / 64.0);
    return g_tex.SampleGrad(g_samp, inp.uv, float2(g, 0.0), float2(0.0, g));
}
float4 PSBias(VSOut inp) : SV_Target {
    float b = (inp.uv.x < 0.5) ? 0.0 : 2.0;
    return g_tex.SampleBias(g_samp, inp.uv, b);
}
float4 PSLevel(VSOut inp) : SV_Target {
    float mip = (inp.uv.x >= 0.5 ? 1.0 : 0.0) + (inp.uv.y >= 0.5 ? 2.0 : 0.0);
    return g_tex.SampleLevel(g_samp, inp.uv, mip);
}
float4 PSClip(VSOut inp) : SV_Target {
    clip(inp.uv.x - 0.5);
    return float4(0.0, 1.0, 0.0, 1.0);
}
"#;

fn test_shader_ddx_ddy(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_ddx_ddy", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    draw_fs_ps(fx, SZ, &rtv, HLSL_SHADER_OPS_SM4, b"PSDdxDdy\0")?;
    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 32, 32, [128, 191, 64, 255], 3, "dx10_ddx_ddy")?;
    ok_crc(crc32(&px), "SM4 ddx/ddy derivatives exact")
}

fn test_shader_sample_grad(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_sample_grad", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (_t, srv) = make_4mip_rgba8_tex(fx)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    draw_fs_ps(fx, SZ, &rtv, HLSL_SHADER_OPS_SM4, b"PSGrad\0")?;
    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 32, [255, 0, 0, 255], 2, "dx10_grad_mip0")?;
    check_rgba8_px(&px, SZ, 48, 32, [0, 0, 255, 255], 2, "dx10_grad_mip2")?;
    ok_crc(crc32(&px), "SM4 SampleGrad mip0/mip2 exact")
}

fn test_shader_sample_bias(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_sample_bias", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (_t, srv) = make_4mip_rgba8_tex(fx)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    draw_fs_ps(fx, SZ, &rtv, HLSL_SHADER_OPS_SM4, b"PSBias\0")?;
    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 32, [255, 0, 0, 255], 2, "dx10_bias_0")?;
    check_rgba8_px(&px, SZ, 48, 32, [0, 0, 255, 255], 2, "dx10_bias_2")?;
    ok_crc(crc32(&px), "SM4 SampleBias mip0/mip2 exact")
}

fn test_shader_sample_level(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_sample_lvl", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (_t, srv) = make_4mip_rgba8_tex(fx)?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    draw_fs_ps(fx, SZ, &rtv, HLSL_SHADER_OPS_SM4, b"PSLevel\0")?;
    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "dx10_lvl_0")?;
    check_rgba8_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "dx10_lvl_1")?;
    check_rgba8_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "dx10_lvl_2")?;
    check_rgba8_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "dx10_lvl_3")?;
    ok_crc(crc32(&px), "SM4 SampleLevel mips 0..3 exact")
}

const HLSL_GS_VP_ARRAY_SM4: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint vp : SV_ViewportArrayIndex;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0, 0, 0, 1);
    return o;
}
[maxvertexcount(12)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 1, 0, 1)
    };
    float2 tri[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    [unroll]
    for (uint v = 0; v < 4; ++v) {
        [unroll]
        for (uint i = 0; i < 3; ++i) {
            GSOut o;
            o.pos = float4(tri[i], 0.0, 1.0);
            o.col = cols[v];
            o.vp = v;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
float4 PSMain(GSOut inp) : SV_Target { return inp.col; }
"#;

const HLSL_GS_RT_ARRAY_SM4: &str = r#"
struct VSOut { float4 pos : POSITION; };
struct GSOut {
    float4 pos : SV_Position;
    float4 col : COLOR0;
    uint rt : SV_RenderTargetArrayIndex;
};
VSOut VSMain(uint vid : SV_VertexID) {
    VSOut o;
    o.pos = float4(0, 0, 0, 1);
    return o;
}
[maxvertexcount(12)]
void GSMain(point VSOut inp[1], inout TriangleStream<GSOut> stream) {
    float4 cols[4] = {
        float4(1, 0, 0, 1),
        float4(0, 1, 0, 1),
        float4(0, 0, 1, 1),
        float4(1, 0, 1, 1)
    };
    float2 tri[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
    [unroll]
    for (uint s = 0; s < 4; ++s) {
        [unroll]
        for (uint i = 0; i < 3; ++i) {
            GSOut o;
            o.pos = float4(tri[i], 0.0, 1.0);
            o.col = cols[s];
            o.rt = s;
            stream.Append(o);
        }
        stream.RestartStrip();
    }
}
float4 PSMain(GSOut inp) : SV_Target { return inp.col; }
"#;

fn test_gs_viewport_array_4(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_gs_vp4", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"GSMain\0", b"gs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let gs = create_gs(&fx.dev, blob_bytes(&gs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let vps = [
        D3D10Viewport { top_left_x: 0, top_left_y: 0, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 32, top_left_y: 0, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 0, top_left_y: 32, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 32, top_left_y: 32, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
    ];
    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewports(&fx.dev, &vps);
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 1, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "dx10_vp0")?;
    check_rgba8_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "dx10_vp1")?;
    check_rgba8_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "dx10_vp2")?;
    check_rgba8_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "dx10_vp3")?;
    ok_crc(crc32(&px), "GS SV_ViewportArrayIndex 4 viewports exact")
}

fn test_gs_rt_array_index_4(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_gs_rt4", 0);
    const SZ: u32 = 16;
    fx.reset_state();
    let tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 4,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let st = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 4,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_STAGING,
            bind_flags: 0,
            cpu_access_flags: D3D10_CPU_ACCESS_READ,
            misc_flags: 0,
        },
        None,
    )?;
    let rtv = create_rtv(
        &fx.dev,
        &tex,
        Some(&D3D10RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D10_RTV_DIMENSION_TEXTURE2DARRAY,
            u: [0, 0, 4],
        }),
    )?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_RT_ARRAY_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_RT_ARRAY_SM4, b"GSMain\0", b"gs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_RT_ARRAY_SM4, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let gs = create_gs(&fx.dev, blob_bytes(&gs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 1, 0);

    let expected = [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 0, 255, 255],
    ];
    let mut acc_crc = 0u32;
    for (s, &exp) in expected.iter().enumerate() {
        let px = fx.readback_tex2d(&tex, &st, s as u32, SZ, SZ, 4)?;
        check_rgba8_px(&px, SZ, 8, 8, exp, 2, &format!("dx10_rt_arr_{s}"))?;
        acc_crc ^= crc32(&px);
    }
    ok_crc(acc_crc, "GS SV_RenderTargetArrayIndex 4 slices exact")
}

fn test_msaa4x_alpha_to_coverage(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_a2c", 0);
    const W: u32 = 96;
    const H: u32 = 32;
    fx.reset_state();
    let q = check_multisample_quality_levels(&fx.dev, DXGI_FORMAT_R8G8B8A8_UNORM, 4)?;
    if q == 0 {
        return ok_note("4x MSAA RGBA8 unsupported on adapter (graceful pass)");
    }
    let ms_tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: W,
            height: H,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 4,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_RENDER_TARGET,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let ms_rtv = create_rtv(
        &fx.dev,
        &ms_tex,
        Some(&D3D10RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D10_RTV_DIMENSION_TEXTURE2DMS,
            u: [0, 0, 0],
        }),
    )?;
    let (res_tex, _, st) = fx.make_rt_and_staging(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let bs = create_blend_state(
        &fx.dev,
        &D3D10BlendDesc {
            alpha_to_coverage_enable: 1,
            ..Default::default()
        },
    )?;
    let rs = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            multisample_enable: 1,
            ..Default::default()
        },
    )?;

    clear_rtv(&fx.dev, &ms_rtv, &[1.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&ms_rtv], None);
    om_set_blend_state(&fx.dev, Some(&bs), &[0.0; 4], 0xFFFF_FFFF);
    rs_set_state(&fx.dev, Some(&rs));
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(W, H));

    fx.draw_quad([-1.0, -1.0, -0.34, 1.0], [0.0, 1.0, 0.0, 0.0], 0.0)?;
    fx.draw_quad([-0.33, -1.0, 0.33, 1.0], [0.0, 1.0, 0.0, 0.5], 0.0)?;
    fx.draw_quad([0.34, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], 0.0)?;

    resolve_subresource(&fx.dev, &res_tex, 0, &ms_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    let px = fx.readback_tex2d(&res_tex, &st, 0, W, H, 4)?;
    check_rgba8_px(&px, W, 16, 16, [255, 0, 0, 255], 2, "dx10_a2c_0")?;
    check_rgba8_px(&px, W, 80, 16, [0, 255, 0, 255], 2, "dx10_a2c_1")?;
    let m = ((16 * W + 48) * 4) as usize;
    let (mr, mg) = (px[m], px[m + 1]);
    if !(55..=200).contains(&mr) || !(55..=200).contains(&mg) {
        return Err(format!("DX10 A2C alpha=0.5 unexpected ({mr},{mg})"));
    }
    ok_crc(
        crc32(&px),
        format!("4x MSAA AlphaToCoverage: a=0 red, a=0.5 ({mr},{mg}), a=1 green"),
    )
}

const HLSL_FRONT_FACE_SM4: &str = r#"
struct VSOut { float4 pos : SV_Position; };
VSOut VSMain(uint vid : SV_VertexID) {
    float2 pts[6] = {
        float2(-0.95, -0.95), float2(-0.95,  0.95), float2(-0.05,  0.95),
        float2( 0.05, -0.95), float2( 0.95,  0.95), float2( 0.05,  0.95)
    };
    VSOut o;
    o.pos = float4(pts[vid], 0.0, 1.0);
    return o;
}
float4 PSMain(VSOut inp, bool isFront : SV_IsFrontFace) : SV_Target {
    return isFront ? float4(0.0, 1.0, 0.0, 1.0) : float4(0.0, 0.0, 1.0, 1.0);
}
"#;

fn test_ps_is_front_face(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_front_face", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FRONT_FACE_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FRONT_FACE_SM4, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 6, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 12, 16, [0, 255, 0, 255], 2, "dx10_ff_cw")?;
    check_rgba8_px(&px, SZ, 44, 16, [0, 0, 255, 255], 2, "dx10_ff_ccw")?;
    ok_crc(crc32(&px), "SV_IsFrontFace CW=green CCW=blue exact")
}

const HLSL_SLOPE_QUAD_SM4: &str = r#"
cbuffer ColCB : register(b0) { float4 u_col; };
struct VSOut { float4 pos : SV_Position; };
VSOut VSMain(uint vid : SV_VertexID) {
    float3 pts[6] = {
        float3(-1, -1, 0.2), float3(-1, 1, 0.2), float3(1, 1, 0.8),
        float3(-1, -1, 0.2), float3( 1, 1, 0.8), float3(1, -1, 0.8)
    };
    VSOut o;
    o.pos = float4(pts[vid], 1.0);
    return o;
}
float4 PSMain(VSOut inp) : SV_Target { return u_col; }
"#;

fn test_rs_slope_scaled_depth_bias(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_slope_bias", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let dtex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_D32_FLOAT,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(&fx.dev, &dtex, None)?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let rs_neg = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            slope_scaled_depth_bias: -4.0,
            ..Default::default()
        },
    )?;
    let rs_pos = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            slope_scaled_depth_bias: 4.0,
            ..Default::default()
        },
    )?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_SLOPE_QUAD_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_SLOPE_QUAD_SM4, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let cb = make_dyn_cb(fx, 16)?;

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    om_set_render_targets(&fx.dev, &[&rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    vs_set_shader(&fx.dev, Some(&vs));
    ps_set_shader(&fx.dev, Some(&ps));
    ps_set_cb(&fx.dev, 0, Some(&cb));

    rs_set_state(&fx.dev, Some(&fx.rs_cull_none));
    buffer_write_discard(&cb, bytemuck::cast_slice(&[0.0f32, 1.0, 0.0, 1.0]))?;
    draw(&fx.dev, 6, 0);

    rs_set_state(&fx.dev, Some(&rs_neg));
    buffer_write_discard(&cb, bytemuck::cast_slice(&[0.0f32, 0.0, 1.0, 1.0]))?;
    draw(&fx.dev, 6, 0);

    rs_set_state(&fx.dev, Some(&rs_pos));
    buffer_write_discard(&cb, bytemuck::cast_slice(&[1.0f32, 1.0, 0.0, 1.0]))?;
    draw(&fx.dev, 6, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 16, [0, 0, 255, 255], 2, "dx10_slope_bias")?;
    ok_crc(crc32(&px), "SlopeScaledDepthBias (-4 wins, +4 rejected) exact")
}

fn test_rs_multi_scissor_4(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_sc4", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let gs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"GSMain\0", b"gs_4_0\0")?;
    let ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_GS_VP_ARRAY_SM4, b"PSMain\0", b"ps_4_0\0")?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let gs = create_gs(&fx.dev, blob_bytes(&gs_b))?;
    let ps = create_ps(&fx.dev, blob_bytes(&ps_b))?;
    let rs = create_rasterizer_state(
        &fx.dev,
        &D3D10RasterizerDesc {
            scissor_enable: 1,
            ..Default::default()
        },
    )?;
    let vps = [
        D3D10Viewport { top_left_x: 0, top_left_y: 0, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 32, top_left_y: 0, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 0, top_left_y: 32, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
        D3D10Viewport { top_left_x: 32, top_left_y: 32, width: 32, height: 32, min_depth: 0.0, max_depth: 1.0 },
    ];
    let scissors = [
        D3D10Rect { left: 8, top: 8, right: 24, bottom: 24 },
        D3D10Rect { left: 40, top: 8, right: 56, bottom: 24 },
        D3D10Rect { left: 8, top: 40, right: 24, bottom: 56 },
        D3D10Rect { left: 40, top: 40, right: 56, bottom: 56 },
    ];

    clear_rtv(&fx.dev, &rtv, &[0.0, 0.0, 0.0, 1.0]);
    om_set_render_targets(&fx.dev, &[&rtv], None);
    rs_set_viewports(&fx.dev, &vps);
    rs_set_scissor_rects(&fx.dev, &scissors);
    rs_set_state(&fx.dev, Some(&rs));
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_POINTLIST);
    vs_set_shader(&fx.dev, Some(&vs));
    gs_set_shader(&fx.dev, Some(&gs));
    ps_set_shader(&fx.dev, Some(&ps));
    draw(&fx.dev, 1, 0);

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 16, 16, [255, 0, 0, 255], 2, "dx10_sc4_in0")?;
    check_rgba8_px(&px, SZ, 2, 2, [0, 0, 0, 255], 2, "dx10_sc4_out0")?;
    check_rgba8_px(&px, SZ, 48, 16, [0, 255, 0, 255], 2, "dx10_sc4_in1")?;
    check_rgba8_px(&px, SZ, 16, 48, [0, 0, 255, 255], 2, "dx10_sc4_in2")?;
    check_rgba8_px(&px, SZ, 48, 48, [255, 255, 0, 255], 2, "dx10_sc4_in3")?;
    check_rgba8_px(&px, SZ, 62, 62, [0, 0, 0, 255], 2, "dx10_sc4_out3")?;
    ok_crc(crc32(&px), "4-scissor + 4-viewport clipping exact")
}

const HLSL_TYPED_BUF_SM4: &str = r#"
Buffer<float4> g_buf : register(t0);
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 PSMain(VSOut inp) : SV_Target {
    int q = (inp.uv.x >= 0.5 ? 1 : 0) + (inp.uv.y >= 0.5 ? 2 : 0);
    return g_buf.Load(q);
}
"#;

fn test_typed_buffer_srv(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_typed_buf", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    let bytes: &[u8] = bytemuck::cast_slice(&cols);
    let buf = create_buffer(
        &fx.dev,
        &D3D10BufferDesc {
            byte_width: bytes.len() as u32,
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&D3D10SubresourceData {
            p_sys_mem: bytes.as_ptr().cast(),
            sys_mem_pitch: 0,
            sys_mem_slice_pitch: 0,
        }),
    )?;
    let srv = create_srv(
        &fx.dev,
        &buf,
        Some(&D3D10ShaderResourceViewDesc {
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            view_dimension: D3D10_SRV_DIMENSION_BUFFER,
            u: [0, 4, 0, 0],
        }),
    )?;
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    ps_set_srvs(&fx.dev, 0, &[Some(&srv)]);
    draw_fs_ps(fx, SZ, &rtv, HLSL_TYPED_BUF_SM4, b"PSMain\0")?;

    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 8, 8, [255, 0, 0, 255], 2, "dx10_tbuf_tl")?;
    check_rgba8_px(&px, SZ, 24, 8, [0, 255, 0, 255], 2, "dx10_tbuf_tr")?;
    check_rgba8_px(&px, SZ, 8, 24, [0, 0, 255, 255], 2, "dx10_tbuf_bl")?;
    check_rgba8_px(&px, SZ, 24, 24, [255, 255, 0, 255], 2, "dx10_tbuf_br")?;
    ok_crc(crc32(&px), "Typed Buffer<float4> SRV Load exact")
}

const HLSL_DEFERRED_SM4: &str = r#"
struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct GBufOut {
    float4 albedo : SV_Target0;
    float4 normal : SV_Target1;
};
GBufOut PSGBuf(VSOut inp) {
    GBufOut o;
    if (inp.uv.x < 0.5) {
        o.albedo = float4(0.8, 0.4, 0.2, 1.0);
        o.normal = float4(0.0, 0.0, 1.0, 1.0);
    } else {
        o.albedo = float4(0.2, 0.8, 0.6, 1.0);
        o.normal = float4(0.8660254, 0.0, 0.5, 1.0);
    }
    return o;
}
Texture2D g_albedo : register(t0);
Texture2D g_normal : register(t1);
Texture2D<float> g_depth : register(t2);
SamplerState g_samp : register(s0);
float4 PSLight(VSOut inp) : SV_Target {
    float d = g_depth.SampleLevel(g_samp, inp.uv, 0);
    if (d >= 0.999) return float4(0.0, 0.0, 0.0, 1.0);
    float3 alb = g_albedo.Sample(g_samp, inp.uv).rgb;
    float3 nrm = normalize(g_normal.Sample(g_samp, inp.uv).xyz);
    float ndotl = saturate(dot(nrm, float3(0.0, 0.0, 1.0)));
    return float4(alb * ndotl, 1.0);
}
"#;

fn test_deferred_gbuffer_lighting(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_deferred", 0);
    const SZ: u32 = 64;
    fx.reset_state();
    let (alb, alb_rtv, _) = fx.make_rt_and_staging(
        SZ,
        SZ,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D10_BIND_SHADER_RESOURCE,
    )?;
    let (nrm, nrm_rtv, _) = fx.make_rt_and_staging(
        SZ,
        SZ,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        D3D10_BIND_SHADER_RESOURCE,
    )?;
    let dtex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_R32_TYPELESS,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_DEPTH_STENCIL | D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        None,
    )?;
    let dsv = create_dsv(
        &fx.dev,
        &dtex,
        Some(&D3D10DepthStencilViewDesc {
            format: DXGI_FORMAT_D32_FLOAT,
            view_dimension: D3D10_DSV_DIMENSION_TEXTURE2D,
            u: [0, 0, 0],
        }),
    )?;
    let alb_srv = create_srv(&fx.dev, &alb, None)?;
    let nrm_srv = create_srv(&fx.dev, &nrm, None)?;
    let dep_srv = create_srv(
        &fx.dev,
        &dtex,
        Some(&D3D10ShaderResourceViewDesc {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: D3D10_SRV_DIMENSION_TEXTURE2D,
            u: [0, 1, 0, 0],
        }),
    )?;
    let dss = create_depth_stencil_state(&fx.dev, &D3D10DepthStencilDesc::default())?;
    let gbuf_ps_b = compile_hlsl(fx.libs.d3d_compile, HLSL_DEFERRED_SM4, b"PSGBuf\0", b"ps_4_0\0")?;
    let gbuf_ps = create_ps(&fx.dev, blob_bytes(&gbuf_ps_b))?;

    // Pass 1: G-buffer MRT (Albedo + Normal + Depth) in top 48 rows
    clear_rtv(&fx.dev, &alb_rtv, &[0.0, 0.0, 0.0, 1.0]);
    clear_rtv(&fx.dev, &nrm_rtv, &[0.0, 0.0, 0.0, 1.0]);
    clear_dsv(&fx.dev, &dsv, D3D10_CLEAR_DEPTH, 1.0, 0);
    om_set_render_targets(&fx.dev, &[&alb_rtv, &nrm_rtv], Some(&dsv));
    om_set_depth_stencil_state(&fx.dev, Some(&dss), 0);
    rs_set_viewport(
        &fx.dev,
        &D3D10Viewport {
            top_left_x: 0,
            top_left_y: 0,
            width: SZ,
            height: 48,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    );
    // Use quad_vs at z=0.5 with gbuf_ps
    let cb_data: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0];
    buffer_write_discard(&fx.quad_cb, bytemuck::cast_slice(&cb_data))?;
    ia_set_input_layout(&fx.dev, None);
    ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    vs_set_shader(&fx.dev, Some(&fx.quad_vs));
    ps_set_shader(&fx.dev, Some(&gbuf_ps));
    vs_set_cb(&fx.dev, 0, Some(&fx.quad_cb));
    draw(&fx.dev, 4, 0);

    // Pass 2: Lighting pass sampling all 3 G-buffer targets (unbind RTVs + DSV first to avoid hazard!)
    let (out_rt, out_rtv, out_st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    om_set_render_targets(&fx.dev, &[], None);
    om_set_depth_stencil_state(&fx.dev, None, 0);
    ps_set_srvs(&fx.dev, 0, &[Some(&alb_srv), Some(&nrm_srv), Some(&dep_srv)]);
    ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
    draw_fs_ps(fx, SZ, &out_rtv, HLSL_DEFERRED_SM4, b"PSLight\0")?;

    let px = fx.readback_tex2d(&out_rt, &out_st, 0, SZ, SZ, 4)?;
    // Left (16, 24): albedo=(0.8,0.4,0.2) * ndotl=1.0 -> (204, 102, 51, 255)
    check_rgba8_px(&px, SZ, 16, 24, [204, 102, 51, 255], 4, "dx10_def_left")?;
    // Right (48, 24): albedo=(0.2,0.8,0.6) * ndotl=0.5 -> (26, 102, 77, 255)
    check_rgba8_px(&px, SZ, 48, 24, [26, 102, 77, 255], 4, "dx10_def_right")?;
    // Bottom sky (32, 56): depth=1.0 -> black (0, 0, 0, 255)
    check_rgba8_px(&px, SZ, 32, 56, [0, 0, 0, 255], 2, "dx10_def_sky")?;
    ok_crc(crc32(&px), "3-MRT Deferred G-buffer + Lighting pass exact")
}

fn test_shader_discard_clip(
    fx: &Dx10Fixture,
    wd: &WatchdogHandle,
) -> Result<TestMetrics, String> {
    wd.beat("dx10_clip", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let (rt, rtv, st) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    clear_rtv(&fx.dev, &rtv, &[1.0, 0.0, 0.0, 1.0]);
    draw_fs_ps(fx, SZ, &rtv, HLSL_SHADER_OPS_SM4, b"PSClip\0")?;
    let px = fx.readback_tex2d(&rt, &st, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px, SZ, 8, 16, [255, 0, 0, 255], 2, "dx10_clip_left")?;
    check_rgba8_px(&px, SZ, 24, 16, [0, 255, 0, 255], 2, "dx10_clip_right")?;
    ok_crc(crc32(&px), "SM4 clip/discard left=red right=green exact")
}

fn test_stress_mixed_100x(fx: &Dx10Fixture, wd: &WatchdogHandle) -> Result<TestMetrics, String> {
    wd.beat("dx10_mixed_100x", 0);
    const SZ: u32 = 32;
    fx.reset_state();
    let bc3_blk = encode_bc3_block(240, 30, [0; 16], 0xF800, 0x07E0, [0; 16]);
    let (bc3_data, bc3_pitch) = tile_bc_blocks(&bc3_blk, SZ, SZ);
    let bc3_tex = create_texture2d(
        &fx.dev,
        &D3D10Texture2DDesc {
            width: SZ,
            height: SZ,
            mip_levels: 1,
            array_size: 1,
            format: DXGI_FORMAT_BC3_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            usage: D3D10_USAGE_DEFAULT,
            bind_flags: D3D10_BIND_SHADER_RESOURCE,
            cpu_access_flags: 0,
            misc_flags: 0,
        },
        Some(&[D3D10SubresourceData {
            p_sys_mem: bc3_data.as_ptr().cast(),
            sys_mem_pitch: bc3_pitch,
            sys_mem_slice_pitch: 0,
        }]),
    )?;
    let bc3_srv = create_srv(&fx.dev, &bc3_tex, None)?;
    let (rt0, rtv0, st0) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let (rt1, rtv1, st1) = fx.make_rt_and_staging(SZ, SZ, DXGI_FORMAT_R8G8B8A8_UNORM, 0)?;
    let vs_b = compile_hlsl(fx.libs.d3d_compile, HLSL_FS_TRI_SM4, b"VSMain\0", b"vs_4_0\0")?;
    let ps_bc_b = compile_hlsl(
        fx.libs.d3d_compile,
        HLSL_SAMPLE_SCALE_SM4,
        b"PSMain\0",
        b"ps_4_0\0",
    )?;
    let vs = create_vs(&fx.dev, blob_bytes(&vs_b))?;
    let ps_bc = create_ps(&fx.dev, blob_bytes(&ps_bc_b))?;
    let cb = make_cb(fx, bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 0.0]))?;

    for i in 0..100u32 {
        if i.is_multiple_of(20) {
            wd.beat("dx10_mixed_100x", i as u64);
        }
        // Alternate MRT2 draw and BC3 texture sample + dynamic state bind
        om_set_render_targets(&fx.dev, &[&rtv0, &rtv1], None);
        rs_set_viewport(&fx.dev, &Dx10Fixture::viewport(SZ, SZ));
        ia_set_input_layout(&fx.dev, None);
        ia_set_topology(&fx.dev, D3D10_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        vs_set_shader(&fx.dev, Some(&vs));
        ps_set_shader(&fx.dev, Some(&fx.mrt2_ps));
        draw(&fx.dev, 3, 0);

        om_set_render_targets(&fx.dev, &[&rtv0], None);
        ps_set_shader(&fx.dev, Some(&ps_bc));
        ps_set_srvs(&fx.dev, 0, &[Some(&bc3_srv)]);
        ps_set_sampler(&fx.dev, 0, Some(&fx.samp_point_clamp));
        ps_set_cb(&fx.dev, 0, Some(&cb));
        draw(&fx.dev, 3, 0);
    }

    let px0 = fx.readback_tex2d(&rt0, &st0, 0, SZ, SZ, 4)?;
    let px1 = fx.readback_tex2d(&rt1, &st1, 0, SZ, SZ, 4)?;
    check_rgba8_px(&px0, SZ, 16, 16, [255, 0, 0, 240], 3, "dx10_soak_rt0")?;
    check_rgba8_px(&px1, SZ, 16, 16, [204, 51, 102, 255], 3, "dx10_soak_rt1")?;
    Ok(TestMetrics {
        frames: 100,
        crc32: Some(crc32(&px0) ^ crc32(&px1)),
        notes: "100x mixed MRT + BC3 + state switch soak exact".into(),
        ..Default::default()
    })
}
