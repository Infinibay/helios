//! DX12 Wave 2: AAA Game-Engine & Modern D3D12 Coverage (73 tests).
//!
//! 1. Compressed Textures (`BC1`..`BC7`, sRGB, mipchain, sub-rect copy) — 12 tests.
//! 2. Typeless Depth-as-SRV Shadow Maps, Read-Only DSV+SRV & Reverse-Z — 4 tests.
//! 3. Tessellation (HS+DS Tri/Quad), Geometry Shader Point->Quad, Layered RT Array, Multi-Viewport & 5-Stage Pipeline — 6 tests.
//! 4. Core D3D12 Architecture (Bundles, Split Barriers, Predication, ExecuteIndirect w/ GPU CountBuffer, 512-Entry Bindless Tables, Root Sig v1.1, Pipeline Statistics Queries, CopyDescriptors Scatter/Gather, Multi-Rect ClearRTV) — 20 tests.
//! 5. Extra Formats (`ClearUAVFloat`, `SNORM`/`UNORM16`/`UINT16`/`SINT32`/`B5G6R5`, Cubemap, CubeArray), Compute (`RWTexture3D`, Interlocked Max/Min/Xor/CAS, Typed `RWBuffer<float4>`, UAV Counter), Shader Derivatives/Grad/Gather, MSAA4x AlphaToCoverage, `SV_IsFrontFace`, 4x Viewport+Scissor, DepthClip, Dual-Source Blend, BlendFactor, Deferred G-Buffer->Lighting->Tonemap & 20x Multi-Queue Split-Barrier Bundle Soak — 31 tests.

use super::ffi::*;
use super::fixture::*;
use super::format_hresult;
use crate::backends::{run_case, CaseOutcome};
use crate::crc::crc32;
use crate::report::{SuiteConfig, TestResult};
use crate::watchdog::WatchdogHandle;
use std::mem::size_of;
use std::ptr;

const API: &str = "dx12";

pub const TEST_NAMES: &[&str] = &[
    // 1. Compressed Textures (12)
    "dx12_fmt_bc1_unorm",
    "dx12_fmt_bc1_unorm_srgb",
    "dx12_fmt_bc2_unorm",
    "dx12_fmt_bc3_unorm",
    "dx12_fmt_bc3_unorm_srgb",
    "dx12_fmt_bc4_unorm",
    "dx12_fmt_bc5_unorm",
    "dx12_fmt_bc6h_uf16",
    "dx12_fmt_bc7_unorm",
    "dx12_fmt_bc7_unorm_srgb",
    "dx12_fmt_bc3_mipchain_4_levels",
    "dx12_fmt_bc7_subrect_copy",
    // 2. Typeless Depth-as-SRV Shadow Maps & Reverse-Z (4)
    "dx12_pipe_shadow_r32_typeless_pcf",
    "dx12_pipe_shadow_r24g8_typeless_srv",
    "dx12_pipe_shadow_readonly_dsv_plus_srv",
    "dx12_pipe_shadow_reverse_z_greater_equal",
    // 3. Tessellation (HS+DS) & Geometry Shader (6)
    "dx12_pipe_tess_triangle_patch",
    "dx12_pipe_tess_quad_patch",
    "dx12_pipe_gs_point_to_quad",
    "dx12_pipe_gs_layered_rt_array",
    "dx12_pipe_gs_multi_viewport",
    "dx12_pipe_tess_with_gs_pipeline",
    // 4. Core DX12 Architecture Features (20)
    "dx12_order_bundle_execute_4_quadrants",
    "dx12_order_bundle_two_psos",
    "dx12_order_split_barrier_copy_dest_to_src",
    "dx12_order_split_barrier_rtv_to_srv",
    "dx12_pipe_predication_equal_zero_skip",
    "dx12_pipe_predication_equal_zero_exec",
    "dx12_pipe_predication_not_equal_zero_exec",
    "dx12_pipe_predication_not_equal_zero_skip",
    "dx12_pipe_predication_compute_dispatch",
    "dx12_compute_execute_indirect_draw_count_buf",
    "dx12_compute_execute_indirect_dispatch_count_buf",
    "dx12_pipe_execute_indirect_draw_indexed_count_buf",
    "dx12_pipe_bindless_512_srv_buffers",
    "dx12_pipe_bindless_512_textures",
    "dx12_pipe_root_sig_v1_1_data_volatile",
    "dx12_pipe_root_sig_v1_1_data_static_at_exec",
    "dx12_pipe_query_pipeline_statistics_graphics",
    "dx12_pipe_query_pipeline_statistics_compute",
    "dx12_pipe_copy_descriptors_scatter_gather_16",
    "dx12_pipe_clear_rtv_4_partial_rects",
    // 5. Extra Formats, Cubemaps, Compute & Complex Pipelines (31)
    "dx12_compute_clear_uav_float",
    "dx12_fmt_color_r8_snorm",
    "dx12_fmt_color_r8g8b8a8_snorm",
    "dx12_fmt_color_r16_unorm",
    "dx12_fmt_color_r16g16_unorm",
    "dx12_fmt_color_r16g16b16a16_unorm",
    "dx12_fmt_color_r16_uint",
    "dx12_fmt_color_r16g16b16a16_uint",
    "dx12_fmt_color_r32_sint",
    "dx12_fmt_color_r32g32b32a32_sint",
    "dx12_fmt_color_b5g6r5_unorm",
    "dx12_fmt_texture_cube_6_faces",
    "dx12_fmt_texture_cube_array_12_faces",
    "dx12_compute_rwtexture3d_write_readback",
    "dx12_compute_interlocked_max",
    "dx12_compute_interlocked_min",
    "dx12_compute_interlocked_xor",
    "dx12_compute_interlocked_compare_exchange",
    "dx12_compute_typed_rwbuffer_float4",
    "dx12_compute_uav_counter_increment",
    "dx12_pipe_ps_ddx_ddy_derivatives",
    "dx12_pipe_ps_sample_grad_mips",
    "dx12_pipe_ps_gather_red",
    "dx12_pipe_msaa_4x_alpha_to_coverage",
    "dx12_pipe_ps_sv_is_front_face",
    "dx12_pipe_4_viewports_4_scissors",
    "dx12_pipe_depth_clip_disabled",
    "dx12_pipe_dual_source_blend",
    "dx12_pipe_blend_factor_constant",
    "dx12_pipe_deferred_gbuffer_lighting_tonemap",
    "dx12_stress_multiqueue_split_barrier_bundle_soak_20x",
];

pub fn run_all(fx: &Dx12Fixture, cfg: &SuiteConfig, wd: &WatchdogHandle, out: &mut Vec<TestResult>) {
    macro_rules! case {
        ($name:expr, $f:expr) => {
            if let Some(res) = run_case(API, $name, cfg, wd, |_, w| match $f(fx, w) {
                Ok(notes) => fx.pass(notes),
                Err(err) => fx.fail(err),
            }) {
                out.push(res);
            }
        };
    }

    macro_rules! case_outcome {
        ($name:expr, $f:expr) => {
            if let Some(res) = run_case(API, $name, cfg, wd, |_, w| $f(fx, w)) {
                out.push(res);
            }
        };
    }

    // 1. Compressed Textures (12)
    case!("dx12_fmt_bc1_unorm", test_bc1_unorm);
    case!("dx12_fmt_bc1_unorm_srgb", test_bc1_unorm_srgb);
    case!("dx12_fmt_bc2_unorm", test_bc2_unorm);
    case!("dx12_fmt_bc3_unorm", test_bc3_unorm);
    case!("dx12_fmt_bc3_unorm_srgb", test_bc3_unorm_srgb);
    case!("dx12_fmt_bc4_unorm", test_bc4_unorm);
    case!("dx12_fmt_bc5_unorm", test_bc5_unorm);
    case!("dx12_fmt_bc6h_uf16", test_bc6h_uf16);
    case!("dx12_fmt_bc7_unorm", test_bc7_unorm);
    case!("dx12_fmt_bc7_unorm_srgb", test_bc7_unorm_srgb);
    case!("dx12_fmt_bc3_mipchain_4_levels", test_bc3_mipchain_4_levels);
    case!("dx12_fmt_bc7_subrect_copy", test_bc7_subrect_copy);

    // 2. Typeless Depth-as-SRV Shadow Maps & Reverse-Z (4)
    case!("dx12_pipe_shadow_r32_typeless_pcf", test_shadow_r32_typeless_pcf);
    case!("dx12_pipe_shadow_r24g8_typeless_srv", test_shadow_r24g8_typeless_srv);
    case!("dx12_pipe_shadow_readonly_dsv_plus_srv", test_shadow_readonly_dsv_plus_srv);
    case!("dx12_pipe_shadow_reverse_z_greater_equal", test_shadow_reverse_z_greater_equal);

    // 3. Tessellation (HS+DS) & Geometry Shader (6)
    case!("dx12_pipe_tess_triangle_patch", test_tess_triangle_patch);
    case!("dx12_pipe_tess_quad_patch", test_tess_quad_patch);
    case!("dx12_pipe_gs_point_to_quad", test_gs_point_to_quad);
    case!("dx12_pipe_gs_layered_rt_array", test_gs_layered_rt_array);
    case!("dx12_pipe_gs_multi_viewport", test_gs_multi_viewport);
    case!("dx12_pipe_tess_with_gs_pipeline", test_tess_with_gs_pipeline);

    // 4. Core DX12 Architecture Features (20)
    case!("dx12_order_bundle_execute_4_quadrants", test_bundle_execute_4_quadrants);
    case!("dx12_order_bundle_two_psos", test_bundle_two_psos);
    case!("dx12_order_split_barrier_copy_dest_to_src", test_split_barrier_copy_dest_to_src);
    case!("dx12_order_split_barrier_rtv_to_srv", test_split_barrier_rtv_to_srv);
    case!("dx12_pipe_predication_equal_zero_skip", |f, w| {
        test_predication_draw(f, w, 0, D3D12_PREDICATION_OP_EQUAL_ZERO, true)
    });
    case!("dx12_pipe_predication_equal_zero_exec", |f, w| {
        test_predication_draw(f, w, 1, D3D12_PREDICATION_OP_EQUAL_ZERO, false)
    });
    case!("dx12_pipe_predication_not_equal_zero_exec", |f, w| {
        test_predication_draw(f, w, 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, false)
    });
    case!("dx12_pipe_predication_not_equal_zero_skip", |f, w| {
        test_predication_draw(f, w, 1, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, true)
    });
    case!("dx12_pipe_predication_compute_dispatch", test_predication_compute_dispatch);
    case!("dx12_compute_execute_indirect_draw_count_buf", test_execute_indirect_draw_count_buf);
    case!("dx12_compute_execute_indirect_dispatch_count_buf", test_execute_indirect_dispatch_count_buf);
    case!("dx12_pipe_execute_indirect_draw_indexed_count_buf", test_execute_indirect_draw_indexed_count_buf);
    case!("dx12_pipe_bindless_512_srv_buffers", test_bindless_512_srv_buffers);
    case!("dx12_pipe_bindless_512_textures", test_bindless_512_textures);
    case!("dx12_pipe_root_sig_v1_1_data_volatile", test_root_sig_v1_1_data_volatile);
    case!("dx12_pipe_root_sig_v1_1_data_static_at_exec", test_root_sig_v1_1_data_static_at_exec);
    case!("dx12_pipe_query_pipeline_statistics_graphics", test_query_pipeline_stats_graphics);
    case!("dx12_pipe_query_pipeline_statistics_compute", test_query_pipeline_stats_compute);
    case!("dx12_pipe_copy_descriptors_scatter_gather_16", test_copy_descriptors_scatter_gather_16);
    case!("dx12_pipe_clear_rtv_4_partial_rects", test_clear_rtv_4_partial_rects);

    // 5. Extra Formats, Cubemaps, Compute & Complex Pipelines (31)
    case!("dx12_compute_clear_uav_float", test_compute_clear_uav_float);
    case!("dx12_fmt_color_r8_snorm", test_fmt_r8_snorm);
    case!("dx12_fmt_color_r8g8b8a8_snorm", test_fmt_rgba8_snorm);
    case!("dx12_fmt_color_r16_unorm", test_fmt_r16_unorm);
    case!("dx12_fmt_color_r16g16_unorm", test_fmt_r16g16_unorm);
    case!("dx12_fmt_color_r16g16b16a16_unorm", test_fmt_r16g16b16a16_unorm);
    case!("dx12_fmt_color_r16_uint", test_fmt_r16_uint);
    case!("dx12_fmt_color_r16g16b16a16_uint", test_fmt_r16g16b16a16_uint);
    case!("dx12_fmt_color_r32_sint", test_fmt_r32_sint);
    case!("dx12_fmt_color_r32g32b32a32_sint", test_fmt_r32g32b32a32_sint);
    case_outcome!("dx12_fmt_color_b5g6r5_unorm", test_fmt_b5g6r5_unorm);
    case!("dx12_fmt_texture_cube_6_faces", test_texture_cube_6_faces);
    case!("dx12_fmt_texture_cube_array_12_faces", test_texture_cube_array_12_faces);
    case!("dx12_compute_rwtexture3d_write_readback", test_compute_rwtexture3d);
    case!("dx12_compute_interlocked_max", |f, w| test_compute_interlocked_op(f, w, InterlockedOp::Max));
    case!("dx12_compute_interlocked_min", |f, w| test_compute_interlocked_op(f, w, InterlockedOp::Min));
    case!("dx12_compute_interlocked_xor", |f, w| test_compute_interlocked_op(f, w, InterlockedOp::Xor));
    case!("dx12_compute_interlocked_compare_exchange", test_compute_interlocked_cas);
    case!("dx12_compute_typed_rwbuffer_float4", test_compute_typed_rwbuffer_float4);
    case!("dx12_compute_uav_counter_increment", test_compute_uav_counter_increment);
    case!("dx12_pipe_ps_ddx_ddy_derivatives", test_ps_ddx_ddy_derivatives);
    case!("dx12_pipe_ps_sample_grad_mips", test_ps_sample_grad_mips);
    case!("dx12_pipe_ps_gather_red", test_ps_gather_red);
    case_outcome!("dx12_pipe_msaa_4x_alpha_to_coverage", test_msaa_4x_alpha_to_coverage);
    case!("dx12_pipe_ps_sv_is_front_face", test_ps_sv_is_front_face);
    case!("dx12_pipe_4_viewports_4_scissors", test_4_viewports_4_scissors);
    case!("dx12_pipe_depth_clip_disabled", test_depth_clip_disabled);
    case!("dx12_pipe_dual_source_blend", test_dual_source_blend);
    case!("dx12_pipe_blend_factor_constant", test_blend_factor_constant);
    case!("dx12_pipe_deferred_gbuffer_lighting_tonemap", test_deferred_gbuffer_lighting_tonemap);
    case!("dx12_stress_multiqueue_split_barrier_bundle_soak_20x", test_multiqueue_split_barrier_bundle_soak_20x);
}

// ============================================================================
// Common helpers
// ============================================================================

fn static_point_sampler(shader_register: u32) -> D3d12StaticSamplerDesc {
    D3d12StaticSamplerDesc {
        filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: D3D12_COMPARISON_FUNC_NEVER,
        border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register,
        register_space: 0,
        shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

fn static_cmp_sampler(shader_register: u32, cmp_func: u32) -> D3d12StaticSamplerDesc {
    D3d12StaticSamplerDesc {
        filter: D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
        address_u: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_v: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        address_w: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: cmp_func,
        border_color: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
        min_lod: 0.0,
        max_lod: f32::MAX,
        shader_register,
        register_space: 0,
        shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
    }
}

fn f32_slice_as_u32(src: &[f32]) -> Vec<u32> {
    src.iter().map(|v| v.to_bits()).collect()
}

fn pixel_rgba(data: &[u8], pitch: usize, x: usize, y: usize) -> [u8; 4] {
    let o = y * pitch + x * 4;
    [data[o], data[o + 1], data[o + 2], data[o + 3]]
}

fn expect_rgba_near(actual: [u8; 4], expected: [u8; 4], tol: i32, ctx: &str) -> Result<(), String> {
    for c in 0..4 {
        if (actual[c] as i32 - expected[c] as i32).abs() > tol {
            return Err(format!(
                "{ctx}: pixel mismatch actual={actual:?} expected={expected:?} (tol={tol})"
            ));
        }
    }
    Ok(())
}

// ============================================================================
// 1. Compressed Textures (BC1..BC7, sRGB, Mipchain, Sub-Rect Copy) — 12 tests
// ============================================================================

const HLSL_PS_SAMPLE_DIRECT: &str = r#"
Texture2D<float4> gTex : register(t0);
SamplerState gSamp : register(s0);
struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
float4 main(PSIn i) : SV_Target0 {
    return gTex.SampleLevel(gSamp, i.uv, 0);
}
"#;

fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    ((r5 & 0x1F) << 11) | ((g6 & 0x3F) << 5) | (b5 & 0x1F)
}

fn pack_bc_3bit_indices(idx: u8) -> [u8; 6] {
    let mut acc: u64 = 0;
    let v = (idx & 0x7) as u64;
    for i in 0..16u32 {
        acc |= v << (i * 3);
    }
    let b = acc.to_le_bytes();
    [b[0], b[1], b[2], b[3], b[4], b[5]]
}

/// Opaque BC1 4x4 block (c0 > c1 => 4-color opaque mode, all texels select c0).
fn bc1_solid_block(r5: u16, g6: u16, b5: u16) -> [u8; 8] {
    let c0 = pack_rgb565(r5, g6, b5).max(1);
    let c1 = 0u16;
    let b0 = c0.to_le_bytes();
    let b1 = c1.to_le_bytes();
    [b0[0], b0[1], b1[0], b1[1], 0, 0, 0, 0]
}

/// Transparent BC1 4x4 block (c0 <= c1 => 3-color + 1-bit alpha mode, all texels select index 3 = (0,0,0,0)).
fn bc1_transparent_block() -> [u8; 8] {
    let c0 = pack_rgb565(0, 0, 31); // 0x001F
    let c1 = pack_rgb565(31, 0, 0); // 0xF800 (c0 <= c1)
    let b0 = c0.to_le_bytes();
    let b1 = c1.to_le_bytes();
    [b0[0], b0[1], b1[0], b1[1], 0xFF, 0xFF, 0xFF, 0xFF]
}

/// BC2 4x4 block: explicit 4-bit alpha (`alpha4` in 0..=15) + RGB565 color.
fn bc2_solid_block(r5: u16, g6: u16, b5: u16, alpha4: u8) -> [u8; 16] {
    let a = (alpha4 & 0xF) | ((alpha4 & 0xF) << 4);
    let c = bc1_solid_block(r5, g6, b5);
    [
        a, a, a, a, a, a, a, a, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
    ]
}

/// BC3 4x4 block: interpolated 8-bit alpha (`a0`, all indices 0) + RGB565 color.
fn bc3_solid_block(r5: u16, g6: u16, b5: u16, alpha8: u8) -> [u8; 16] {
    let c = bc1_solid_block(r5, g6, b5);
    [
        alpha8, 0, 0, 0, 0, 0, 0, 0, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
    ]
}

/// BC4 4x4 block: 1-channel interpolated (`r0`, `r1`, uniform 3-bit `idx`).
fn bc4_block(r0: u8, r1: u8, idx: u8) -> [u8; 8] {
    let idxs = pack_bc_3bit_indices(idx);
    [r0, r1, idxs[0], idxs[1], idxs[2], idxs[3], idxs[4], idxs[5]]
}

/// BC5 4x4 block: 2-channel RG interpolated.
fn bc5_block(r0: u8, r1: u8, r_idx: u8, g0: u8, g1: u8, g_idx: u8) -> [u8; 16] {
    let br = bc4_block(r0, r1, r_idx);
    let bg = bc4_block(g0, g1, g_idx);
    [
        br[0], br[1], br[2], br[3], br[4], br[5], br[6], br[7], bg[0], bg[1], bg[2], bg[3],
        bg[4], bg[5], bg[6], bg[7],
    ]
}

/// BC6H_UF16 Mode 11 (`0b00011`, 1-region, explicit 10-bit untransformed endpoints, all index bits 0).
fn bc6h_uf16_mode11_solid(r10: u16, g10: u16, b10: u16) -> [u8; 16] {
    let mut bits: u128 = 0b00011;
    bits |= ((r10 & 0x3FF) as u128) << 5;
    bits |= ((g10 & 0x3FF) as u128) << 15;
    bits |= ((b10 & 0x3FF) as u128) << 25;
    bits |= ((r10 & 0x3FF) as u128) << 35;
    bits |= ((g10 & 0x3FF) as u128) << 45;
    bits |= ((b10 & 0x3FF) as u128) << 55;
    bits.to_le_bytes()
}

/// BC7 Mode 6 (1-subset, 7-bit RGBA endpoints + 1 unique P-bit -> exact 8-bit `(c7 << 1) | p0`).
fn bc7_mode6_solid(r7: u8, g7: u8, b7: u8, a7: u8, p0: u8) -> [u8; 16] {
    let mut bits: u128 = 1u128 << 6;
    bits |= ((r7 & 0x7F) as u128) << 7;
    bits |= ((r7 & 0x7F) as u128) << 14;
    bits |= ((g7 & 0x7F) as u128) << 21;
    bits |= ((g7 & 0x7F) as u128) << 28;
    bits |= ((b7 & 0x7F) as u128) << 35;
    bits |= ((b7 & 0x7F) as u128) << 42;
    bits |= ((a7 & 0x7F) as u128) << 49;
    bits |= ((a7 & 0x7F) as u128) << 56;
    bits |= ((p0 & 1) as u128) << 63;
    bits |= ((p0 & 1) as u128) << 64;
    bits.to_le_bytes()
}

/// Upload a 16x16 BC texture (4x4 blocks) with per-block generator, sample into 16x16 RT, readback.
fn sample_bc_16x16<F>(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    bc_fmt: u32,
    rt_fmt: u32,
    block_bytes: usize,
    mut make_block: F,
) -> Result<(Vec<u8>, usize), String>
where
    F: FnMut(usize, usize, &mut [u8]),
{
    const W: u32 = 16;
    const H: u32 = 16;
    let bc_desc = tex2d_desc(W, H, bc_fmt, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (layout, num_rows, row_size, total_bytes) = fx.device.get_copyable_footprints(&bc_desc);
    let pitch = layout.footprint.row_pitch as usize;
    if !pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize)
        || num_rows != 4
        || row_size != (4 * block_bytes) as u64
    {
        return Err(format!(
            "unexpected BC footprint fmt={bc_fmt}: pitch={pitch} rows={num_rows} row_size={row_size}"
        ));
    }

    let mut upload_data = vec![0u8; total_bytes.max(256) as usize];
    for by in 0..4usize {
        for bx in 0..4usize {
            let off = by * pitch + bx * block_bytes;
            make_block(bx, by, &mut upload_data[off..off + block_bytes]);
        }
    }

    let up = fx.create_upload_buffer_with_bytes(&upload_data)?;
    let bc_tex = fx.create_tex2d(&bc_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rt_desc = tex2d_desc(W, H, rt_fmt, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    fx.device.create_shader_resource_view(&bc_tex, None, fx.csu_gpu_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)];
    let samps = [static_point_sampler(0)];
    let rs = fx.create_root_signature(&params, &samps, D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_direct", HLSL_PS_SAMPLE_DIRECT, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, rt_fmt,
    ))?;

    let dst_loc = D3d12TextureCopyLocation {
        resource: bc_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout },
    };

    fx.reset_direct()?;
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    fx.direct_list.resource_barrier_transition(
        &bc_tex,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "sample_bc")?;

    let (data, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    Ok((data, lay.footprint.row_pitch as usize))
}

fn test_bc1_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let opaque = bc1_solid_block(31, 0, 0); // pure red, alpha=255
    let transp = bc1_transparent_block(); // (0,0,0,0)
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC1_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        8,
        |bx, _, dst| {
            if bx < 2 {
                dst.copy_from_slice(&opaque);
            } else {
                dst.copy_from_slice(&transp);
            }
        },
    )?;
    let left = pixel_rgba(&pix, pitch, 2, 8);
    let right = pixel_rgba(&pix, pitch, 12, 8);
    expect_rgba_near(left, [255, 0, 0, 255], 3, "BC1_UNORM opaque")?;
    expect_rgba_near(right, [0, 0, 0, 0], 2, "BC1_UNORM punch-through alpha")?;
    Ok(format!("BC1_UNORM opaque={left:?} transp={right:?} verified"))
}

fn test_bc1_unorm_srgb(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // sRGB (16/31 ≈ 0.516, 32/63 ≈ 0.508, 0) -> linear ≈ (0.229, 0.221, 0) -> RGBA8 ≈ (58, 56, 0, 255)
    let blk = bc1_solid_block(16, 32, 0);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC1_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        8,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [58, 56, 0, 255], 6, "BC1_UNORM_SRGB sRGB->linear")?;
    Ok(format!("BC1_UNORM_SRGB linear decoded pixel={p:?} verified"))
}

fn test_bc2_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Green + 4-bit alpha 8/15 ≈ 136
    let blk = bc2_solid_block(0, 63, 0, 8);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC2_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [0, 255, 0, 136], 3, "BC2_UNORM")?;
    Ok(format!("BC2_UNORM pixel={p:?} verified"))
}

fn test_bc3_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let blk = bc3_solid_block(0, 0, 31, 180);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC3_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [0, 0, 255, 180], 3, "BC3_UNORM")?;
    Ok(format!("BC3_UNORM pixel={p:?} verified"))
}

fn test_bc3_unorm_srgb(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // RGB sRGB ~0.5 -> linear ~58, alpha 128 stays LINEAR 128!
    let blk = bc3_solid_block(16, 32, 16, 128);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC3_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [58, 56, 58, 128], 6, "BC3_UNORM_SRGB")?;
    Ok(format!("BC3_UNORM_SRGB sRGB-RGB + linear-alpha pixel={p:?} verified"))
}

fn test_bc4_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // r0=210, r1=70, idx=2 -> (6*210 + 70)/7 = 190
    let blk = bc4_block(210, 70, 2);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC4_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        8,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [190, 0, 0, 255], 3, "BC4_UNORM")?;
    Ok(format!("BC4_UNORM interpolated R pixel={p:?} verified"))
}

fn test_bc5_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // R: (6*210+70)/7 = 190, G: 160
    let blk = bc5_block(210, 70, 2, 160, 20, 0);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC5_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [190, 160, 0, 255], 3, "BC5_UNORM")?;
    Ok(format!("BC5_UNORM RG pixel={p:?} verified"))
}

fn test_bc6h_uf16(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Mode 11 endpoints: (528, 495, 462) -> FP16 (~2.0, 1.0, ~0.5)
    let blk = bc6h_uf16_mode11_solid(528, 495, 462);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC6H_UF16,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let off = 8 * pitch + 8 * 8;
    let r = f16_to_f32(u16::from_le_bytes([pix[off], pix[off + 1]]));
    let g = f16_to_f32(u16::from_le_bytes([pix[off + 2], pix[off + 3]]));
    let b = f16_to_f32(u16::from_le_bytes([pix[off + 4], pix[off + 5]]));
    let a = f16_to_f32(u16::from_le_bytes([pix[off + 6], pix[off + 7]]));
    if (r - 2.0).abs() > 0.1 || (g - 1.0).abs() > 0.08 || (b - 0.5).abs() > 0.08 || (a - 1.0).abs() > 0.05 {
        return Err(format!(
            "BC6H_UF16 HDR mismatch: got ({r:.3}, {g:.3}, {b:.3}, {a:.3}), expected (~2.0, 1.0, ~0.5, 1.0)"
        ));
    }
    Ok(format!("BC6H_UF16 HDR decoded=({r:.3}, {g:.3}, {b:.3}, {a:.3}) verified"))
}

fn test_bc7_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Mode 6 with P0=0: exact (200, 100, 50, 220)
    let blk = bc7_mode6_solid(100, 50, 25, 110, 0);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC7_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [200, 100, 50, 220], 2, "BC7_UNORM")?;
    Ok(format!("BC7_UNORM Mode 6 exact pixel={p:?} verified"))
}

fn test_bc7_unorm_srgb(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Mode 6 sRGB: (128, 128, 128, 200) -> sRGB->linear RGB ≈ 55, linear alpha = 200
    let blk = bc7_mode6_solid(64, 64, 64, 100, 0);
    let (pix, pitch) = sample_bc_16x16(
        fx,
        wd,
        DXGI_FORMAT_BC7_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        |_, _, dst| dst.copy_from_slice(&blk),
    )?;
    let p = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(p, [55, 55, 55, 200], 5, "BC7_UNORM_SRGB")?;
    Ok(format!("BC7_UNORM_SRGB pixel={p:?} verified"))
}

fn test_bc3_mipchain_4_levels(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    Texture2D<float4> gTex : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        float mip = (i.uv.x < 0.5) ? ((i.uv.y < 0.5) ? 0.0 : 2.0) : ((i.uv.y < 0.5) ? 1.0 : 3.0);
        return gTex.SampleLevel(gSamp, float2(0.5, 0.5), mip);
    }
    "#;
    let bc_desc = tex2d_desc(32, 32, DXGI_FORMAT_BC3_UNORM, 4, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let bc_tex = fx.create_tex2d(&bc_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let mip_blocks = [
        bc3_solid_block(31, 0, 0, 255),  // mip 0: Red
        bc3_solid_block(0, 63, 0, 255),  // mip 1: Green
        bc3_solid_block(0, 0, 31, 255),  // mip 2: Blue
        bc3_solid_block(31, 63, 0, 255), // mip 3: Yellow
    ];

    let mut uploads = Vec::with_capacity(4);
    let mut layouts = Vec::with_capacity(4);
    for (mip, blk) in mip_blocks.iter().enumerate() {
        let (layout, num_rows, row_size, total_bytes) =
            fx.device.get_copyable_footprints_subresource(&bc_desc, mip as u32);
        let pitch = layout.footprint.row_pitch as usize;
        let blocks_per_row = (row_size as usize) / 16;
        let mut buf = vec![0u8; total_bytes.max(256) as usize];
        for r in 0..(num_rows as usize) {
            for c in 0..blocks_per_row {
                let off = r * pitch + c * 16;
                buf[off..off + 16].copy_from_slice(blk);
            }
        }
        uploads.push(fx.create_upload_buffer_with_bytes(&buf)?);
        layouts.push(layout);
    }

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_shader_resource_view(&bc_tex, None, fx.csu_gpu_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let params = [root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)];
    let rs = fx.create_root_signature(&params, &[static_point_sampler(0)], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_bc3_mips", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    for mip in 0..4usize {
        let dst_loc = D3d12TextureCopyLocation {
            resource: bc_tex.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3d12TextureCopyLocationUnion { subresource_index: mip as u32 },
        };
        let src_loc = D3d12TextureCopyLocation {
            resource: uploads[mip].as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3d12TextureCopyLocationUnion { placed_footprint: layouts[mip] },
        };
        fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    }
    fx.direct_list.resource_barrier_transition(
        &bc_tex,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "bc3_mipchain")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let m0 = pixel_rgba(&pix, pitch, 8, 8);
    let m1 = pixel_rgba(&pix, pitch, 24, 8);
    let m2 = pixel_rgba(&pix, pitch, 8, 24);
    let m3 = pixel_rgba(&pix, pitch, 24, 24);
    expect_rgba_near(m0, [255, 0, 0, 255], 3, "BC3 mip0")?;
    expect_rgba_near(m1, [0, 255, 0, 255], 3, "BC3 mip1")?;
    expect_rgba_near(m2, [0, 0, 255, 255], 3, "BC3 mip2")?;
    expect_rgba_near(m3, [255, 255, 0, 255], 3, "BC3 mip3")?;
    Ok(format!("BC3 4-level mipchain verified (m0={m0:?}, m1={m1:?}, m2={m2:?}, m3={m3:?})"))
}

fn test_bc7_subrect_copy(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let bc_desc = tex2d_desc(16, 16, DXGI_FORMAT_BC7_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (layout_full, _, _, total_full) = fx.device.get_copyable_footprints(&bc_desc);
    let pitch_full = layout_full.footprint.row_pitch as usize;
    let bg_blk = bc7_mode6_solid(20, 20, 100, 127, 0); // (40, 40, 200, 254)
    let fg_blk = bc7_mode6_solid(120, 100, 10, 127, 0); // (240, 200, 20, 254)

    let mut full_bytes = vec![0u8; total_full.max(256) as usize];
    for r in 0..4usize {
        for c in 0..4usize {
            let off = r * pitch_full + c * 16;
            full_bytes[off..off + 16].copy_from_slice(&bg_blk);
        }
    }
    let up_full = fx.create_upload_buffer_with_bytes(&full_bytes)?;

    // 8x8 block-aligned patch (2x2 BC7 blocks, 256B row pitch)
    let mut patch_bytes = vec![0u8; 512];
    for r in 0..2usize {
        for c in 0..2usize {
            let off = r * 256 + c * 16;
            patch_bytes[off..off + 16].copy_from_slice(&fg_blk);
        }
    }
    let up_patch = fx.create_upload_buffer_with_bytes(&patch_bytes)?;
    let patch_layout = D3d12PlacedSubresourceFootprint {
        offset: 0,
        footprint: D3d12SubresourceFootprint {
            format: DXGI_FORMAT_BC7_UNORM,
            width: 8,
            height: 8,
            depth: 1,
            row_pitch: 256,
        },
    };
    let src_box = D3d12Box {
        left: 0,
        top: 0,
        front: 0,
        right: 8,
        bottom: 8,
        back: 1,
    };

    let bc_tex = fx.create_tex2d(&bc_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_shader_resource_view(&bc_tex, None, fx.csu_gpu_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_direct", HLSL_PS_SAMPLE_DIRECT, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    let dst_loc = D3d12TextureCopyLocation {
        resource: bc_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_full = D3d12TextureCopyLocation {
        resource: up_full.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: layout_full },
    };
    let src_patch = D3d12TextureCopyLocation {
        resource: up_patch.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: patch_layout },
    };

    fx.reset_direct()?;
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_full, None);
    fx.direct_list.copy_texture_region(&dst_loc, 4, 4, 0, &src_patch, Some(&src_box));
    fx.direct_list.resource_barrier_transition(
        &bc_tex,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "bc7_subrect")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let corner = pixel_rgba(&pix, pitch, 1, 1);
    let center = pixel_rgba(&pix, pitch, 8, 8);
    expect_rgba_near(corner, [40, 40, 200, 254], 2, "BC7 subrect outside")?;
    expect_rgba_near(center, [240, 200, 20, 254], 2, "BC7 subrect inside [4..12]")?;
    Ok(format!("BC7 block-aligned sub-rect copy verified (corner={corner:?}, center={center:?})"))
}

// ============================================================================
// 2. Typeless Depth-as-SRV Shadow Maps & Reverse-Z (4 tests)
// ============================================================================

fn run_shadow_map_test(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    typeless_fmt: u32,
    dsv_fmt: u32,
    srv_fmt: u32,
    label: &str,
) -> Result<String, String> {
    const HLSL_PS_SHADOW: &str = r#"
    Texture2D<float> gShadow : register(t0);
    SamplerComparisonState sCmp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        float lit = gShadow.SampleCmpLevelZero(sCmp, i.uv, 0.5);
        return float4(lit, lit, lit, 1.0);
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let ds_desc = tex2d_desc(W, H, typeless_fmt, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let ds_cv = clear_value_ds(dsv_fmt, 1.0, 0);
    let ds_tex = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&ds_cv))?;

    let dsv_desc = D3d12DepthStencilViewDesc {
        format: dsv_fmt,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags: D3D12_DSV_FLAG_NONE,
        u: D3d12DsvUnion {
            texture2d: D3d12Tex2dDsv { mip_slice: 0 },
        },
    };
    fx.device.create_depth_stencil_view(&ds_tex, Some(&dsv_desc), fx.dsv_cpu(0));

    let srv_desc = D3d12ShaderResourceViewDesc {
        format: srv_fmt,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            texture2d: D3d12Tex2dSrv {
                most_detailed_mip: 0,
                mip_levels: 1,
                plane_slice: 0,
                resource_min_lod_clamp: 0.0,
            },
        },
    };
    fx.device.create_shader_resource_view(&ds_tex, Some(&srv_desc), fx.csu_gpu_cpu(0));

    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    // Depth-only pass PSO (renders occluder on left half at z = 0.25)
    let rs_depth = fx.create_root_signature(
        &[root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs_rect = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let mut depth_pso_desc = D3d12GraphicsPipelineStateDesc {
        root_signature: rs_depth.as_ptr(),
        vs: vs_rect.bytecode(),
        num_render_targets: 0,
        dsv_format: dsv_fmt,
        ..D3d12GraphicsPipelineStateDesc::default()
    };
    depth_pso_desc.depth_stencil_state.depth_enable = 1;
    depth_pso_desc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL;
    depth_pso_desc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso_depth = fx.create_graphics_pso(&depth_pso_desc)?;

    // Shadow-sample pass PSO
    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs_sample = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_cmp_sampler(0, D3D12_COMPARISON_FUNC_LESS_EQUAL)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs_fs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps_shadow = fx.compile_hlsl("ps_shadow_cmp", HLSL_PS_SHADOW, "main", "ps_5_0")?;
    let pso_sample = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs_sample,
        &vs_fs,
        &ps_shadow,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    // Pass 1: Render depth occluder on left half (NDC x in [-1, 0], z = 0.25)
    fx.direct_list
        .clear_depth_stencil_view(fx.dsv_cpu(0), D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[], Some(&fx.dsv_cpu(0)));
    fx.direct_list.set_graphics_root_signature(&rs_depth);
    fx.direct_list.set_pipeline_state(&pso_depth);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    let occ_consts = f32_slice_as_u32(&[
        -1.0, -1.0, 0.0, 1.0, // left half
        1.0, 1.0, 1.0, 1.0,
        0.25, 0.0, 0.0, 0.0, // z = 0.25
    ]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &occ_consts, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Transition depth -> PS SRV
    fx.direct_list.resource_barrier_transition(
        &ds_tex,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );

    // Pass 2: Sample shadow map with SampleCmpLevelZero(z = 0.5)
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_graphics_root_signature(&rs_sample);
    fx.direct_list.set_pipeline_state(&pso_sample);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, label)?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let shadowed = pixel_rgba(&pix, pitch, 6, 16);
    let lit = pixel_rgba(&pix, pitch, 24, 16);
    expect_rgba_near(shadowed, [0, 0, 0, 255], 2, &format!("{label} shadowed"))?;
    expect_rgba_near(lit, [255, 255, 255, 255], 2, &format!("{label} lit"))?;
    Ok(format!("{label} shadow PCF verified (shadowed={shadowed:?}, lit={lit:?})"))
}

fn test_shadow_r32_typeless_pcf(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    run_shadow_map_test(
        fx,
        wd,
        DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_R32_FLOAT,
        "R32_TYPELESS->D32F/R32F",
    )
}

fn test_shadow_r24g8_typeless_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    run_shadow_map_test(
        fx,
        wd,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        "R24G8_TYPELESS->D24S8/R24X8",
    )
}

fn test_shadow_readonly_dsv_plus_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    cbuffer CB : register(b0) { float4 gRect; float4 gExtra; };
    struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    VSOut main(uint vid : SV_VertexID) {
        float2 c[6] = {
            float2(gRect.x, gRect.y), float2(gRect.x, gRect.w), float2(gRect.z, gRect.w),
            float2(gRect.x, gRect.y), float2(gRect.z, gRect.w), float2(gRect.z, gRect.y)
        };
        VSOut o;
        float2 p = c[vid % 6];
        o.pos = float4(p, gExtra.x, 1.0);
        o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
        return o;
    }
    "#;
    const HLSL_PS: &str = r#"
    Texture2D<float> gDepth : register(t0);
    SamplerState sPt : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        float d = gDepth.SampleLevel(sPt, i.uv, 0);
        return float4(0.0, d, 0.0, 1.0);
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let ds_desc = tex2d_desc(W, H, DXGI_FORMAT_R32_TYPELESS, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let ds_cv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 1.0, 0);
    let ds_tex = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&ds_cv))?;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    let mk_dsv = |flags: u32| D3d12DepthStencilViewDesc {
        format: DXGI_FORMAT_D32_FLOAT,
        view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        flags,
        u: D3d12DsvUnion {
            texture2d: D3d12Tex2dDsv { mip_slice: 0 },
        },
    };
    fx.device.create_depth_stencil_view(&ds_tex, Some(&mk_dsv(D3D12_DSV_FLAG_NONE)), fx.dsv_cpu(0));
    fx.device.create_depth_stencil_view(&ds_tex, Some(&mk_dsv(D3D12_DSV_FLAG_READ_ONLY_DEPTH)), fx.dsv_cpu(1));
    fx.device.create_shader_resource_view(
        &ds_tex,
        Some(&D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                texture2d: D3d12Tex2dSrv {
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    plane_slice: 0,
                    resource_min_lod_clamp: 0.0,
                },
            },
        }),
        fx.csu_gpu_cpu(0),
    );
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let vs = fx.compile_hlsl("vs_ro_dsv_srv", HLSL_VS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_ro_dsv_srv", HLSL_PS, "main", "ps_5_0")?;
    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[
            root_param_constants(0, 8, D3D12_SHADER_VISIBILITY_VERTEX),
            root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL),
        ],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;

    let mut depth_only = D3d12GraphicsPipelineStateDesc {
        root_signature: rs.as_ptr(),
        vs: vs.bytecode(),
        num_render_targets: 0,
        dsv_format: DXGI_FORMAT_D32_FLOAT,
        ..D3d12GraphicsPipelineStateDesc::default()
    };
    depth_only.depth_stencil_state.depth_enable = 1;
    depth_only.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL;
    depth_only.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso_prepass = fx.create_graphics_pso(&depth_only)?;

    let mut ro_pso_desc = D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs,
        &vs,
        &ps,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    ro_pso_desc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    ro_pso_desc.depth_stencil_state.depth_enable = 1;
    ro_pso_desc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ZERO;
    ro_pso_desc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso_ro = fx.create_graphics_pso(&ro_pso_desc)?;

    fx.reset_direct()?;
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Prepass: write depth = 0.25 on left half
    fx.direct_list
        .clear_depth_stencil_view(fx.dsv_cpu(0), D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.om_set_render_targets(&[], Some(&fx.dsv_cpu(0)));
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso_prepass);
    let left_z025 = f32_slice_as_u32(&[-1.0, -1.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &left_z025, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Transition to simultaneous DEPTH_READ | PIXEL_SHADER_RESOURCE
    fx.direct_list.resource_barrier_transition(
        &ds_tex,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_DEPTH_READ | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );

    // Bind BOTH read-only DSV + SRV of same depth buffer!
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_pipeline_state(&pso_ro);
    fx.direct_list.set_graphics_root_descriptor_table(1, fx.csu_gpu_gpu(0));
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&fx.dsv_cpu(1)));

    // Draw 1: Fullscreen at z=0.5 -> rejected on left (stays blue), passes on right (reads depth=1.0 -> green 255)
    let full_z05 = f32_slice_as_u32(&[-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &full_z05, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Draw 2: Top-left quadrant at z=0.1 -> passes (0.1 < 0.25) and reads stored depth 0.25 -> green ~64!
    let tl_z01 = f32_slice_as_u32(&[-1.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &tl_z01, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    fx.close_and_exec_direct(wd, "readonly_dsv_srv")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let bl = pixel_rgba(&pix, pitch, 6, 24); // depth-rejected -> blue
    let br = pixel_rgba(&pix, pitch, 24, 24); // passed, read d=1.0 -> green 255
    let tl = pixel_rgba(&pix, pitch, 6, 6); // passed, read d=0.25 -> green ~64
    expect_rgba_near(bl, [0, 0, 255, 255], 2, "RO DSV rejected bottom-left")?;
    expect_rgba_near(br, [0, 255, 0, 255], 2, "RO DSV+SRV right")?;
    expect_rgba_near(tl, [0, 64, 0, 255], 4, "RO DSV+SRV top-left depth=0.25")?;
    Ok(format!("Read-only DSV + simultaneous SRV verified (bl={bl:?}, br={br:?}, tl={tl:?})"))
}

fn test_shadow_reverse_z_greater_equal(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 32;
    const H: u32 = 32;
    let ds_desc = tex2d_desc(W, H, DXGI_FORMAT_D32_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let ds_cv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 0.0, 0);
    let ds_tex = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&ds_cv))?;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_depth_stencil_view(&ds_tex, None, fx.dsv_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    pdesc.depth_stencil_state.depth_enable = 1;
    pdesc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL;
    pdesc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(fx.dsv_cpu(0), D3D12_CLEAR_FLAG_DEPTH, 0.0, 0);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], Some(&fx.dsv_cpu(0)));
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // 1. Far quad z=0.25 (Blue) -> passes (> 0.0)
    let draw1 = f32_slice_as_u32(&[-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.25, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &draw1, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // 2. Nearer quad on left z=0.75 (Green) -> passes (> 0.25)
    let draw2 = f32_slice_as_u32(&[-1.0, -1.0, 0.2, 1.0, 0.0, 1.0, 0.0, 1.0, 0.75, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &draw2, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // 3. Farther quad z=0.10 (Red) -> REJECTED everywhere (0.10 < 0.25 and 0.10 < 0.75)
    let draw3 = f32_slice_as_u32(&[-1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.10, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &draw3, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // 4. Equal-depth quad on top-left z=0.75 (Yellow) -> PASSES GREATER_EQUAL (0.75 >= 0.75)!
    let draw4 = f32_slice_as_u32(&[-1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.75, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &draw4, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    fx.close_and_exec_direct(wd, "reverse_z")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let tl = pixel_rgba(&pix, pitch, 6, 6); // yellow
    let bl = pixel_rgba(&pix, pitch, 6, 24); // green
    let rt = pixel_rgba(&pix, pitch, 26, 16); // blue
    expect_rgba_near(tl, [255, 255, 0, 255], 2, "Reverse-Z EQUAL top-left")?;
    expect_rgba_near(bl, [0, 255, 0, 255], 2, "Reverse-Z GREATER bottom-left")?;
    expect_rgba_near(rt, [0, 0, 255, 255], 2, "Reverse-Z far right")?;
    Ok(format!("Reverse-Z ClearDepth(0.0)+GREATER_EQUAL verified (tl={tl:?}, bl={bl:?}, rt={rt:?})"))
}

// ============================================================================
// 3. Tessellation (HS+DS) & Geometry Shader Layered Rendering (6 tests)
// ============================================================================

fn test_tess_triangle_patch(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 3 control points all have y <= -0.1. DS displaces interior vertices up by +1.6 * 4 * u * w
    // so upper-center (x=0, y=+0.5) is ONLY covered if hardware tessellation subdivides the patch!
    const HLSL_VS: &str = r#"
    struct VSOut { float2 pos : POSITION; };
    VSOut main(uint vid : SV_VertexID) {
        float2 p[3] = { float2(-0.8, -0.8), float2(0.0, -0.1), float2(0.8, -0.8) };
        VSOut o;
        o.pos = p[vid % 3];
        return o;
    }
    "#;
    const HLSL_HS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PatchConst {
        float edges[3] : SV_TessFactor;
        float inside   : SV_InsideTessFactor;
    };
    PatchConst PCFunc(InputPatch<CP, 3> ip) {
        PatchConst o;
        o.edges[0] = 6.0; o.edges[1] = 6.0; o.edges[2] = 6.0;
        o.inside = 6.0;
        return o;
    }
    [domain("tri")]
    [partitioning("integer")]
    [outputtopology("triangle_cw")]
    [outputcontrolpoints(3)]
    [patchconstantfunc("PCFunc")]
    CP main(InputPatch<CP, 3> ip, uint i : SV_OutputControlPointID) {
        return ip[i];
    }
    "#;
    const HLSL_DS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PatchConst {
        float edges[3] : SV_TessFactor;
        float inside   : SV_InsideTessFactor;
    };
    struct DSOut { float4 pos : SV_Position; float4 color : COLOR0; };
    [domain("tri")]
    DSOut main(PatchConst pc, float3 uvw : SV_DomainLocation, const OutputPatch<CP, 3> op) {
        float2 p = op[0].pos * uvw.x + op[1].pos * uvw.y + op[2].pos * uvw.z;
        float disp = 4.0 * uvw.x * uvw.z; // peaks at 1.0 on midpoint of edge 0-2!
        p.y += 1.5 * disp;
        DSOut o;
        o.pos = float4(p, 0.5, 1.0);
        o.color = float4(0.0, 1.0, 0.5, 1.0);
        return o;
    }
    "#;
    const W: u32 = 64;
    const H: u32 = 64;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_tess_tri", HLSL_VS, "main", "vs_5_0")?;
    let hs = fx.compile_hlsl("hs_tess_tri", HLSL_HS, "main", "hs_5_0")?;
    let ds = fx.compile_hlsl("ds_tess_tri", HLSL_DS, "main", "ds_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.hs = hs.bytecode();
    pdesc.ds = ds.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list
        .ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_3_CONTROL_POINT_PATCHLIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "tess_tri")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    // Upper center (x=32, y=18 => NDC y ≈ +0.44): only reachable via displaced tessellated vertices!
    let displaced = pixel_rgba(&pix, pitch, 32, 18);
    let corner = pixel_rgba(&pix, pitch, 2, 2);
    expect_rgba_near(displaced, [0, 255, 128, 255], 4, "Tess tri displaced apex")?;
    expect_rgba_near(corner, [0, 0, 0, 255], 2, "Tess tri corner background")?;
    Ok(format!("HS+DS triangle patch displacement verified (apex={displaced:?}, corner={corner:?})"))
}

fn test_tess_quad_patch(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 4 control points all in y in [-0.9, -0.3]; DS displaces interior up by +1.5*sin(pi*u)*sin(pi*v)
    const HLSL_VS: &str = r#"
    struct VSOut { float2 pos : POSITION; };
    VSOut main(uint vid : SV_VertexID) {
        float2 p[4] = {
            float2(-0.8, -0.9), float2(0.8, -0.9),
            float2(-0.8, -0.3), float2(0.8, -0.3)
        };
        VSOut o;
        o.pos = p[vid % 4];
        return o;
    }
    "#;
    const HLSL_HS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PatchConst {
        float edges[4]  : SV_TessFactor;
        float inside[2] : SV_InsideTessFactor;
    };
    PatchConst PCFunc(InputPatch<CP, 4> ip) {
        PatchConst o;
        o.edges[0] = 6.0; o.edges[1] = 6.0; o.edges[2] = 6.0; o.edges[3] = 6.0;
        o.inside[0] = 6.0; o.inside[1] = 6.0;
        return o;
    }
    [domain("quad")]
    [partitioning("integer")]
    [outputtopology("triangle_cw")]
    [outputcontrolpoints(4)]
    [patchconstantfunc("PCFunc")]
    CP main(InputPatch<CP, 4> ip, uint i : SV_OutputControlPointID) {
        return ip[i];
    }
    "#;
    const HLSL_DS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PatchConst {
        float edges[4]  : SV_TessFactor;
        float inside[2] : SV_InsideTessFactor;
    };
    struct DSOut { float4 pos : SV_Position; float4 color : COLOR0; };
    [domain("quad")]
    DSOut main(PatchConst pc, float2 uv : SV_DomainLocation, const OutputPatch<CP, 4> op) {
        float2 b = lerp(op[0].pos, op[1].pos, uv.x);
        float2 t = lerp(op[2].pos, op[3].pos, uv.x);
        float2 p = lerp(b, t, uv.y);
        float bump = sin(uv.x * 3.14159265) * sin(uv.y * 3.14159265);
        p.y += 1.4 * bump;
        DSOut o;
        o.pos = float4(p, 0.5, 1.0);
        o.color = float4(1.0, 0.5, 0.0, 1.0);
        return o;
    }
    "#;
    const W: u32 = 64;
    const H: u32 = 64;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_tess_quad", HLSL_VS, "main", "vs_5_0")?;
    let hs = fx.compile_hlsl("hs_tess_quad", HLSL_HS, "main", "hs_5_0")?;
    let ds = fx.compile_hlsl("ds_tess_quad", HLSL_DS, "main", "ds_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.hs = hs.bytecode();
    pdesc.ds = ds.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list
        .ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
    fx.direct_list.draw_instanced(4, 1, 0, 0);
    fx.close_and_exec_direct(wd, "tess_quad")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let displaced = pixel_rgba(&pix, pitch, 32, 16); // NDC y = +0.5
    let corner = pixel_rgba(&pix, pitch, 2, 2);
    expect_rgba_near(displaced, [255, 128, 0, 255], 4, "Tess quad displaced dome")?;
    expect_rgba_near(corner, [0, 0, 0, 255], 2, "Tess quad corner")?;
    Ok(format!("HS+DS quad patch displacement verified (dome={displaced:?}, corner={corner:?})"))
}

fn test_gs_point_to_quad(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    struct VSOut { float2 center : POSITION; uint idx : TEXCOORD0; };
    VSOut main(uint vid : SV_VertexID) {
        float2 centers[4] = {
            float2(-0.5,  0.5), float2( 0.5,  0.5),
            float2(-0.5, -0.5), float2( 0.5, -0.5)
        };
        VSOut o;
        o.center = centers[vid % 4];
        o.idx = vid % 4;
        return o;
    }
    "#;
    const HLSL_GS: &str = r#"
    struct VSOut { float2 center : POSITION; uint idx : TEXCOORD0; };
    struct GSOut { float4 pos : SV_Position; float4 color : COLOR0; };
    [maxvertexcount(4)]
    void main(point VSOut inp[1], inout TriangleStream<GSOut> triStream) {
        float4 cols[4] = {
            float4(1, 0, 0, 1), float4(0, 1, 0, 1),
            float4(0, 0, 1, 1), float4(1, 1, 0, 1)
        };
        float2 c = inp[0].center;
        float4 col = cols[inp[0].idx];
        float2 offs[4] = {
            float2(-0.4, -0.4), float2(-0.4, 0.4),
            float2( 0.4, -0.4), float2( 0.4, 0.4)
        };
        [unroll]
        for (uint i = 0; i < 4; ++i) {
            GSOut o;
            o.pos = float4(c + offs[i], 0.5, 1.0);
            o.color = col;
            triStream.Append(o);
        }
        triStream.RestartStrip();
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_gs_pt2quad", HLSL_VS, "main", "vs_5_0")?;
    let gs = fx.compile_hlsl("gs_gs_pt2quad", HLSL_GS, "main", "gs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.gs = gs.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
    fx.direct_list.draw_instanced(4, 1, 0, 0);
    fx.close_and_exec_direct(wd, "gs_pt2quad")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 8), [255, 0, 0, 255], 2, "GS Q0 TL")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 8), [0, 255, 0, 255], 2, "GS Q1 TR")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 24), [0, 0, 255, 255], 2, "GS Q2 BL")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 24), [255, 255, 0, 255], 2, "GS Q3 BR")?;
    Ok("GS point->quad expansion into 4 quadrants verified".to_string())
}

fn test_gs_layered_rt_array(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    VSOut main(uint vid : SV_VertexID) { VSOut o; o.dummy = vid; return o; }
    "#;
    const HLSL_GS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    struct GSOut {
        float4 pos   : SV_Position;
        float4 color : COLOR0;
        uint   rtIdx : SV_RenderTargetArrayIndex;
    };
    [maxvertexcount(12)]
    void main(point VSOut inp[1], inout TriangleStream<GSOut> triStream) {
        float4 cols[4] = {
            float4(1, 0, 0, 1), float4(0, 1, 0, 1),
            float4(0, 0, 1, 1), float4(1, 0, 1, 1)
        };
        float2 verts[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
        [unroll]
        for (uint s = 0; s < 4; ++s) {
            [unroll]
            for (uint v = 0; v < 3; ++v) {
                GSOut o;
                o.pos = float4(verts[v], 0.5, 1.0);
                o.color = cols[s];
                o.rtIdx = s;
                triStream.Append(o);
            }
            triStream.RestartStrip();
        }
    }
    "#;
    const W: u32 = 16;
    const H: u32 = 16;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 4, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rtv_desc = D3d12RenderTargetViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
        u: D3d12RtvUnion {
            texture2d_array: D3d12Tex2dArrayRtv {
                mip_slice: 0,
                first_array_slice: 0,
                array_size: 4,
                plane_slice: 0,
            },
        },
    };
    fx.device.create_render_target_view(&rt_tex, Some(&rtv_desc), fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_gs_dummy_pt", HLSL_VS, "main", "vs_5_0")?;
    let gs = fx.compile_hlsl("gs_layered_4slices", HLSL_GS, "main", "gs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.gs = gs.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
    fx.direct_list.draw_instanced(1, 1, 0, 0);
    fx.close_and_exec_direct(wd, "gs_layered_rt")?;

    let expected = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 0, 255, 255],
    ];
    for (slice, &exp) in expected.iter().enumerate() {
        let (pix, lay) = fx.readback_texture_subresource(
            &rt_tex,
            &rt_desc,
            slice as u32,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            wd,
        )?;
        let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
        expect_rgba_near(p, exp, 2, &format!("GS layered slice {slice}"))?;
    }
    Ok("GS SV_RenderTargetArrayIndex 4-slice Texture2DArray in 1 draw verified".to_string())
}

fn test_gs_multi_viewport(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    VSOut main(uint vid : SV_VertexID) { VSOut o; o.dummy = vid; return o; }
    "#;
    const HLSL_GS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    struct GSOut {
        float4 pos   : SV_Position;
        float4 color : COLOR0;
        uint   vpIdx : SV_ViewportArrayIndex;
    };
    [maxvertexcount(12)]
    void main(point VSOut inp[1], inout TriangleStream<GSOut> triStream) {
        float4 cols[4] = {
            float4(1, 0, 0, 1), float4(0, 1, 0, 1),
            float4(0, 0, 1, 1), float4(0, 1, 1, 1)
        };
        float2 verts[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
        [unroll]
        for (uint s = 0; s < 4; ++s) {
            [unroll]
            for (uint v = 0; v < 3; ++v) {
                GSOut o;
                o.pos = float4(verts[v], 0.5, 1.0);
                o.color = cols[s];
                o.vpIdx = s;
                triStream.Append(o);
            }
            triStream.RestartStrip();
        }
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_gs_dummy_pt", HLSL_VS, "main", "vs_5_0")?;
    let gs = fx.compile_hlsl("gs_multi_vp_4", HLSL_GS, "main", "gs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.gs = gs.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let vps = [
        D3d12Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 16.0, top_left_y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 0.0, top_left_y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 16.0, top_left_y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
    ];
    let scs = [
        D3d12Rect { left: 0, top: 0, right: 16, bottom: 16 },
        D3d12Rect { left: 16, top: 0, right: 32, bottom: 16 },
        D3d12Rect { left: 0, top: 16, right: 16, bottom: 32 },
        D3d12Rect { left: 16, top: 16, right: 32, bottom: 32 },
    ];

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&vps);
    fx.direct_list.rs_set_scissor_rects(&scs);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
    fx.direct_list.draw_instanced(1, 1, 0, 0);
    fx.close_and_exec_direct(wd, "gs_multi_vp")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 8), [255, 0, 0, 255], 2, "GS VP0")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 8), [0, 255, 0, 255], 2, "GS VP1")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 24), [0, 0, 255, 255], 2, "GS VP2")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 24), [0, 255, 255, 255], 2, "GS VP3")?;
    Ok("GS SV_ViewportArrayIndex 4 viewports in 1 draw verified".to_string())
}

fn test_tess_with_gs_pipeline(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Full 5-stage graphics pipeline: VS -> HS -> DS -> GS -> PS
    const HLSL_VS: &str = r#"
    struct CP { float2 pos : POSITION; };
    CP main(uint vid : SV_VertexID) {
        float2 p[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
        CP o; o.pos = p[vid % 4]; return o;
    }
    "#;
    const HLSL_HS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PC { float e[4] : SV_TessFactor; float i[2] : SV_InsideTessFactor; };
    PC PCFunc(InputPatch<CP, 4> ip) {
        PC o;
        o.e[0] = 2.0; o.e[1] = 2.0; o.e[2] = 2.0; o.e[3] = 2.0;
        o.i[0] = 2.0; o.i[1] = 2.0;
        return o;
    }
    [domain("quad")][partitioning("integer")][outputtopology("triangle_cw")]
    [outputcontrolpoints(4)][patchconstantfunc("PCFunc")]
    CP main(InputPatch<CP, 4> ip, uint idx : SV_OutputControlPointID) { return ip[idx]; }
    "#;
    const HLSL_DS: &str = r#"
    struct CP { float2 pos : POSITION; };
    struct PC { float e[4] : SV_TessFactor; float i[2] : SV_InsideTessFactor; };
    struct DSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    [domain("quad")]
    DSOut main(PC pc, float2 uv : SV_DomainLocation, const OutputPatch<CP, 4> op) {
        float2 b = lerp(op[0].pos, op[1].pos, uv.x);
        float2 t = lerp(op[2].pos, op[3].pos, uv.x);
        DSOut o;
        o.pos = float4(lerp(b, t, uv.y), 0.5, 1.0);
        o.uv = uv;
        return o;
    }
    "#;
    const HLSL_GS: &str = r#"
    struct DSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    struct GSOut { float4 pos : SV_Position; float4 color : COLOR0; };
    [maxvertexcount(3)]
    void main(triangle DSOut inp[3], inout TriangleStream<GSOut> triStream) {
        float2 c = (inp[0].uv + inp[1].uv + inp[2].uv) / 3.0;
        float4 col = float4(c.x > 0.5 ? 1.0 : 0.2, c.y > 0.5 ? 1.0 : 0.2, 0.8, 1.0);
        [unroll]
        for (uint i = 0; i < 3; ++i) {
            GSOut o;
            o.pos = inp[i].pos;
            o.color = col;
            triStream.Append(o);
        }
        triStream.RestartStrip();
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_5stage", HLSL_VS, "main", "vs_5_0")?;
    let hs = fx.compile_hlsl("hs_5stage", HLSL_HS, "main", "hs_5_0")?;
    let ds = fx.compile_hlsl("ds_5stage", HLSL_DS, "main", "ds_5_0")?;
    let gs = fx.compile_hlsl("gs_5stage", HLSL_GS, "main", "gs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.hs = hs.bytecode();
    pdesc.ds = ds.bytecode();
    pdesc.gs = gs.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list
        .ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_4_CONTROL_POINT_PATCHLIST);
    fx.direct_list.draw_instanced(4, 1, 0, 0);
    fx.close_and_exec_direct(wd, "tess_gs_5stage")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let bl = pixel_rgba(&pix, pitch, 6, 26); // u<0.5, v<0.5 -> (51, 51, 204)
    let tr = pixel_rgba(&pix, pitch, 26, 6); // u>0.5, v>0.5 -> (255, 255, 204)
    expect_rgba_near(bl, [51, 51, 204, 255], 4, "5-stage BL")?;
    expect_rgba_near(tr, [255, 255, 204, 255], 4, "5-stage TR")?;
    Ok(format!("Full 5-stage VS+HS+DS+GS+PS pipeline verified (bl={bl:?}, tr={tr:?})"))
}

// ============================================================================
// 4. Core DX12 Architecture Features (20 tests)
// ============================================================================

fn test_bundle_execute_4_quadrants(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    cbuffer CB : register(b0) { float4 gXform; float4 gColor; };
    struct VSIn  { float2 pos : POSITION; };
    struct VSOut { float4 pos : SV_Position; float4 color : COLOR0; };
    VSOut main(VSIn i) {
        VSOut o;
        o.pos = float4(i.pos * gXform.zw + gXform.xy, 0.5, 1.0);
        o.color = gColor;
        return o;
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let unit_quad: [[f32; 2]; 6] = [
        [0.0, 0.0], [0.0, 1.0], [1.0, 1.0],
        [0.0, 0.0], [1.0, 1.0], [1.0, 0.0],
    ];
    let vb = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&unit_quad))?;
    let vbv = D3d12VertexBufferView {
        buffer_location: vb.get_gpu_virtual_address(),
        size_in_bytes: (size_of::<[[f32; 2]; 6]>()) as u32,
        stride_in_bytes: 8,
    };

    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 8, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    )?;
    let vs = fx.compile_hlsl("vs_bundle_quad", HLSL_VS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let ie = [D3d12InputElementDesc {
        semantic_name: c"POSITION".as_ptr(),
        semantic_index: 0,
        format: DXGI_FORMAT_R32G32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        instance_data_step_rate: 0,
    }];
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.input_layout = D3d12InputLayoutDesc {
        input_element_descs: ie.as_ptr(),
        num_elements: ie.len() as u32,
    };
    let pso = fx.create_graphics_pso(&pdesc)?;

    // Record Bundle: PSO + topology + VB + Draw (inherits RS + root constants from direct cmdlist)
    let b_alloc = fx
        .device
        .create_command_allocator(D3D12_COMMAND_LIST_TYPE_BUNDLE)
        .map_err(|hr| format!("CreateCommandAllocator(BUNDLE) failed: {}", format_hresult(hr)))?;
    let bundle = fx
        .device
        .create_command_list(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &b_alloc)
        .map_err(|hr| format!("CreateCommandList(BUNDLE) failed: {}", format_hresult(hr)))?;
    bundle.set_pipeline_state(&pso);
    bundle.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    bundle.ia_set_vertex_buffers(0, &[vbv]);
    bundle.draw_instanced(6, 1, 0, 0);
    let hr = bundle.close();
    if hr < 0 {
        return Err(format!("Bundle::Close failed: {}", format_hresult(hr)));
    }

    let quads: [([f32; 8], [u8; 4]); 4] = [
        ([-1.0,  0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0], [255, 0, 0, 255]), // TL red
        ([ 0.0,  0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]), // TR green
        ([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255]), // BL blue
        ([ 0.0, -1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0], [255, 255, 0, 255]), // BR yellow
    ];

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    for (consts, _) in &quads {
        let u32s = f32_slice_as_u32(consts);
        fx.direct_list.set_graphics_root_32bit_constants(0, &u32s, 0);
        fx.direct_list.execute_bundle(&bundle);
    }
    fx.close_and_exec_direct(wd, "bundle_4_quadrants")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 8), quads[0].1, 2, "Bundle TL")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 8), quads[1].1, 2, "Bundle TR")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 24), quads[2].1, 2, "Bundle BL")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 24), quads[3].1, 2, "Bundle BR")?;
    Ok("D3D12_COMMAND_LIST_TYPE_BUNDLE executed 4x with distinct root constants verified".to_string())
}

fn test_bundle_two_psos(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let pso_opaque = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;
    let mut add_desc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    add_desc.blend_state.render_target[0] = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_ONE,
        blend_op: D3D12_BLEND_OP_ADD,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ZERO,
        blend_op_alpha: D3D12_BLEND_OP_ADD,
        ..D3d12RenderTargetBlendDesc::default()
    };
    let pso_add = fx.create_graphics_pso(&add_desc)?;

    let b_alloc = fx
        .device
        .create_command_allocator(D3D12_COMMAND_LIST_TYPE_BUNDLE)
        .map_err(|hr| format!("CreateCommandAllocator(BUNDLE) failed: {}", format_hresult(hr)))?;
    let bundle = fx
        .device
        .create_command_list(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &b_alloc)
        .map_err(|hr| format!("CreateCommandList(BUNDLE) failed: {}", format_hresult(hr)))?;
    bundle.set_graphics_root_signature(&rs);
    bundle.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    // Draw 1: opaque red on left 2/3 [-1, 0.35]
    bundle.set_pipeline_state(&pso_opaque);
    let d1 = f32_slice_as_u32(&[-1.0, -1.0, 0.35, 1.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0]);
    bundle.set_graphics_root_32bit_constants(0, &d1, 0);
    bundle.draw_instanced(6, 1, 0, 0);
    // Draw 2: additive green on center [-0.35, 0.35] -> overlaps red => yellow!
    bundle.set_pipeline_state(&pso_add);
    let d2 = f32_slice_as_u32(&[-0.35, -1.0, 0.35, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0]);
    bundle.set_graphics_root_32bit_constants(0, &d2, 0);
    bundle.draw_instanced(6, 1, 0, 0);
    let hr = bundle.close();
    if hr < 0 {
        return Err(format!("Bundle(2pso)::Close failed: {}", format_hresult(hr)));
    }

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.execute_bundle(&bundle);
    fx.close_and_exec_direct(wd, "bundle_two_psos")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 4, 16), [255, 0, 0, 255], 2, "Bundle2PSO left red")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 16, 16), [255, 255, 0, 255], 2, "Bundle2PSO center yellow")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 28, 16), [0, 0, 0, 255], 2, "Bundle2PSO right black")?;
    Ok("Bundle with 2 PSOs (opaque + additive blend) verified".to_string())
}

fn test_split_barrier_copy_dest_to_src(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const N: usize = 4096;
    let mut payload = vec![0u8; N];
    super::fill_deterministic_pattern(&mut payload, 0x5B17_C0DE);

    let up = fx.create_upload_buffer_with_bytes(&payload)?;
    let mid = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, N as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, N as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let a1 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let a2 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let l1 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1).map_err(format_hresult)?;
    let l2 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2).map_err(format_hresult)?;

    // CmdList 1: copy upload -> mid, BEGIN_ONLY transition COPY_DEST -> COPY_SOURCE
    l1.copy_buffer_region(&mid, 0, &up, 0, N as u64);
    l1.resource_barrier_transition_flagged(
        &mid,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY,
    );
    if l1.close() < 0 {
        return Err("split barrier l1.close failed".to_string());
    }

    // CmdList 2: END_ONLY transition COPY_DEST -> COPY_SOURCE, copy mid -> readback
    l2.resource_barrier_transition_flagged(
        &mid,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_BARRIER_FLAG_END_ONLY,
    );
    l2.copy_buffer_region(&rb, 0, &mid, 0, N as u64);
    if l2.close() < 0 {
        return Err("split barrier l2.close failed".to_string());
    }

    fx.direct_queue.execute_command_lists_raw(&[l1.as_ptr(), l2.as_ptr()]);
    fx.signal_and_wait_queue(&fx.direct_queue, "split_barrier_copy", 0, wd)?;

    let got = fx.read_readback_buffer(&rb, N)?;
    if got != payload {
        return Err(format!(
            "split barrier COPY_DEST->COPY_SOURCE mismatch: crc got=0x{:08X} exp=0x{:08X}",
            crc32(&got),
            crc32(&payload)
        ));
    }
    Ok(format!("Split barrier (BEGIN_ONLY -> END_ONLY) COPY_DEST->COPY_SOURCE verified (4KB CRC=0x{:08X})", crc32(&got)))
}

fn test_split_barrier_rtv_to_srv(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 16;
    const H: u32 = 16;
    let tdesc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_a = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rt_b = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_a, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&rt_b, None, fx.rtv_cpu(1));
    fx.device.create_shader_resource_view(&rt_a, None, fx.csu_gpu_cpu(0));

    let rs_solid = fx.create_root_signature(
        &[root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs_sample = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps_solid = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let ps_samp = fx.compile_hlsl("ps_sample_direct", HLSL_PS_SAMPLE_DIRECT, "main", "ps_5_0")?;
    let pso_solid = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs_solid, &vs, &ps_solid, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;
    let pso_samp = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs_sample, &vs, &ps_samp, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    let a1 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let a2 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let l1 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a1).map_err(format_hresult)?;
    let l2 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a2).map_err(format_hresult)?;

    // CmdList 1: render magenta into rt_a, BEGIN_ONLY transition RENDER_TARGET -> PIXEL_SHADER_RESOURCE
    l1.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    l1.rs_set_viewports(&[viewport(W, H)]);
    l1.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    l1.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    l1.set_graphics_root_signature(&rs_solid);
    l1.set_pipeline_state(&pso_solid);
    let mag = f32_slice_as_u32(&[0.8, 0.2, 0.9, 1.0]);
    l1.set_graphics_root_32bit_constants(0, &mag, 0);
    l1.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    l1.draw_instanced(3, 1, 0, 0);
    l1.resource_barrier_transition_flagged(
        &rt_a,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY,
    );
    if l1.close() < 0 {
        return Err("split barrier rtv l1.close failed".to_string());
    }

    // CmdList 2: END_ONLY transition, sample rt_a into rt_b
    l2.resource_barrier_transition_flagged(
        &rt_a,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_BARRIER_FLAG_END_ONLY,
    );
    l2.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 0.0, 0.0, 1.0], None);
    l2.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    l2.rs_set_viewports(&[viewport(W, H)]);
    l2.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    l2.om_set_render_targets(&[fx.rtv_cpu(1)], None);
    l2.set_graphics_root_signature(&rs_sample);
    l2.set_pipeline_state(&pso_samp);
    l2.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    l2.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    l2.draw_instanced(3, 1, 0, 0);
    if l2.close() < 0 {
        return Err("split barrier rtv l2.close failed".to_string());
    }

    fx.direct_queue.execute_command_lists_raw(&[l1.as_ptr(), l2.as_ptr()]);
    fx.signal_and_wait_queue(&fx.direct_queue, "split_barrier_rtv_srv", 0, wd)?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_b, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
    expect_rgba_near(p, [204, 51, 230, 255], 3, "Split barrier RTV->SRV")?;
    Ok(format!("Split barrier (BEGIN_ONLY -> END_ONLY) RTV->PS_SRV verified (pixel={p:?})"))
}

fn test_predication_draw(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    pred_val: u32,
    op: u32,
    expect_skipped: bool,
) -> Result<String, String> {
    const HLSL_CS_WRITE_U64: &str = r#"
    cbuffer CB : register(b0) { uint gValLo; uint gValHi; };
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        gOut.Store2(0, uint2(gValLo, gValHi));
    }
    "#;
    const W: u32 = 16;
    const H: u32 = 16;
    let pred_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let cs_rs = fx.create_root_signature(
        &[
            root_param_constants(0, 2, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_write_pred_u64", HLSL_CS_WRITE_U64, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    let gfx_rs = fx.create_root_signature(
        &[root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let gfx_pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    // Step 1: GPU compute writes u64(pred_val) into predicate buffer
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&cs_pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[pred_val, 0], 0);
    fx.direct_list.set_compute_root_uav(1, pred_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &pred_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PREDICATION,
    );

    // Step 2: Clear RT to blue, set predication, draw red
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&gfx_rs);
    fx.direct_list.set_pipeline_state(&gfx_pso);
    let red = f32_slice_as_u32(&[1.0, 0.0, 0.0, 1.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &red, 0);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.set_predication(Some(&pred_buf), 0, op);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.direct_list.set_predication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    fx.close_and_exec_direct(wd, "predication_draw")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
    let expected = if expect_skipped { [0, 0, 255, 255] } else { [255, 0, 0, 255] };
    expect_rgba_near(p, expected, 2, &format!("SetPredication(val={pred_val}, op={op})"))?;
    Ok(format!(
        "SetPredication(val={pred_val}, op={op}, skipped={expect_skipped}) verified (pixel={p:?})"
    ))
}

fn test_predication_compute_dispatch(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS_WRITE_U64: &str = r#"
    cbuffer CB : register(b0) { uint gValLo; uint gValHi; };
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut.Store2(0, uint2(gValLo, gValHi)); }
    "#;
    let pred_zero = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let pred_one = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let data = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let zeros = fx.create_upload_buffer_with_bytes(&[0u8; 256])?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let rs_pred = fx.create_root_signature(
        &[
            root_param_constants(0, 2, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_pred = fx.compile_hlsl("cs_write_pred_u64", HLSL_CS_WRITE_U64, "main", "cs_5_0")?;
    let pso_pred = fx.create_compute_pso(&rs_pred, &cs_pred)?;

    let rs_inc = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_inc = fx.compile_hlsl("cs_uav_inc", HLSL_CS_UAV_INC, "main", "cs_5_0")?;
    let pso_inc = fx.create_compute_pso(&rs_inc, &cs_inc)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&data, 0, &zeros, 0, 256);
    fx.direct_list.resource_barrier_transition(
        &data,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    fx.direct_list.set_compute_root_signature(&rs_pred);
    fx.direct_list.set_pipeline_state(&pso_pred);
    fx.direct_list.set_compute_root_32bit_constants(0, &[0, 0], 0);
    fx.direct_list.set_compute_root_uav(1, pred_zero.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.set_compute_root_32bit_constants(0, &[1, 0], 0);
    fx.direct_list.set_compute_root_uav(1, pred_one.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &pred_zero,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PREDICATION,
    );
    fx.direct_list.resource_barrier_transition(
        &pred_one,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PREDICATION,
    );

    fx.direct_list.set_compute_root_signature(&rs_inc);
    fx.direct_list.set_pipeline_state(&pso_inc);
    fx.direct_list.set_compute_root_uav(0, data.get_gpu_virtual_address());
    // Dispatch 1: pred=0, EQUAL_ZERO -> SKIPPED (stays 0)
    fx.direct_list.set_predication(Some(&pred_zero), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_uav(Some(&data));
    // Dispatch 2: pred=1, EQUAL_ZERO -> EXECUTES (+1)
    fx.direct_list.set_predication(Some(&pred_one), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_uav(Some(&data));
    // Dispatch 3: pred=1, NOT_EQUAL_ZERO -> SKIPPED (stays 1)
    fx.direct_list.set_predication(Some(&pred_one), 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.set_predication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);

    fx.direct_list.resource_barrier_transition(
        &data,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &data, 0, 256);
    fx.close_and_exec_direct(wd, "predication_compute")?;

    let raw = fx.read_readback_buffer(&rb, 256)?;
    let vals: &[u32] = bytemuck::cast_slice(&raw);
    if vals.iter().take(64).any(|&v| v != 1) {
        return Err(format!("SetPredication on compute Dispatch failed: first4={:?} (expected all 1)", &vals[..4]));
    }
    Ok("SetPredication on compute Dispatch (skip+exec+skip => exact count=1) verified".to_string())
}

fn test_execute_indirect_draw_count_buf(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 8 colored vertical strips in a Vertex Buffer (48 vertices); 8 D3D12_DRAW_ARGUMENTS;
    // GPU compute writes count=3 -> ExecuteIndirect(max=8, pCountBuffer) MUST draw only strips 0,1,2!
    const HLSL_VS: &str = r#"
    struct VSIn  { float2 pos : POSITION; float4 col : COLOR0; };
    struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
    VSOut main(VSIn i) { VSOut o; o.pos = float4(i.pos, 0.5, 1.0); o.col = i.col; return o; }
    "#;
    const HLSL_CS_COUNT: &str = r#"
    cbuffer CB : register(b0) { uint gCount; };
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut.Store(0, gCount); }
    "#;
    const W: u32 = 64;
    const H: u32 = 16;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vtx {
        pos: [f32; 2],
        col: [f32; 4],
    }
    let mut verts = Vec::with_capacity(48);
    let mut args = Vec::with_capacity(8);
    for i in 0..8u32 {
        let x0 = -1.0 + (i as f32) * 0.25;
        let x1 = x0 + 0.25;
        let col = [0.2 + 0.1 * (i as f32), 1.0, 0.1, 1.0];
        for p in [
            [x0, -1.0], [x0, 1.0], [x1, 1.0],
            [x0, -1.0], [x1, 1.0], [x1, -1.0],
        ] {
            verts.push(Vtx { pos: p, col });
        }
        args.push(D3d12DrawArguments {
            vertex_count_per_instance: 6,
            instance_count: 1,
            start_vertex_location: i * 6,
            start_instance_location: 0,
        });
    }
    // SAFETY: `Vtx` is `#[repr(C)]` plain float fields with no padding.
    let vb_bytes = unsafe {
        std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), verts.len() * size_of::<Vtx>())
    };
    // SAFETY: `D3d12DrawArguments` is `#[repr(C)]` plain `u32` fields with no padding.
    let arg_bytes = unsafe {
        std::slice::from_raw_parts(args.as_ptr().cast::<u8>(), args.len() * size_of::<D3d12DrawArguments>())
    };
    let vb = fx.create_upload_buffer_with_bytes(vb_bytes)?;
    let arg_up = fx.create_upload_buffer_with_bytes(arg_bytes)?;
    let arg_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let cnt_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;

    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let cs_rs = fx.create_root_signature(
        &[
            root_param_constants(0, 1, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_write_ind_count", HLSL_CS_COUNT, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    let gfx_rs = fx.create_root_signature(
        &[],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    )?;
    let vs = fx.compile_hlsl("vs_ind_count_vb", HLSL_VS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let ie = [
        D3d12InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12InputElementDesc {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.input_layout = D3d12InputLayoutDesc {
        input_element_descs: ie.as_ptr(),
        num_elements: ie.len() as u32,
    };
    let gfx_pso = fx.create_graphics_pso(&pdesc)?;

    let ind_arg = [D3d12IndirectArgumentDesc {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
        data: [0; 3],
    }];
    let cmd_sig = fx
        .device
        .create_command_signature(
            &D3d12CommandSignatureDesc {
                byte_stride: size_of::<D3d12DrawArguments>() as u32,
                num_argument_descs: 1,
                argument_descs: ind_arg.as_ptr(),
                node_mask: 0,
            },
            None,
        )
        .map_err(|hr| format!("CreateCommandSignature(DRAW) failed: {}", format_hresult(hr)))?;

    let vbv = D3d12VertexBufferView {
        buffer_location: vb.get_gpu_virtual_address(),
        size_in_bytes: vb_bytes.len() as u32,
        stride_in_bytes: size_of::<Vtx>() as u32,
    };

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&arg_buf, 0, &arg_up, 0, arg_bytes.len() as u64);
    fx.direct_list.resource_barrier_transition(
        &arg_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // GPU writes count = 3
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&cs_pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[3], 0);
    fx.direct_list.set_compute_root_uav(1, cnt_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &cnt_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );

    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&gfx_rs);
    fx.direct_list.set_pipeline_state(&gfx_pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.ia_set_vertex_buffers(0, &[vbv]);
    fx.direct_list.execute_indirect(&cmd_sig, 8, &arg_buf, 0, Some(&cnt_buf), 0);
    fx.close_and_exec_direct(wd, "exec_indirect_draw_count")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for strip in 0..8usize {
        let p = pixel_rgba(&pix, pitch, strip * 8 + 4, 8);
        if strip < 3 {
            if p[1] < 250 {
                return Err(format!("ExecuteIndirect(DRAW+CountBuffer=3) strip {strip} not drawn: {p:?}"));
            }
        } else if p[1] > 5 {
            return Err(format!("ExecuteIndirect(DRAW+CountBuffer=3) strip {strip} SHOULD NOT draw: {p:?}"));
        }
    }
    Ok("ExecuteIndirect(DRAW, max=8, GPU CountBuffer=3) drew exactly 3/8 strips".to_string())
}

fn test_execute_indirect_dispatch_count_buf(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS_COUNT: &str = r#"
    cbuffer CB : register(b0) { uint gCount; };
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut.Store(0, gCount); }
    "#;
    const HLSL_CS_ATOMIC: &str = r#"
    RWByteAddressBuffer gCounter : register(u0);
    [numthreads(64, 1, 1)]
    void main() { uint prev; gCounter.InterlockedAdd(0, 1u, prev); }
    "#;
    let args = [D3d12DispatchArguments {
        thread_group_count_x: 1,
        thread_group_count_y: 1,
        thread_group_count_z: 1,
    }; 8];
    // SAFETY: `D3d12DispatchArguments` is `#[repr(C)]` plain `u32` fields with no padding.
    let arg_bytes = unsafe {
        std::slice::from_raw_parts(args.as_ptr().cast::<u8>(), size_of::<[D3d12DispatchArguments; 8]>())
    };
    let arg_up = fx.create_upload_buffer_with_bytes(arg_bytes)?;
    let arg_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let cnt_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let out_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let zeros = fx.create_upload_buffer_with_bytes(&[0u8; 256])?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let rs_cnt = fx.create_root_signature(
        &[
            root_param_constants(0, 1, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_cnt = fx.compile_hlsl("cs_write_ind_count", HLSL_CS_COUNT, "main", "cs_5_0")?;
    let pso_cnt = fx.create_compute_pso(&rs_cnt, &cs_cnt)?;

    let rs_atom = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_atom = fx.compile_hlsl("cs_ind_atomic_inc", HLSL_CS_ATOMIC, "main", "cs_5_0")?;
    let pso_atom = fx.create_compute_pso(&rs_atom, &cs_atom)?;

    let ind_arg = [D3d12IndirectArgumentDesc {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        data: [0; 3],
    }];
    let cmd_sig = fx
        .device
        .create_command_signature(
            &D3d12CommandSignatureDesc {
                byte_stride: size_of::<D3d12DispatchArguments>() as u32,
                num_argument_descs: 1,
                argument_descs: ind_arg.as_ptr(),
                node_mask: 0,
            },
            None,
        )
        .map_err(|hr| format!("CreateCommandSignature(DISPATCH) failed: {}", format_hresult(hr)))?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&arg_buf, 0, &arg_up, 0, arg_bytes.len() as u64);
    fx.direct_list.copy_buffer_region(&out_buf, 0, &zeros, 0, 256);
    fx.direct_list.resource_barrier_transition(
        &arg_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    // GPU writes count = 3
    fx.direct_list.set_compute_root_signature(&rs_cnt);
    fx.direct_list.set_pipeline_state(&pso_cnt);
    fx.direct_list.set_compute_root_32bit_constants(0, &[3], 0);
    fx.direct_list.set_compute_root_uav(1, cnt_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &cnt_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );

    fx.direct_list.set_compute_root_signature(&rs_atom);
    fx.direct_list.set_pipeline_state(&pso_atom);
    fx.direct_list.set_compute_root_uav(0, out_buf.get_gpu_virtual_address());
    fx.direct_list.execute_indirect(&cmd_sig, 8, &arg_buf, 0, Some(&cnt_buf), 0);
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &out_buf, 0, 256);
    fx.close_and_exec_direct(wd, "exec_indirect_dispatch_count")?;

    let raw = fx.read_readback_buffer(&rb, 4)?;
    let total = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if total != 192 {
        return Err(format!(
            "ExecuteIndirect(DISPATCH+CountBuffer=3) counter mismatch: got {total}, expected 192 (3*64)"
        ));
    }
    Ok(format!("ExecuteIndirect(DISPATCH, max=8, GPU CountBuffer=3) verified (counter={total})"))
}

fn test_execute_indirect_draw_indexed_count_buf(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    struct VSIn  { float2 pos : POSITION; float4 col : COLOR0; };
    struct VSOut { float4 pos : SV_Position; float4 col : COLOR0; };
    VSOut main(VSIn i) { VSOut o; o.pos = float4(i.pos, 0.5, 1.0); o.col = i.col; return o; }
    "#;
    const HLSL_CS_COUNT: &str = r#"
    cbuffer CB : register(b0) { uint gCount; };
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() { gOut.Store(0, gCount); }
    "#;
    const W: u32 = 32;
    const H: u32 = 16;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Vtx {
        pos: [f32; 2],
        col: [f32; 4],
    }
    let mut verts = Vec::with_capacity(16);
    let mut indices = Vec::with_capacity(24);
    let mut args = Vec::with_capacity(4);
    for i in 0..4u32 {
        let x0 = -1.0 + (i as f32) * 0.5;
        let x1 = x0 + 0.5;
        let col = [0.0, 0.8, 1.0, 1.0];
        let base = (i * 4) as u16;
        verts.push(Vtx { pos: [x0, -1.0], col });
        verts.push(Vtx { pos: [x0, 1.0], col });
        verts.push(Vtx { pos: [x1, 1.0], col });
        verts.push(Vtx { pos: [x1, -1.0], col });
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        args.push(D3d12DrawIndexedArguments {
            index_count_per_instance: 6,
            instance_count: 1,
            start_index_location: i * 6,
            base_vertex_location: 0,
            start_instance_location: 0,
        });
    }
    // SAFETY: `Vtx` is `#[repr(C)]` plain float fields with no padding.
    let vb_bytes = unsafe {
        std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), verts.len() * size_of::<Vtx>())
    };
    // SAFETY: `D3d12DrawIndexedArguments` is `#[repr(C)]` plain `u32`/`i32` fields with no padding.
    let arg_bytes = unsafe {
        std::slice::from_raw_parts(
            args.as_ptr().cast::<u8>(),
            args.len() * size_of::<D3d12DrawIndexedArguments>(),
        )
    };
    let vb = fx.create_upload_buffer_with_bytes(vb_bytes)?;
    let ib = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&indices))?;
    let arg_up = fx.create_upload_buffer_with_bytes(arg_bytes)?;
    let arg_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let cnt_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;

    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let cs_rs = fx.create_root_signature(
        &[
            root_param_constants(0, 1, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_write_ind_count", HLSL_CS_COUNT, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    let gfx_rs = fx.create_root_signature(
        &[],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    )?;
    let vs = fx.compile_hlsl("vs_ind_count_vb", HLSL_VS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let ie = [
        D3d12InputElementDesc {
            semantic_name: c"POSITION".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 0,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
        D3d12InputElementDesc {
            semantic_name: c"COLOR".as_ptr(),
            semantic_index: 0,
            format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            input_slot: 0,
            aligned_byte_offset: 8,
            input_slot_class: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            instance_data_step_rate: 0,
        },
    ];
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.input_layout = D3d12InputLayoutDesc {
        input_element_descs: ie.as_ptr(),
        num_elements: ie.len() as u32,
    };
    let gfx_pso = fx.create_graphics_pso(&pdesc)?;

    let ind_arg = [D3d12IndirectArgumentDesc {
        arg_type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
        data: [0; 3],
    }];
    let cmd_sig = fx
        .device
        .create_command_signature(
            &D3d12CommandSignatureDesc {
                byte_stride: size_of::<D3d12DrawIndexedArguments>() as u32,
                num_argument_descs: 1,
                argument_descs: ind_arg.as_ptr(),
                node_mask: 0,
            },
            None,
        )
        .map_err(|hr| format!("CreateCommandSignature(DRAW_INDEXED) failed: {}", format_hresult(hr)))?;

    let vbv = D3d12VertexBufferView {
        buffer_location: vb.get_gpu_virtual_address(),
        size_in_bytes: vb_bytes.len() as u32,
        stride_in_bytes: size_of::<Vtx>() as u32,
    };
    let ibv = D3d12IndexBufferView {
        buffer_location: ib.get_gpu_virtual_address(),
        size_in_bytes: (indices.len() * 2) as u32,
        format: DXGI_FORMAT_R16_UINT,
    };

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&arg_buf, 0, &arg_up, 0, arg_bytes.len() as u64);
    fx.direct_list.resource_barrier_transition(
        &arg_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // GPU writes count = 2
    fx.direct_list.set_compute_root_signature(&cs_rs);
    fx.direct_list.set_pipeline_state(&cs_pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[2], 0);
    fx.direct_list.set_compute_root_uav(1, cnt_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &cnt_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );

    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&gfx_rs);
    fx.direct_list.set_pipeline_state(&gfx_pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.ia_set_vertex_buffers(0, &[vbv]);
    fx.direct_list.ia_set_index_buffer(&ibv);
    fx.direct_list.execute_indirect(&cmd_sig, 4, &arg_buf, 0, Some(&cnt_buf), 0);
    fx.close_and_exec_direct(wd, "exec_indirect_draw_indexed_count")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 4, 8), [0, 204, 255, 255], 3, "IndIdx strip 0")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 12, 8), [0, 204, 255, 255], 3, "IndIdx strip 1")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 20, 8), [0, 0, 0, 255], 2, "IndIdx strip 2 skipped")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 28, 8), [0, 0, 0, 255], 2, "IndIdx strip 3 skipped")?;
    Ok("ExecuteIndirect(DRAW_INDEXED, max=4, GPU CountBuffer=2) verified".to_string())
}

fn test_bindless_512_srv_buffers(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 512-entry shader-visible SRV descriptor table (SM5.1 `StructuredBuffer<uint> gBufs[512]`).
    // Index slots 0, 127, 255, 383, 511 dynamically!
    const HLSL_CS_51: &str = r#"
    StructuredBuffer<uint> gBufs[512] : register(t0, space0);
    RWStructuredBuffer<uint> gOut : register(u0, space0);
    cbuffer IdxCB : register(b0, space0) {
        uint gSlot;
        uint gOutIdx;
    };
    [numthreads(1, 1, 1)]
    void main() {
        gOut[gOutIdx] = gBufs[gSlot][0];
    }
    "#;
    let heap512 = fx
        .device
        .create_descriptor_heap(&D3d12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 512,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateDescriptorHeap(512) failed: {}", format_hresult(hr)))?;
    let cpu0 = heap512.get_cpu_descriptor_handle_for_heap_start();
    let gpu0 = heap512.get_gpu_descriptor_handle_for_heap_start();

    let src_data: Vec<u32> = (0..512u32).map(|i| 0xB1D0_0000u32 + i * 13 + 7).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&src_data))?;
    let backing = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 512 * 4, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let out_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    for i in 0..512u32 {
        let srv_desc = D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                buffer: D3d12BufferSrv {
                    first_element: i as u64,
                    num_elements: 1,
                    structure_byte_stride: 4,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        let dst = D3d12CpuDescriptorHandle {
            ptr: cpu0.ptr + (i as usize) * fx.csu_inc,
        };
        fx.device.create_shader_resource_view(&backing, Some(&srv_desc), dst);
    }

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 512, 0)];
    let rs = fx.create_root_signature(
        &[
            root_param_table(&ranges, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
            root_param_constants(0, 2, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_bindless_512_buf", HLSL_CS_51, "main", "cs_5_1")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    let test_slots = [0u32, 127, 255, 383, 511];
    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&backing, 0, &up, 0, 512 * 4);
    fx.direct_list.resource_barrier_transition(
        &backing,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.set_descriptor_heaps(&[&heap512]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_descriptor_table(0, gpu0);
    fx.direct_list.set_compute_root_uav(1, out_buf.get_gpu_virtual_address());
    for (out_idx, &slot) in test_slots.iter().enumerate() {
        fx.direct_list.set_compute_root_32bit_constants(2, &[slot, out_idx as u32], 0);
        fx.direct_list.dispatch(1, 1, 1);
    }
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &out_buf, 0, 20);
    fx.close_and_exec_direct(wd, "bindless_512_bufs")?;

    let raw = fx.read_readback_buffer(&rb, 20)?;
    let got: &[u32] = bytemuck::cast_slice(&raw);
    for (idx, &slot) in test_slots.iter().enumerate() {
        let exp = src_data[slot as usize];
        if got[idx] != exp {
            return Err(format!(
                "Bindless 512 SRV buffer slot {slot} mismatch: got 0x{:08X} exp 0x{:08X}",
                got[idx], exp
            ));
        }
    }
    Ok(format!("SM5.1 512-entry bindless SRV buffer table verified (slots {test_slots:?})"))
}

fn test_bindless_512_textures(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 512 Texture2D SRVs in one shader-visible heap (`ps_5_1`), sampling slots 0, 127, 255, 383, 511!
    const HLSL_PS_51: &str = r#"
    Texture2D<float4> gTex[512] : register(t0, space0);
    SamplerState gSamp : register(s0, space0);
    cbuffer SlotCB : register(b0, space0) { uint gSlot; };
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        return gTex[gSlot].SampleLevel(gSamp, float2(0.5, 0.5), 0);
    }
    "#;
    let heap512 = fx
        .device
        .create_descriptor_heap(&D3d12DescriptorHeapDesc {
            heap_type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            num_descriptors: 512,
            flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateDescriptorHeap(512 tex) failed: {}", format_hresult(hr)))?;
    let cpu0 = heap512.get_cpu_descriptor_handle_for_heap_start();
    let gpu0 = heap512.get_gpu_descriptor_handle_for_heap_start();

    // 5 distinct 4x4 RGBA8 textures for our 5 probe slots (+ default fallback texture for remaining slots)
    let probe_slots = [0usize, 127, 255, 383, 511];
    let probe_colors: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
    ];
    let probe_exp: [[u8; 4]; 5] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
    ];

    let tiny_desc = tex2d_desc(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let mut textures = Vec::with_capacity(6);
    for _ in 0..6 {
        textures.push(fx.create_tex2d(&tiny_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?);
    }
    for (i, t) in textures.iter().enumerate() {
        fx.device.create_render_target_view(t, None, fx.rtv_cpu(i + 1));
    }

    // Populate all 512 descriptor slots
    for slot in 0..512usize {
        let tex_idx = probe_slots.iter().position(|&s| s == slot).unwrap_or(5);
        let dst = D3d12CpuDescriptorHandle {
            ptr: cpu0.ptr + slot * fx.csu_inc,
        };
        fx.device.create_shader_resource_view(&textures[tex_idx], None, dst);
    }

    let rt_desc = tex2d_desc(40, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 512, 0)];
    let rs = fx.create_root_signature(
        &[
            root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL),
            root_param_constants(0, 1, D3D12_SHADER_VISIBILITY_PIXEL),
        ],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_1")?;
    let ps = fx.compile_hlsl("ps_bindless_512_tex", HLSL_PS_51, "main", "ps_5_1")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    for (i, col) in probe_colors.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(i + 1), col, None);
    }
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(6), &[0.2, 0.2, 0.2, 1.0], None);
    for t in &textures {
        fx.direct_list.resource_barrier_transition(
            t,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
    }

    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&heap512]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, gpu0);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    for (i, &slot) in probe_slots.iter().enumerate() {
        let x0 = (i * 8) as f32;
        fx.direct_list.rs_set_viewports(&[D3d12Viewport {
            top_left_x: x0,
            top_left_y: 0.0,
            width: 8.0,
            height: 8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        fx.direct_list.rs_set_scissor_rects(&[D3d12Rect {
            left: (i * 8) as i32,
            top: 0,
            right: ((i + 1) * 8) as i32,
            bottom: 8,
        }]);
        fx.direct_list.set_graphics_root_32bit_constants(1, &[slot as u32], 0);
        fx.direct_list.draw_instanced(3, 1, 0, 0);
    }
    fx.close_and_exec_direct(wd, "bindless_512_tex")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for (i, &exp) in probe_exp.iter().enumerate() {
        let p = pixel_rgba(&pix, pitch, i * 8 + 4, 4);
        expect_rgba_near(p, exp, 2, &format!("Bindless 512 tex slot {}", probe_slots[i]))?;
    }
    Ok(format!("SM5.1 512-entry bindless Texture2D table verified (slots {probe_slots:?})"))
}

fn test_root_sig_v1_1_data_volatile(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // D3D12SerializeVersionedRootSignature (v1.1) with DESCRIPTORS_VOLATILE | DATA_VOLATILE
    const N: u32 = 64;
    let src_vals: Vec<u32> = (0..N).map(|i| 0x1000 + i).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&src_vals))?;
    let src_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, (N * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let dst_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        (N * 4) as u64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (N * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let srv_desc = D3d12ShaderResourceViewDesc {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_SRV_DIMENSION_BUFFER,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            buffer: D3d12BufferSrv {
                first_element: 0,
                num_elements: N,
                structure_byte_stride: 4,
                flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    };
    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        u: D3d12UavUnion {
            buffer: D3d12BufferUav {
                first_element: 0,
                num_elements: N,
                structure_byte_stride: 4,
                counter_offset_in_bytes: 0,
                flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    fx.device.create_shader_resource_view(&src_buf, Some(&srv_desc), fx.csu_gpu_cpu(0));
    fx.device.create_unordered_access_view(&dst_buf, None, Some(&uav_desc), fx.csu_gpu_cpu(1));

    let srv_r = [desc_range1(
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        1,
        0,
        D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
    )];
    let uav_r = [desc_range1(
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        1,
        0,
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
    )];
    let rs = fx.create_root_signature_v1_1(
        &[
            root_param1_constants(0, 4, D3D12_SHADER_VISIBILITY_ALL),
            root_param1_table(&srv_r, D3D12_SHADER_VISIBILITY_ALL),
            root_param1_table(&uav_r, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_srv_to_uav", HLSL_CS_SRV_TO_UAV, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&src_buf, 0, &up, 0, (N * 4) as u64);
    fx.direct_list.resource_barrier_transition(
        &src_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_32bit_constants(0, &[0x5A5A, 7, N, 0], 0);
    fx.direct_list.set_compute_root_descriptor_table(1, fx.csu_gpu_gpu(0));
    fx.direct_list.set_compute_root_descriptor_table(2, fx.csu_gpu_gpu(1));
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &dst_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &dst_buf, 0, (N * 4) as u64);
    fx.close_and_exec_direct(wd, "rs_v1_1_volatile")?;

    let raw = fx.read_readback_buffer(&rb, (N * 4) as usize)?;
    let got: &[u32] = bytemuck::cast_slice(&raw);
    for i in 0..(N as usize) {
        let exp = (src_vals[i] ^ 0x5A5A).wrapping_add(7);
        if got[i] != exp {
            return Err(format!("RootSig v1.1 DATA_VOLATILE mismatch at [{i}]: got {} exp {}", got[i], exp));
        }
    }
    Ok("Root Signature v1.1 (DESCRIPTORS_VOLATILE | DATA_VOLATILE) verified".to_string())
}

fn test_root_sig_v1_1_data_static_at_exec(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // D3D12SerializeVersionedRootSignature (v1.1) with DATA_STATIC_WHILE_SET_AT_EXECUTE on inline CBV + SRV table
    const HLSL_PS: &str = r#"
    cbuffer TintCB : register(b0) { float4 gTint; };
    Texture2D<float4> gTex : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        return gTex.SampleLevel(gSamp, i.uv, 0) * gTint;
    }
    "#;
    const W: u32 = 16;
    const H: u32 = 16;
    let cb_data: [f32; 4] = [0.5, 1.0, 0.25, 1.0];
    let cb = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&cb_data))?;

    let tdesc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let src_tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let rt_tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&src_tex, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(1));
    fx.device.create_shader_resource_view(&src_tex, None, fx.csu_gpu_cpu(0));

    let srv_r = [desc_range1(
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        1,
        0,
        D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
    )];
    let rs = fx.create_root_signature_v1_1(
        &[
            root_param1_inline(
                D3D12_ROOT_PARAMETER_TYPE_CBV,
                0,
                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                D3D12_SHADER_VISIBILITY_PIXEL,
            ),
            root_param1_table(&srv_r, D3D12_SHADER_VISIBILITY_PIXEL),
        ],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_v1_1_static", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[1.0, 0.5, 1.0, 1.0], None);
    fx.direct_list.resource_barrier_transition(
        &src_tex,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(1)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_cbv(0, cb.get_gpu_virtual_address());
    fx.direct_list.set_graphics_root_descriptor_table(1, fx.csu_gpu_gpu(0));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "rs_v1_1_static")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &tdesc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
    expect_rgba_near(p, [128, 128, 64, 255], 3, "RootSig v1.1 DATA_STATIC_WHILE_SET_AT_EXECUTE")?;
    Ok(format!("Root Signature v1.1 (DATA_STATIC_WHILE_SET_AT_EXECUTE) verified (pixel={p:?})"))
}

fn test_query_pipeline_stats_graphics(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 16;
    const H: u32 = 16;
    let qheap = fx
        .device
        .create_query_heap(&D3d12QueryHeapDesc {
            heap_type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
            count: 2,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateQueryHeap(PIPELINE_STATISTICS) failed: {}", format_hresult(hr)))?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    let full = f32_slice_as_u32(&[-1.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &full, 0);

    fx.direct_list.begin_query(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0); // 2 triangles, 6 vertices, 16x16 = 256 pixels
    fx.direct_list.end_query(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    fx.direct_list.resolve_query_data(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, &rb, 0);
    fx.close_and_exec_direct(wd, "pipeline_stats_gfx")?;

    let raw = fx.read_readback_buffer(&rb, size_of::<D3d12QueryDataPipelineStatistics>())?;
    let mut stats = D3d12QueryDataPipelineStatistics::default();
    // SAFETY: `raw.len() == size_of::<D3d12QueryDataPipelineStatistics>()` and `stats` is POD.
    unsafe {
        ptr::copy_nonoverlapping(
            raw.as_ptr(),
            (&mut stats as *mut D3d12QueryDataPipelineStatistics).cast::<u8>(),
            raw.len(),
        );
    }
    if stats.ia_vertices != 6
        || stats.ia_primitives != 2
        || stats.vs_invocations != 6
        || stats.ps_invocations < 256
    {
        return Err(format!(
            "PipelineStatistics graphics mismatch: IA_V={} IA_P={} VS={} PS={} (exp 6, 2, 6, >=256)",
            stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
        ));
    }
    Ok(format!(
        "PipelineStatistics gfx verified (IA_V={}, IA_P={}, VS={}, PS={})",
        stats.ia_vertices, stats.ia_primitives, stats.vs_invocations, stats.ps_invocations
    ))
}

fn test_query_pipeline_stats_compute(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS: &str = r#"
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(8, 8, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        gOut[tid.y * 32 + tid.x] = tid.x + tid.y;
    }
    "#;
    let qheap = fx
        .device
        .create_query_heap(&D3d12QueryHeapDesc {
            heap_type: D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
            count: 2,
            node_mask: 0,
        })
        .map_err(|hr| format!("CreateQueryHeap(PIPELINE_STATISTICS) failed: {}", format_hresult(hr)))?;
    let uav = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        4096,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_pstats_8x8", HLSL_CS, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, uav.get_gpu_virtual_address());
    fx.direct_list.begin_query(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    fx.direct_list.dispatch(4, 2, 1); // 4*2*64 = 512 invocations
    fx.direct_list.end_query(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
    fx.direct_list.resolve_query_data(&qheap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, &rb, 0);
    fx.close_and_exec_direct(wd, "pipeline_stats_cs")?;

    let raw = fx.read_readback_buffer(&rb, size_of::<D3d12QueryDataPipelineStatistics>())?;
    let mut stats = D3d12QueryDataPipelineStatistics::default();
    // SAFETY: `raw.len() == size_of::<D3d12QueryDataPipelineStatistics>()` and `stats` is POD.
    unsafe {
        ptr::copy_nonoverlapping(
            raw.as_ptr(),
            (&mut stats as *mut D3d12QueryDataPipelineStatistics).cast::<u8>(),
            raw.len(),
        );
    }
    if stats.cs_invocations != 512 {
        return Err(format!(
            "PipelineStatistics compute mismatch: CSInvocations={} (expected 512)",
            stats.cs_invocations
        ));
    }
    Ok(format!("PipelineStatistics compute verified (CSInvocations={})", stats.cs_invocations))
}

fn test_copy_descriptors_scatter_gather_16(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Non-simple ID3D12Device::CopyDescriptors gathering 16 non-contiguous CPU-heap ranges
    // (even slots 0, 2, 4, ..., 30) into 16 contiguous shader-visible GPU-heap slots!
    const HLSL_CS_51: &str = r#"
    StructuredBuffer<uint> gSrc[16] : register(t0, space0);
    RWStructuredBuffer<uint> gOut : register(u0, space0);
    [numthreads(16, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint i = tid.x;
        // Static-unrolled switch avoids non-uniform indexing edge cases while exercising all 16 slots.
        uint v = 0;
        if      (i == 0)  v = gSrc[0][0];
        else if (i == 1)  v = gSrc[1][0];
        else if (i == 2)  v = gSrc[2][0];
        else if (i == 3)  v = gSrc[3][0];
        else if (i == 4)  v = gSrc[4][0];
        else if (i == 5)  v = gSrc[5][0];
        else if (i == 6)  v = gSrc[6][0];
        else if (i == 7)  v = gSrc[7][0];
        else if (i == 8)  v = gSrc[8][0];
        else if (i == 9)  v = gSrc[9][0];
        else if (i == 10) v = gSrc[10][0];
        else if (i == 11) v = gSrc[11][0];
        else if (i == 12) v = gSrc[12][0];
        else if (i == 13) v = gSrc[13][0];
        else if (i == 14) v = gSrc[14][0];
        else if (i == 15) v = gSrc[15][0];
        gOut[i] = v;
    }
    "#;
    let src_vals: Vec<u32> = (0..16u32).map(|i| 1000 + i * 37).collect();
    let up = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&src_vals))?;
    let src_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let out_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let mut src_starts = [D3d12CpuDescriptorHandle::default(); 16];
    let src_sizes = [1u32; 16];
    for (i, slot_handle) in src_starts.iter_mut().enumerate() {
        let cpu_slot = i * 2; // non-contiguous stride-2!
        let srv_desc = D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_UNKNOWN,
            view_dimension: D3D12_SRV_DIMENSION_BUFFER,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                buffer: D3d12BufferSrv {
                    first_element: i as u64,
                    num_elements: 1,
                    structure_byte_stride: 4,
                    flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        let handle = fx.csu_cpu_cpu(cpu_slot);
        fx.device.create_shader_resource_view(&src_buf, Some(&srv_desc), handle);
        *slot_handle = handle;
    }
    // Gather 16 scattered source ranges into 1 contiguous destination range at GPU heap slot 100
    let dst_starts = [fx.csu_gpu_cpu(100)];
    let dst_sizes = [16u32];
    fx.device.copy_descriptors(
        &dst_starts,
        Some(&dst_sizes),
        &src_starts,
        Some(&src_sizes),
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    );

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 16, 0)];
    let rs = fx.create_root_signature(
        &[
            root_param_table(&ranges, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_copy_desc_16", HLSL_CS_51, "main", "cs_5_1")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&src_buf, 0, &up, 0, 64);
    fx.direct_list.resource_barrier_transition(
        &src_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(100));
    fx.direct_list.set_compute_root_uav(1, out_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &out_buf, 0, 64);
    fx.close_and_exec_direct(wd, "copy_desc_scatter_16")?;

    let raw = fx.read_readback_buffer(&rb, 64)?;
    let got: &[u32] = bytemuck::cast_slice(&raw);
    if got != src_vals.as_slice() {
        return Err(format!("CopyDescriptors(16 non-contiguous) mismatch: got={got:?} exp={src_vals:?}"));
    }
    Ok("CopyDescriptors non-simple scatter/gather of 16 non-contiguous ranges verified".to_string())
}

fn test_clear_rtv_4_partial_rects(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rects = [
        D3d12Rect { left: 2, top: 2, right: 10, bottom: 10 },
        D3d12Rect { left: 22, top: 2, right: 30, bottom: 10 },
        D3d12Rect { left: 2, top: 22, right: 10, bottom: 30 },
        D3d12Rect { left: 22, top: 22, right: 30, bottom: 30 },
    ];

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[1.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_render_target_view_rects(fx.rtv_cpu(0), &[0.0, 1.0, 0.0, 1.0], &rects);
    fx.close_and_exec_direct(wd, "clear_rtv_4_rects")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for &(x, y) in &[(5, 5), (25, 5), (5, 25), (25, 25)] {
        expect_rgba_near(pixel_rgba(&pix, pitch, x, y), [0, 255, 0, 255], 2, "ClearRTV inside rect")?;
    }
    for &(x, y) in &[(0, 0), (16, 16), (16, 5), (5, 16)] {
        expect_rgba_near(pixel_rgba(&pix, pitch, x, y), [255, 0, 0, 255], 2, "ClearRTV outside rect")?;
    }
    Ok("ClearRenderTargetView with 4 partial pRects verified".to_string())
}

// ============================================================================
// 5. Extra Formats, Cubemaps, Compute & Complex Pipelines (31 tests)
// ============================================================================

fn test_compute_clear_uav_float(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 16;
    const H: u32 = 16;
    let tdesc = tex2d_desc(
        W,
        H,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        1,
        1,
        1,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    );
    let tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None)?;
    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        u: D3d12UavUnion {
            texture2d: D3d12Tex2dUav {
                mip_slice: 0,
                plane_slice: 0,
            },
        },
    };
    fx.device.create_unordered_access_view(&tex, None, Some(&uav_desc), fx.csu_cpu_cpu(40));
    fx.device.create_unordered_access_view(&tex, None, Some(&uav_desc), fx.csu_gpu_cpu(40));

    let clear_vals = [0.25f32, 0.5, 0.75, 1.0];
    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.clear_uav_float(fx.csu_gpu_gpu(40), fx.csu_cpu_cpu(40), &tex, &clear_vals);
    fx.close_and_exec_direct(wd, "clear_uav_float")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&tex, &tdesc, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, wd)?;
    let off = 8 * (lay.footprint.row_pitch as usize) + 8 * 16;
    let got: [f32; 4] = [
        f32::from_le_bytes([pix[off], pix[off + 1], pix[off + 2], pix[off + 3]]),
        f32::from_le_bytes([pix[off + 4], pix[off + 5], pix[off + 6], pix[off + 7]]),
        f32::from_le_bytes([pix[off + 8], pix[off + 9], pix[off + 10], pix[off + 11]]),
        f32::from_le_bytes([pix[off + 12], pix[off + 13], pix[off + 14], pix[off + 15]]),
    ];
    for c in 0..4 {
        if (got[c] - clear_vals[c]).abs() > 1e-4 {
            return Err(format!("ClearUnorderedAccessViewFloat mismatch: got={got:?} exp={clear_vals:?}"));
        }
    }
    Ok(format!("ClearUnorderedAccessViewFloat verified (texel={got:?})"))
}

fn render_solid_format(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    fmt: u32,
    ps_key: &'static str,
    ps_hlsl: &str,
    consts_u32: &[u32],
    stage: &str,
) -> Result<(Vec<u8>, usize), String> {
    const W: u32 = 16;
    const H: u32 = 16;
    let rt_desc = tex2d_desc(W, H, fmt, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, consts_u32.len() as u32, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl(ps_key, ps_hlsl, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, fmt))?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 0.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_32bit_constants(0, consts_u32, 0);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, stage)?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    Ok((pix, lay.footprint.row_pitch as usize))
}

fn test_fmt_r8_snorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let c = f32_slice_as_u32(&[-0.5, 0.0, 0.0, 1.0]);
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R8_SNORM,
        "ps_solid_const",
        HLSL_PS_SOLID_CONST,
        &c,
        "fmt_r8_snorm",
    )?;
    let v = pix[8 * pitch + 8] as i8;
    if (v as i32 - (-64)).abs() > 2 {
        return Err(format!("R8_SNORM mismatch: got {v}, expected ~-64"));
    }
    Ok(format!("R8_SNORM verified (val={v})"))
}

fn test_fmt_rgba8_snorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let c = f32_slice_as_u32(&[-0.5, 0.25, -0.75, 1.0]);
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R8G8B8A8_SNORM,
        "ps_solid_const",
        HLSL_PS_SOLID_CONST,
        &c,
        "fmt_rgba8_snorm",
    )?;
    let o = 8 * pitch + 8 * 4;
    let got = [pix[o] as i8, pix[o + 1] as i8, pix[o + 2] as i8, pix[o + 3] as i8];
    let exp = [-64i32, 32, -95, 127];
    for i in 0..4 {
        if (got[i] as i32 - exp[i]).abs() > 2 {
            return Err(format!("R8G8B8A8_SNORM mismatch: got={got:?} exp={exp:?}"));
        }
    }
    Ok(format!("R8G8B8A8_SNORM verified (val={got:?})"))
}

fn test_fmt_r16_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let c = f32_slice_as_u32(&[0.5, 0.0, 0.0, 1.0]);
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R16_UNORM,
        "ps_solid_const",
        HLSL_PS_SOLID_CONST,
        &c,
        "fmt_r16_unorm",
    )?;
    let o = 8 * pitch + 8 * 2;
    let v = u16::from_le_bytes([pix[o], pix[o + 1]]);
    if (v as i32 - 32768).abs() > 16 {
        return Err(format!("R16_UNORM mismatch: got {v}, expected ~32768"));
    }
    Ok(format!("R16_UNORM verified (val={v})"))
}

fn test_fmt_r16g16_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let c = f32_slice_as_u32(&[0.25, 0.75, 0.0, 1.0]);
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R16G16_UNORM,
        "ps_solid_const",
        HLSL_PS_SOLID_CONST,
        &c,
        "fmt_r16g16_unorm",
    )?;
    let o = 8 * pitch + 8 * 4;
    let r = u16::from_le_bytes([pix[o], pix[o + 1]]);
    let g = u16::from_le_bytes([pix[o + 2], pix[o + 3]]);
    if (r as i32 - 16384).abs() > 16 || (g as i32 - 49151).abs() > 16 {
        return Err(format!("R16G16_UNORM mismatch: got=({r}, {g}), exp=(~16384, ~49151)"));
    }
    Ok(format!("R16G16_UNORM verified (rg=({r}, {g}))"))
}

fn test_fmt_r16g16b16a16_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let c = f32_slice_as_u32(&[0.2, 0.4, 0.6, 0.8]);
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R16G16B16A16_UNORM,
        "ps_solid_const",
        HLSL_PS_SOLID_CONST,
        &c,
        "fmt_rgba16_unorm",
    )?;
    let o = 8 * pitch + 8 * 8;
    let got = [
        u16::from_le_bytes([pix[o], pix[o + 1]]),
        u16::from_le_bytes([pix[o + 2], pix[o + 3]]),
        u16::from_le_bytes([pix[o + 4], pix[o + 5]]),
        u16::from_le_bytes([pix[o + 6], pix[o + 7]]),
    ];
    let exp = [13107i32, 26214, 39321, 52428];
    for i in 0..4 {
        if (got[i] as i32 - exp[i]).abs() > 32 {
            return Err(format!("R16G16B16A16_UNORM mismatch: got={got:?} exp={exp:?}"));
        }
    }
    Ok(format!("R16G16B16A16_UNORM verified (rgba={got:?})"))
}

fn test_fmt_r16_uint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R16_UINT,
        "ps_uint_const",
        HLSL_PS_UINT_CONST,
        &[42069, 0, 0, 0],
        "fmt_r16_uint",
    )?;
    let o = 8 * pitch + 8 * 2;
    let v = u16::from_le_bytes([pix[o], pix[o + 1]]);
    if v != 42069 {
        return Err(format!("R16_UINT mismatch: got {v}, expected 42069"));
    }
    Ok(format!("R16_UINT exact verified (val={v})"))
}

fn test_fmt_r16g16b16a16_uint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    cbuffer CB : register(b0) { uint4 gVal; };
    uint4 main() : SV_Target0 { return gVal; }
    "#;
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R16G16B16A16_UINT,
        "ps_uint4_const",
        HLSL_PS,
        &[100, 2000, 30000, 65000],
        "fmt_rgba16_uint",
    )?;
    let o = 8 * pitch + 8 * 8;
    let got = [
        u16::from_le_bytes([pix[o], pix[o + 1]]),
        u16::from_le_bytes([pix[o + 2], pix[o + 3]]),
        u16::from_le_bytes([pix[o + 4], pix[o + 5]]),
        u16::from_le_bytes([pix[o + 6], pix[o + 7]]),
    ];
    if got != [100, 2000, 30000, 65000] {
        return Err(format!("R16G16B16A16_UINT mismatch: got={got:?}"));
    }
    Ok(format!("R16G16B16A16_UINT exact verified (val={got:?})"))
}

fn test_fmt_r32_sint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    cbuffer CB : register(b0) { int4 gVal; };
    int main() : SV_Target0 { return gVal.x; }
    "#;
    let expected: i32 = -123_456;
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R32_SINT,
        "ps_sint_const",
        HLSL_PS,
        &[expected as u32, 0, 0, 0],
        "fmt_r32_sint",
    )?;
    let o = 8 * pitch + 8 * 4;
    let got = i32::from_le_bytes([pix[o], pix[o + 1], pix[o + 2], pix[o + 3]]);
    if got != expected {
        return Err(format!("R32_SINT mismatch: got {got}, expected {expected}"));
    }
    Ok(format!("R32_SINT exact verified (val={got})"))
}

fn test_fmt_r32g32b32a32_sint(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    cbuffer CB : register(b0) { int4 gVal; };
    int4 main() : SV_Target0 { return gVal; }
    "#;
    let exp = [-1000i32, 2000, -300_000, 400_000];
    let c = [exp[0] as u32, exp[1] as u32, exp[2] as u32, exp[3] as u32];
    let (pix, pitch) = render_solid_format(
        fx,
        wd,
        DXGI_FORMAT_R32G32B32A32_SINT,
        "ps_sint4_const",
        HLSL_PS,
        &c,
        "fmt_rgba32_sint",
    )?;
    let o = 8 * pitch + 8 * 16;
    let got = [
        i32::from_le_bytes([pix[o], pix[o + 1], pix[o + 2], pix[o + 3]]),
        i32::from_le_bytes([pix[o + 4], pix[o + 5], pix[o + 6], pix[o + 7]]),
        i32::from_le_bytes([pix[o + 8], pix[o + 9], pix[o + 10], pix[o + 11]]),
        i32::from_le_bytes([pix[o + 12], pix[o + 13], pix[o + 14], pix[o + 15]]),
    ];
    if got != exp {
        return Err(format!("R32G32B32A32_SINT mismatch: got={got:?} exp={exp:?}"));
    }
    Ok(format!("R32G32B32A32_SINT exact verified (val={got:?})"))
}

fn test_fmt_b5g6r5_unorm(fx: &Dx12Fixture, wd: &WatchdogHandle) -> CaseOutcome {
    if fx.check_format_rtv_support(DXGI_FORMAT_B5G6R5_UNORM) {
        // Render (1.0, 0.5, 0.0) -> R5=31, G6=32, B5=0 => 0xFC00
        let c = f32_slice_as_u32(&[1.0, 0.5, 0.0, 1.0]);
        return match render_solid_format(
            fx,
            wd,
            DXGI_FORMAT_B5G6R5_UNORM,
            "ps_solid_const",
            HLSL_PS_SOLID_CONST,
            &c,
            "fmt_b5g6r5_rtv",
        ) {
            Ok((pix, pitch)) => {
                let o = 8 * pitch + 8 * 2;
                let packed = u16::from_le_bytes([pix[o], pix[o + 1]]);
                let r5 = (packed >> 11) & 0x1F;
                let g6 = (packed >> 5) & 0x3F;
                let b5 = packed & 0x1F;
                if r5 < 30 || (g6 as i32 - 32).abs() > 2 || b5 > 1 {
                    fx.fail(format!("B5G6R5_UNORM RTV mismatch: packed=0x{packed:04X} (r5={r5}, g6={g6}, b5={b5})"))
                } else {
                    fx.pass(format!("B5G6R5_UNORM RTV verified (packed=0x{packed:04X}, r5={r5}, g6={g6}, b5={b5})"))
                }
            }
            Err(e) => fx.fail(e),
        };
    }
    if !fx.check_format_srv_support(DXGI_FORMAT_B5G6R5_UNORM) {
        return CaseOutcome::Skip("DXGI_FORMAT_B5G6R5_UNORM neither RTV nor SRV supported".to_string());
    }
    // Fallback: upload B5G6R5_UNORM via CopyTextureRegion and sample into RGBA8 RT
    let run = || -> Result<String, String> {
        let tdesc = tex2d_desc(16, 16, DXGI_FORMAT_B5G6R5_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        let (lay, num_rows, _, total) = fx.device.get_copyable_footprints(&tdesc);
        let pitch = lay.footprint.row_pitch as usize;
        let mut buf = vec![0u8; total.max(256) as usize];
        let px = pack_rgb565(31, 32, 0).to_le_bytes();
        for r in 0..(num_rows as usize) {
            for x in 0..16usize {
                buf[r * pitch + x * 2] = px[0];
                buf[r * pitch + x * 2 + 1] = px[1];
            }
        }
        let up = fx.create_upload_buffer_with_bytes(&buf)?;
        let tex = fx.create_tex2d(&tdesc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
        let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let rt = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
        fx.device.create_shader_resource_view(&tex, None, fx.csu_gpu_cpu(0));
        fx.device.create_render_target_view(&rt, None, fx.rtv_cpu(0));
        let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
        let rs = fx.create_root_signature(
            &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
            &[static_point_sampler(0)],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        )?;
        let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
        let ps = fx.compile_hlsl("ps_sample_direct", HLSL_PS_SAMPLE_DIRECT, "main", "ps_5_0")?;
        let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
            &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
        ))?;
        let dst_loc = D3d12TextureCopyLocation {
            resource: tex.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
        };
        let src_loc = D3d12TextureCopyLocation {
            resource: up.as_ptr(),
            copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            u: D3d12TextureCopyLocationUnion { placed_footprint: lay },
        };
        fx.reset_direct()?;
        fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
        fx.direct_list.resource_barrier_transition(
            &tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
        fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
        fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
        fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
        fx.direct_list.set_graphics_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
        fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        fx.direct_list.draw_instanced(3, 1, 0, 0);
        fx.close_and_exec_direct(wd, "fmt_b5g6r5_srv")?;
        let (pix, rlay) = fx.readback_texture_subresource(&rt, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
        let p = pixel_rgba(&pix, rlay.footprint.row_pitch as usize, 8, 8);
        expect_rgba_near(p, [255, 130, 0, 255], 6, "B5G6R5_UNORM SRV")?;
        Ok(format!("B5G6R5_UNORM SRV verified (sampled={p:?})"))
    };
    match run() {
        Ok(n) => fx.pass(n),
        Err(e) => fx.fail(e),
    }
}

fn test_texture_cube_6_faces(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    TextureCube<float4> gCube : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        uint face = min((uint)(i.uv.x * 6.0), 5u);
        float3 dirs[6] = {
            float3( 1,  0,  0), float3(-1,  0,  0),
            float3( 0,  1,  0), float3( 0, -1,  0),
            float3( 0,  0,  1), float3( 0,  0, -1)
        };
        return gCube.SampleLevel(gSamp, dirs[face], 0);
    }
    "#;
    let face_colors: [[f32; 4]; 6] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 1.0, 1.0],
    ];
    let face_exp: [[u8; 4]; 6] = [
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [255, 255, 0, 255],
        [255, 0, 255, 255],
        [0, 255, 255, 255],
    ];
    let cube_desc = tex2d_desc(8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 6, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let cube_tex = fx.create_tex2d(&cube_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    for f in 0..6u32 {
        let rtv_desc = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            u: D3d12RtvUnion {
                texture2d_array: D3d12Tex2dArrayRtv {
                    mip_slice: 0,
                    first_array_slice: f,
                    array_size: 1,
                    plane_slice: 0,
                },
            },
        };
        fx.device.create_render_target_view(&cube_tex, Some(&rtv_desc), fx.rtv_cpu(f as usize + 1));
    }
    let srv_desc = D3d12ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            texture_cube: D3d12TexCubeSrv {
                most_detailed_mip: 0,
                mip_levels: 1,
                resource_min_lod_clamp: 0.0,
            },
        },
    };
    fx.device.create_shader_resource_view(&cube_tex, Some(&srv_desc), fx.csu_gpu_cpu(0));

    let rt_desc = tex2d_desc(48, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_tex_cube_6", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    for (f, col) in face_colors.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(f + 1), col, None);
    }
    fx.direct_list.resource_barrier_transition(
        &cube_tex,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.rs_set_viewports(&[viewport(48, 8)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(48, 8)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "texture_cube_6")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for (f, &exp) in face_exp.iter().enumerate() {
        let p = pixel_rgba(&pix, pitch, f * 8 + 4, 4);
        expect_rgba_near(p, exp, 2, &format!("TextureCube face {f}"))?;
    }
    Ok("TextureCube 6-face sampling (+X/-X/+Y/-Y/+Z/-Z) verified".to_string())
}

fn test_texture_cube_array_12_faces(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    TextureCubeArray<float4> gCubes : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        uint face = min((uint)(i.uv.x * 6.0), 5u);
        float cubeIdx = (i.uv.y < 0.5) ? 0.0 : 1.0;
        float3 dirs[6] = {
            float3( 1,  0,  0), float3(-1,  0,  0),
            float3( 0,  1,  0), float3( 0, -1,  0),
            float3( 0,  0,  1), float3( 0,  0, -1)
        };
        return gCubes.SampleLevel(gSamp, float4(dirs[face], cubeIdx), 0);
    }
    "#;
    let cube_desc = tex2d_desc(8, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 12, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let cube_tex = fx.create_tex2d(&cube_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    let mut exp = [[0u8; 4]; 12];
    let mut cols = [[0.0f32; 4]; 12];
    for f in 0..12usize {
        let r = ((f * 21 + 20) & 0xFF) as u8;
        let g = ((240 - f * 18) & 0xFF) as u8;
        let b = if f < 6 { 40u8 } else { 220u8 };
        exp[f] = [r, g, b, 255];
        cols[f] = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
        let rtv_desc = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            u: D3d12RtvUnion {
                texture2d_array: D3d12Tex2dArrayRtv {
                    mip_slice: 0,
                    first_array_slice: f as u32,
                    array_size: 1,
                    plane_slice: 0,
                },
            },
        };
        fx.device.create_render_target_view(&cube_tex, Some(&rtv_desc), fx.rtv_cpu(f + 1));
    }

    let srv_desc = D3d12ShaderResourceViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
        shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        u: D3d12SrvUnion {
            texture_cube_array: D3d12TexCubeArraySrv {
                most_detailed_mip: 0,
                mip_levels: 1,
                first_2d_array_face: 0,
                num_cubes: 2,
                resource_min_lod_clamp: 0.0,
            },
        },
    };
    fx.device.create_shader_resource_view(&cube_tex, Some(&srv_desc), fx.csu_gpu_cpu(0));

    let rt_desc = tex2d_desc(48, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_tex_cubearray_12", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    for (f, col) in cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(f + 1), col, None);
    }
    fx.direct_list.resource_barrier_transition(
        &cube_tex,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.rs_set_viewports(&[viewport(48, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(48, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "texture_cube_array_12")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    for cube in 0..2usize {
        for face in 0..6usize {
            let p = pixel_rgba(&pix, pitch, face * 8 + 4, cube * 8 + 4);
            expect_rgba_near(p, exp[cube * 6 + face], 3, &format!("CubeArray cube={cube} face={face}"))?;
        }
    }
    Ok("TextureCubeArray (2 cubes = 12 faces) verified".to_string())
}

fn test_compute_rwtexture3d(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS: &str = r#"
    RWTexture3D<float4> gVol : register(u0);
    [numthreads(4, 4, 4)]
    void main(uint3 tid : SV_DispatchThreadID) {
        gVol[tid] = float4(tid.x / 15.0, tid.y / 15.0, tid.z / 7.0, 1.0);
    }
    "#;
    let vol_desc = tex3d_desc(16, 16, 8, DXGI_FORMAT_R8G8B8A8_UNORM, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let vol = fx.create_tex2d(&vol_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None)?;
    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        view_dimension: D3D12_UAV_DIMENSION_TEXTURE3D,
        u: D3d12UavUnion {
            texture3d: D3d12Tex3dUav {
                mip_slice: 0,
                first_w_slice: 0,
                w_size: 8,
            },
        },
    };
    fx.device.create_unordered_access_view(&vol, None, Some(&uav_desc), fx.csu_gpu_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_rwtex3d_16x16x8", HLSL_CS, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.dispatch(4, 4, 2);
    fx.close_and_exec_direct(wd, "cs_rwtex3d")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&vol, &vol_desc, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let slice_pitch = pitch * (lay.footprint.height as usize);
    for &(x, y, z) in &[(0usize, 0usize, 0usize), (15, 0, 3), (7, 15, 7)] {
        let off = z * slice_pitch + y * pitch + x * 4;
        let got = [pix[off], pix[off + 1], pix[off + 2], pix[off + 3]];
        let exp = [
            ((x as f32 / 15.0) * 255.0).round() as u8,
            ((y as f32 / 15.0) * 255.0).round() as u8,
            ((z as f32 / 7.0) * 255.0).round() as u8,
            255,
        ];
        expect_rgba_near(got, exp, 2, &format!("RWTexture3D voxel ({x},{y},{z})"))?;
    }
    Ok("Compute RWTexture3D 16x16x8 write + 3-slice readback verified".to_string())
}

#[derive(Clone, Copy)]
enum InterlockedOp {
    Max,
    Min,
    Xor,
}

fn test_compute_interlocked_op(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
    op: InterlockedOp,
) -> Result<String, String> {
    const HLSL_MAX: &str = r#"
    StructuredBuffer<uint> gIn : register(t0);
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint prev;
        gOut.InterlockedMax(0, gIn[tid.x], prev);
    }
    "#;
    const HLSL_MIN: &str = r#"
    StructuredBuffer<uint> gIn : register(t0);
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint prev;
        gOut.InterlockedMin(0, gIn[tid.x], prev);
    }
    "#;
    const HLSL_XOR: &str = r#"
    StructuredBuffer<uint> gIn : register(t0);
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint prev;
        gOut.InterlockedXor(0, gIn[tid.x], prev);
    }
    "#;
    const N: usize = 1024;
    let inputs: Vec<u32> = (0..N as u32)
        .map(|i| i.wrapping_mul(0x9E37_79B9).wrapping_add(0x1357_2468) & 0x0FFF_FFFF)
        .collect();
    let (key, src, init_val, expected, label) = match op {
        InterlockedOp::Max => (
            "cs_ilock_max",
            HLSL_MAX,
            0u32,
            *inputs.iter().max().unwrap_or(&0),
            "InterlockedMax",
        ),
        InterlockedOp::Min => (
            "cs_ilock_min",
            HLSL_MIN,
            u32::MAX,
            *inputs.iter().min().unwrap_or(&0),
            "InterlockedMin",
        ),
        InterlockedOp::Xor => (
            "cs_ilock_xor",
            HLSL_XOR,
            0u32,
            inputs.iter().fold(0u32, |acc, &x| acc ^ x),
            "InterlockedXor",
        ),
    };

    let up_in = fx.create_upload_buffer_with_bytes(bytemuck::cast_slice(&inputs))?;
    let in_buf = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, (N * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let up_init = fx.create_upload_buffer_with_bytes(&init_val.to_le_bytes())?;
    let out_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let rs = fx.create_root_signature(
        &[
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_SRV, 0, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl(key, src, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&in_buf, 0, &up_in, 0, (N * 4) as u64);
    fx.direct_list.copy_buffer_region(&out_buf, 0, &up_init, 0, 4);
    fx.direct_list.resource_barrier_transition(
        &in_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_srv(0, in_buf.get_gpu_virtual_address());
    fx.direct_list.set_compute_root_uav(1, out_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch((N / 64) as u32, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &out_buf, 0, 4);
    fx.close_and_exec_direct(wd, label)?;

    let raw = fx.read_readback_buffer(&rb, 4)?;
    let got = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if got != expected {
        return Err(format!("{label} mismatch: got 0x{got:08X} exp 0x{expected:08X}"));
    }
    Ok(format!("{label} across {N} threads verified (0x{got:08X})"))
}

fn test_compute_interlocked_cas(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 256 threads perform CAS loop: atomically add (tid.x + 1) using InterlockedCompareExchange.
    // Expected sum = 256 * 257 / 2 = 32896.
    const HLSL_CS: &str = r#"
    RWByteAddressBuffer gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint addVal = tid.x + 1u;
        uint cur = gOut.Load(0);
        [allow_uav_condition]
        for (uint guard = 0; guard < 1024; ++guard) {
            uint orig;
            gOut.InterlockedCompareExchange(0, cur, cur + addVal, orig);
            if (orig == cur) break;
            cur = orig;
        }
    }
    "#;
    let up_zero = fx.create_upload_buffer_with_bytes(&0u32.to_le_bytes())?;
    let out_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_ilock_cas", HLSL_CS, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&out_buf, 0, &up_zero, 0, 4);
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_uav(0, out_buf.get_gpu_virtual_address());
    fx.direct_list.dispatch(4, 1, 1); // 256 threads
    fx.direct_list.resource_barrier_transition(
        &out_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &out_buf, 0, 4);
    fx.close_and_exec_direct(wd, "interlocked_cas")?;

    let raw = fx.read_readback_buffer(&rb, 4)?;
    let got = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if got != 32896 {
        return Err(format!("InterlockedCompareExchange CAS sum mismatch: got {got}, expected 32896"));
    }
    Ok(format!("InterlockedCompareExchange 256-thread CAS sum verified ({got})"))
}

fn test_compute_typed_rwbuffer_float4(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS: &str = r#"
    RWBuffer<float4> gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        float f = (float)tid.x;
        gOut[tid.x] = float4(f, f * 2.0, f * 0.5, 1.0);
    }
    "#;
    const N: u32 = 64;
    let bytes = (N * 16) as u64;
    let uav_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, bytes, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        u: D3d12UavUnion {
            buffer: D3d12BufferUav {
                first_element: 0,
                num_elements: N,
                structure_byte_stride: 0, // typed buffer!
                counter_offset_in_bytes: 0,
                flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    fx.device.create_unordered_access_view(&uav_buf, None, Some(&uav_desc), fx.csu_gpu_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_typed_rwbuf_f4", HLSL_CS, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.dispatch(1, 1, 1);
    fx.direct_list.resource_barrier_transition(
        &uav_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb, 0, &uav_buf, 0, bytes);
    fx.close_and_exec_direct(wd, "typed_rwbuf_f4")?;

    let raw = fx.read_readback_buffer(&rb, bytes as usize)?;
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    for i in 0..(N as usize) {
        let f = i as f32;
        let got = &floats[i * 4..i * 4 + 4];
        if (got[0] - f).abs() > 1e-4
            || (got[1] - f * 2.0).abs() > 1e-4
            || (got[2] - f * 0.5).abs() > 1e-4
            || (got[3] - 1.0).abs() > 1e-4
        {
            return Err(format!("Typed RWBuffer<float4> mismatch at [{i}]: got={got:?}"));
        }
    }
    Ok(format!("Typed RWBuffer<float4> ({N} elements) verified"))
}

fn test_compute_uav_counter_increment(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_CS: &str = r#"
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(64, 1, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        uint slot = gOut.IncrementCounter();
        gOut[slot] = 0xA000u + tid.x;
    }
    "#;
    const N: u32 = 128;
    let data_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        (N * 4) as u64,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let cnt_buf = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let up_zero = fx.create_upload_buffer_with_bytes(&0u32.to_le_bytes())?;
    let rb_data = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, (N * 4) as u64, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let rb_cnt = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    let uav_desc = D3d12UnorderedAccessViewDesc {
        format: DXGI_FORMAT_UNKNOWN,
        view_dimension: D3D12_UAV_DIMENSION_BUFFER,
        u: D3d12UavUnion {
            buffer: D3d12BufferUav {
                first_element: 0,
                num_elements: N,
                structure_byte_stride: 4,
                counter_offset_in_bytes: 0,
                flags: D3D12_BUFFER_UAV_FLAG_NONE,
            },
        },
    };
    fx.device.create_unordered_access_view(&data_buf, Some(&cnt_buf), Some(&uav_desc), fx.csu_gpu_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_ALL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_uav_counter_inc", HLSL_CS, "main", "cs_5_0")?;
    let pso = fx.create_compute_pso(&rs, &cs)?;

    fx.reset_direct()?;
    fx.direct_list.copy_buffer_region(&cnt_buf, 0, &up_zero, 0, 4);
    fx.direct_list.resource_barrier_transition(
        &cnt_buf,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.dispatch(2, 1, 1); // 128 threads
    fx.direct_list.resource_barrier_transition(
        &data_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.resource_barrier_transition(
        &cnt_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fx.direct_list.copy_buffer_region(&rb_data, 0, &data_buf, 0, (N * 4) as u64);
    fx.direct_list.copy_buffer_region(&rb_cnt, 0, &cnt_buf, 0, 4);
    fx.close_and_exec_direct(wd, "uav_counter_inc")?;

    let cnt_raw = fx.read_readback_buffer(&rb_cnt, 4)?;
    let cnt = u32::from_le_bytes([cnt_raw[0], cnt_raw[1], cnt_raw[2], cnt_raw[3]]);
    if cnt != N {
        return Err(format!("UAV IncrementCounter counter mismatch: got {cnt}, expected {N}"));
    }
    let data_raw = fx.read_readback_buffer(&rb_data, (N * 4) as usize)?;
    let vals: &[u32] = bytemuck::cast_slice(&data_raw);
    let mut seen = [false; N as usize];
    for &v in vals {
        let idx = v.wrapping_sub(0xA000) as usize;
        if idx >= N as usize || seen[idx] {
            return Err(format!("UAV IncrementCounter duplicate/invalid slot entry 0x{v:08X}"));
        }
        seen[idx] = true;
    }
    Ok(format!("UAV IncrementCounter verified (counter={cnt}, all {N} unique entries present)"))
}

fn test_ps_ddx_ddy_derivatives(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        float dx = abs(ddx(i.uv.x)) * 32.0; // 64px wide -> 1/64 * 32 = 0.5
        float dy = abs(ddy(i.uv.y)) * 64.0; // 64px tall -> 1/64 * 64 = 1.0
        return float4(dx, dy, 0.25, 1.0);
    }
    "#;
    const W: u32 = 64;
    const H: u32 = 64;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_ddx_ddy", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "ps_ddx_ddy")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 32, 32);
    expect_rgba_near(p, [128, 255, 64, 255], 4, "PS ddx/ddy derivatives")?;
    Ok(format!("PS ddx/ddy screen-space derivatives verified (pixel={p:?})"))
}

fn test_ps_sample_grad_mips(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    Texture2D<float4> gTex : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        // 16x16 texture: grad = 1/16 -> mip0, 2/16 -> mip1, 4/16 -> mip2, 8/16 -> mip3
        float g = (i.uv.x < 0.5)
            ? ((i.uv.y < 0.5) ? (1.0 / 16.0) : (4.0 / 16.0))
            : ((i.uv.y < 0.5) ? (2.0 / 16.0) : (8.0 / 16.0));
        return gTex.SampleGrad(gSamp, float2(0.5, 0.5), float2(g, 0.0), float2(0.0, g));
    }
    "#;
    let mip_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 4, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let mip_tex = fx.create_tex2d(&mip_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let mip_cols: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0],
    ];
    for m in 0..4u32 {
        let rtv_desc = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            u: D3d12RtvUnion {
                texture2d: D3d12Tex2dRtv { mip_slice: m, plane_slice: 0 },
            },
        };
        fx.device.create_render_target_view(&mip_tex, Some(&rtv_desc), fx.rtv_cpu(m as usize + 1));
    }
    fx.device.create_shader_resource_view(&mip_tex, None, fx.csu_gpu_cpu(0));

    let rt_desc = tex2d_desc(32, 32, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sample_grad_4mips", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    for (m, col) in mip_cols.iter().enumerate() {
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(m + 1), col, None);
    }
    fx.direct_list.resource_barrier_transition(
        &mip_tex,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.rs_set_viewports(&[viewport(32, 32)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(32, 32)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "ps_sample_grad")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 8), [255, 0, 0, 255], 2, "SampleGrad mip0")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 8), [0, 255, 0, 255], 2, "SampleGrad mip1")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 8, 24), [0, 0, 255, 255], 2, "SampleGrad mip2")?;
    expect_rgba_near(pixel_rgba(&pix, pitch, 24, 24), [255, 255, 0, 255], 2, "SampleGrad mip3")?;
    Ok("PS SampleGrad explicit-gradient 4-mip selection verified".to_string())
}

fn test_ps_gather_red(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 2x2 RGBA8 texture: (0,0)=51, (1,0)=102, (0,1)=153, (1,1)=204.
    // D3D12 GatherRed at (0.5, 0.5) returns (-,+)=153, (+,+)=204, (+,-)=102, (-,-)=51 in (x,y,z,w)!
    const HLSL_PS: &str = r#"
    Texture2D<float4> gTex : register(t0);
    SamplerState gSamp : register(s0);
    float4 main() : SV_Target0 {
        return gTex.GatherRed(gSamp, float2(0.5, 0.5));
    }
    "#;
    let src_desc = tex2d_desc(2, 2, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
    let (lay, _, _, total) = fx.device.get_copyable_footprints(&src_desc);
    let pitch = lay.footprint.row_pitch as usize;
    let mut up_bytes = vec![0u8; total.max(512) as usize];
    // row 0: (0,0)=51, (1,0)=102
    up_bytes[0..4].copy_from_slice(&[51, 0, 0, 255]);
    up_bytes[4..8].copy_from_slice(&[102, 0, 0, 255]);
    // row 1: (0,1)=153, (1,1)=204
    up_bytes[pitch..pitch + 4].copy_from_slice(&[153, 0, 0, 255]);
    up_bytes[pitch + 4..pitch + 8].copy_from_slice(&[204, 0, 0, 255]);

    let up = fx.create_upload_buffer_with_bytes(&up_bytes)?;
    let src_tex = fx.create_tex2d(&src_desc, D3D12_RESOURCE_STATE_COPY_DEST, None)?;
    let rt_desc = tex2d_desc(16, 16, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_shader_resource_view(&src_tex, None, fx.csu_gpu_cpu(0));
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let ranges = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs = fx.create_root_signature(
        &[root_param_table(&ranges, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_gather_red", HLSL_PS, "main", "ps_5_0")?;
    let pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    let dst_loc = D3d12TextureCopyLocation {
        resource: src_tex.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        u: D3d12TextureCopyLocationUnion { subresource_index: 0 },
    };
    let src_loc = D3d12TextureCopyLocation {
        resource: up.as_ptr(),
        copy_type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        u: D3d12TextureCopyLocationUnion { placed_footprint: lay },
    };

    fx.reset_direct()?;
    fx.direct_list.copy_texture_region(&dst_loc, 0, 0, 0, &src_loc, None);
    fx.direct_list.resource_barrier_transition(
        &src_tex,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.rs_set_viewports(&[viewport(16, 16)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(16, 16)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "ps_gather_red")?;

    let (pix, rlay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, rlay.footprint.row_pitch as usize, 8, 8);
    expect_rgba_near(p, [153, 204, 102, 51], 2, "PS GatherRed 4-texel swizzle")?;
    Ok(format!("PS GatherRed verified (gathered={p:?})"))
}

fn test_msaa_4x_alpha_to_coverage(fx: &Dx12Fixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fx.check_msaa_support(DXGI_FORMAT_R8G8B8A8_UNORM, 4) {
        return CaseOutcome::Skip("4x MSAA R8G8B8A8_UNORM not supported".to_string());
    }
    let run = || -> Result<String, String> {
        const W: u32 = 16;
        const H: u32 = 16;
        let ms_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let rs_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        let ms_tex = fx.create_tex2d(&ms_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
        let res_tex = fx.create_tex2d(&rs_desc, D3D12_RESOURCE_STATE_RESOLVE_DEST, None)?;
        let rtv_ms = D3d12RenderTargetViewDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM,
            view_dimension: D3D12_RTV_DIMENSION_TEXTURE2DMS,
            u: D3d12RtvUnion {
                texture2d: D3d12Tex2dRtv { mip_slice: 0, plane_slice: 0 },
            },
        };
        fx.device.create_render_target_view(&ms_tex, Some(&rtv_ms), fx.rtv_cpu(0));

        let rs = fx.create_root_signature(
            &[root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)],
            &[],
            D3D12_ROOT_SIGNATURE_FLAG_NONE,
        )?;
        let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
        let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
        let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
        pdesc.sample_desc = DxgiSampleDesc { count: 4, quality: 0 };
        pdesc.blend_state.alpha_to_coverage_enable = 1;
        pdesc.rasterizer_state.multisample_enable = 1;
        let pso = fx.create_graphics_pso(&pdesc)?;

        fx.reset_direct()?;
        fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
        fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
        fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
        fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
        fx.direct_list.set_graphics_root_signature(&rs);
        fx.direct_list.set_pipeline_state(&pso);
        let white_half_a = f32_slice_as_u32(&[1.0, 1.0, 1.0, 0.5]);
        fx.direct_list.set_graphics_root_32bit_constants(0, &white_half_a, 0);
        fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        fx.direct_list.draw_instanced(3, 1, 0, 0);
        fx.direct_list.resource_barrier_transition(
            &ms_tex,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RESOLVE_SOURCE,
        );
        fx.direct_list.resolve_subresource(&res_tex, 0, &ms_tex, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        fx.close_and_exec_direct(wd, "msaa4x_a2c")?;

        let (pix, lay) =
            fx.readback_texture_subresource(&res_tex, &rs_desc, 0, D3D12_RESOURCE_STATE_RESOLVE_DEST, wd)?;
        let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
        if p[0] < 50 || p[0] > 205 || p[1] < 50 || p[1] > 205 {
            return Err(format!(
                "MSAA 4x AlphaToCoverageEnable expected partial coverage (~128), got {p:?}"
            ));
        }
        Ok(format!("MSAA 4x AlphaToCoverageEnable (alpha=0.5 -> resolved={p:?}) verified"))
    };
    match run() {
        Ok(n) => fx.pass(n),
        Err(e) => fx.fail(e),
    }
}

fn test_ps_sv_is_front_face(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_VS: &str = r#"
    float4 main(uint vid : SV_VertexID) : SV_Position {
        // Left half: CW (front face in D3D default FrontCounterClockwise=FALSE)
        // Right half: CCW (back face)
        float2 p[6] = {
            float2(-1.0, -1.0), float2(-1.0, 1.0), float2(0.0, 1.0),
            float2( 0.0, -1.0), float2( 1.0, 1.0), float2(0.0, 1.0)
        };
        return float4(p[vid % 6], 0.5, 1.0);
    }
    "#;
    const HLSL_PS: &str = r#"
    float4 main(bool isFront : SV_IsFrontFace) : SV_Target0 {
        return isFront ? float4(0.0, 1.0, 0.0, 1.0) : float4(1.0, 0.0, 0.0, 1.0);
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_front_back_tris", HLSL_VS, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_sv_is_front_face", HLSL_PS, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.rasterizer_state.cull_mode = D3D12_CULL_MODE_NONE;
    pdesc.rasterizer_state.front_counter_clockwise = 0;
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, "sv_is_front_face")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let front = pixel_rgba(&pix, pitch, 4, 8); // inside left CW tri
    let back = pixel_rgba(&pix, pitch, 20, 8); // inside right CCW tri
    expect_rgba_near(front, [0, 255, 0, 255], 2, "SV_IsFrontFace=true")?;
    expect_rgba_near(back, [255, 0, 0, 255], 2, "SV_IsFrontFace=false")?;
    Ok(format!("SV_IsFrontFace verified (front={front:?}, back={back:?})"))
}

fn test_4_viewports_4_scissors(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // 4 viewports (quadrants) + 4 scissor rects each clipping the RIGHT half of its quadrant!
    const HLSL_VS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    VSOut main(uint vid : SV_VertexID) { VSOut o; o.dummy = vid; return o; }
    "#;
    const HLSL_GS: &str = r#"
    struct VSOut { uint dummy : TEXCOORD0; };
    struct GSOut {
        float4 pos   : SV_Position;
        float4 color : COLOR0;
        uint   vpIdx : SV_ViewportArrayIndex;
    };
    [maxvertexcount(12)]
    void main(point VSOut inp[1], inout TriangleStream<GSOut> triStream) {
        float4 cols[4] = {
            float4(1, 0, 0, 1), float4(0, 1, 0, 1),
            float4(0, 0, 1, 1), float4(1, 1, 0, 1)
        };
        float2 verts[3] = { float2(-1, -1), float2(-1, 3), float2(3, -1) };
        [unroll]
        for (uint s = 0; s < 4; ++s) {
            [unroll]
            for (uint v = 0; v < 3; ++v) {
                GSOut o;
                o.pos = float4(verts[v], 0.5, 1.0);
                o.color = cols[s];
                o.vpIdx = s;
                triStream.Append(o);
            }
            triStream.RestartStrip();
        }
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_gs_dummy_pt", HLSL_VS, "main", "vs_5_0")?;
    let gs = fx.compile_hlsl("gs_4vp_4sc", HLSL_GS, "main", "gs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.gs = gs.bytecode();
    pdesc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
    let pso = fx.create_graphics_pso(&pdesc)?;

    let vps = [
        D3d12Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 16.0, top_left_y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 0.0, top_left_y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
        D3d12Viewport { top_left_x: 16.0, top_left_y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
    ];
    // Each scissor only covers the LEFT 8px of its 16px viewport!
    let scs = [
        D3d12Rect { left: 0, top: 0, right: 8, bottom: 16 },
        D3d12Rect { left: 16, top: 0, right: 24, bottom: 16 },
        D3d12Rect { left: 0, top: 16, right: 8, bottom: 32 },
        D3d12Rect { left: 16, top: 16, right: 24, bottom: 32 },
    ];

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&vps);
    fx.direct_list.rs_set_scissor_rects(&scs);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
    fx.direct_list.draw_instanced(1, 1, 0, 0);
    fx.close_and_exec_direct(wd, "4vp_4sc")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let checks = [
        (4, 8, 12, 8, [255, 0, 0, 255], "VP0"),
        (20, 8, 28, 8, [0, 255, 0, 255], "VP1"),
        (4, 24, 12, 24, [0, 0, 255, 255], "VP2"),
        (20, 24, 28, 24, [255, 255, 0, 255], "VP3"),
    ];
    for (ix, iy, ox, oy, col, name) in checks {
        expect_rgba_near(pixel_rgba(&pix, pitch, ix, iy), col, 2, &format!("{name} inside scissor"))?;
        expect_rgba_near(pixel_rgba(&pix, pitch, ox, oy), [0, 0, 0, 255], 2, &format!("{name} clipped by scissor"))?;
    }
    Ok("4 simultaneous viewports + 4 independent scissor rects verified".to_string())
}

fn test_depth_clip_disabled(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Draw z=1.5 quad: with DepthClipEnable=1 (left half) it is clipped; with DepthClipEnable=0 (right half) it clamps and renders!
    const W: u32 = 32;
    const H: u32 = 16;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 12, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_rect_const", HLSL_VS_RECT_CONST, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_color_in", HLSL_PS_COLOR_IN, "main", "ps_5_0")?;

    let mut d_clip_on = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    d_clip_on.rasterizer_state.depth_clip_enable = 1;
    let pso_clip_on = fx.create_graphics_pso(&d_clip_on)?;

    let mut d_clip_off = d_clip_on;
    d_clip_off.rasterizer_state.depth_clip_enable = 0;
    let pso_clip_off = fx.create_graphics_pso(&d_clip_off)?;

    fx.reset_direct()?;
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Left half with DepthClipEnable=TRUE at z=1.5 -> CLIPPED (stays blue)
    fx.direct_list.set_pipeline_state(&pso_clip_on);
    let left_z15 = f32_slice_as_u32(&[-1.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.5, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &left_z15, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Right half with DepthClipEnable=FALSE at z=1.5 -> CLAMPED & DRAWN (green)
    fx.direct_list.set_pipeline_state(&pso_clip_off);
    let right_z15 = f32_slice_as_u32(&[0.0, -1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.5, 0.0, 0.0, 0.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &right_z15, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);
    fx.close_and_exec_direct(wd, "depth_clip_off")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let left = pixel_rgba(&pix, pitch, 8, 8);
    let right = pixel_rgba(&pix, pitch, 24, 8);
    expect_rgba_near(left, [0, 0, 255, 255], 2, "DepthClip=TRUE z=1.5 clipped")?;
    expect_rgba_near(right, [0, 255, 0, 255], 2, "DepthClip=FALSE z=1.5 clamped")?;
    Ok(format!("DepthClipEnable=FALSE (depth clamp) verified (clipped={left:?}, clamped={right:?})"))
}

fn test_dual_source_blend(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const HLSL_PS: &str = r#"
    struct PSOut {
        float4 c0 : SV_Target0;
        float4 c1 : SV_Target1;
    };
    PSOut main() {
        PSOut o;
        o.c0 = float4(0.1, 0.2, 0.3, 1.0);
        o.c1 = float4(0.5, 0.5, 0.5, 1.0);
        return o;
    }
    "#;
    const W: u32 = 16;
    const H: u32 = 16;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(&[], &[], D3D12_ROOT_SIGNATURE_FLAG_NONE)?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_dual_src_blend", HLSL_PS, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.blend_state.render_target[0] = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_ONE,
        dest_blend: D3D12_BLEND_SRC1_COLOR,
        blend_op: D3D12_BLEND_OP_ADD,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ZERO,
        blend_op_alpha: D3D12_BLEND_OP_ADD,
        ..D3d12RenderTargetBlendDesc::default()
    };
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    // dst = (0.8, 0.6, 0.4, 1.0) => c0 + dst * c1 = (0.5, 0.5, 0.5, 1.0) => (128, 128, 128, 255)
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.8, 0.6, 0.4, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "dual_src_blend")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
    expect_rgba_near(p, [128, 128, 128, 255], 3, "Dual-source blend (ONE + SRC1_COLOR)")?;
    Ok(format!("Dual-source blend (SV_Target0 + dst*SV_Target1) verified (pixel={p:?})"))
}

fn test_blend_factor_constant(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    const W: u32 = 16;
    const H: u32 = 16;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));

    let rs = fx.create_root_signature(
        &[root_param_constants(0, 4, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_solid_const", HLSL_PS_SOLID_CONST, "main", "ps_5_0")?;
    let mut pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(&rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM);
    pdesc.blend_state.render_target[0] = D3d12RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: D3D12_BLEND_BLEND_FACTOR,
        dest_blend: D3D12_BLEND_INV_BLEND_FACTOR,
        blend_op: D3D12_BLEND_OP_ADD,
        src_blend_alpha: D3D12_BLEND_ONE,
        dest_blend_alpha: D3D12_BLEND_ZERO,
        blend_op_alpha: D3D12_BLEND_OP_ADD,
        ..D3d12RenderTargetBlendDesc::default()
    };
    let pso = fx.create_graphics_pso(&pdesc)?;

    fx.reset_direct()?;
    // dst = (0, 0, 1, 1), src = (1, 1, 0, 1), factor = (0.25, 0.75, 0.5, 1.0)
    // result = src*f + dst*(1-f) = (0.25, 0.75, 0.5, 1.0) => (64, 191, 128, 255)
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0)], None);
    fx.direct_list.om_set_blend_factor(&[0.25, 0.75, 0.5, 1.0]);
    fx.direct_list.set_graphics_root_signature(&rs);
    fx.direct_list.set_pipeline_state(&pso);
    let src = f32_slice_as_u32(&[1.0, 1.0, 0.0, 1.0]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &src, 0);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "blend_factor")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&rt_tex, &rt_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let p = pixel_rgba(&pix, lay.footprint.row_pitch as usize, 8, 8);
    expect_rgba_near(p, [64, 191, 128, 255], 3, "OMSetBlendFactor")?;
    Ok(format!("OMSetBlendFactor (BLEND_FACTOR / INV_BLEND_FACTOR) verified (pixel={p:?})"))
}

fn test_deferred_gbuffer_lighting_tonemap(fx: &Dx12Fixture, wd: &WatchdogHandle) -> Result<String, String> {
    // Full 3-pass AAA Deferred Pipeline:
    //   Pass 1 (G-Buffer): 3 MRTs (Albedo RGBA8, Normal RGBA16F, WorldPos RGBA16F) + D32F depth
    //   Pass 2 (Compute Lighting): reads all 3 G-Buffer SRVs + Depth SRV -> HDR RGBA16F UAV
    //   Pass 3 (Post-Process Tonemap): Reinhard c/(1+c) -> LDR RGBA8 RT -> readback + CRC!
    const HLSL_GBUF_VS: &str = r#"
    cbuffer ObjCB : register(b0) {
        float4 gRect;   // minX, minY, maxX, maxY
        float4 gAlbedo;
        float4 gNormal; // xyz = normal, w = z depth
        float4 gWPos;
    };
    struct VSOut {
        float4 pos    : SV_Position;
        float4 albedo : TEXCOORD0;
        float4 normal : TEXCOORD1;
        float4 wpos   : TEXCOORD2;
    };
    VSOut main(uint vid : SV_VertexID) {
        float2 c[6] = {
            float2(gRect.x, gRect.y), float2(gRect.x, gRect.w), float2(gRect.z, gRect.w),
            float2(gRect.x, gRect.y), float2(gRect.z, gRect.w), float2(gRect.z, gRect.y)
        };
        VSOut o;
        o.pos = float4(c[vid % 6], gNormal.w, 1.0);
        o.albedo = gAlbedo;
        o.normal = float4(gNormal.xyz, 1.0);
        o.wpos = gWPos;
        return o;
    }
    "#;
    const HLSL_GBUF_PS: &str = r#"
    struct VSOut {
        float4 pos    : SV_Position;
        float4 albedo : TEXCOORD0;
        float4 normal : TEXCOORD1;
        float4 wpos   : TEXCOORD2;
    };
    struct GOut {
        float4 albedo : SV_Target0;
        float4 normal : SV_Target1;
        float4 wpos   : SV_Target2;
    };
    GOut main(VSOut i) {
        GOut o;
        o.albedo = i.albedo;
        o.normal = i.normal;
        o.wpos = i.wpos;
        return o;
    }
    "#;
    const HLSL_LIGHT_CS: &str = r#"
    Texture2D<float4> gAlbedo : register(t0);
    Texture2D<float4> gNormal : register(t1);
    Texture2D<float4> gWPos   : register(t2);
    Texture2D<float>  gDepth  : register(t3);
    RWTexture2D<float4> gHdr  : register(u0);
    [numthreads(8, 8, 1)]
    void main(uint3 tid : SV_DispatchThreadID) {
        float3 alb = gAlbedo.Load(int3(tid.xy, 0)).rgb;
        float3 nrm = normalize(gNormal.Load(int3(tid.xy, 0)).xyz);
        float  dep = gDepth.Load(int3(tid.xy, 0));
        float3 wpos = gWPos.Load(int3(tid.xy, 0)).xyz;
        float3 lightDir = normalize(float3(0.6, 0.8, 0.0));
        float ndotl = saturate(dot(nrm, lightDir));
        // Subtle depth/wpos sanity participation (0 when valid)
        float atten = (dep < 0.99 && length(wpos) >= 0.0) ? 1.0 : 0.0;
        float3 hdr = alb * (0.25 + 4.0 * ndotl) * atten;
        gHdr[tid.xy] = float4(hdr, 1.0);
    }
    "#;
    const HLSL_TONEMAP_PS: &str = r#"
    Texture2D<float4> gHdr : register(t0);
    SamplerState gSamp : register(s0);
    struct PSIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
    float4 main(PSIn i) : SV_Target0 {
        float3 c = gHdr.SampleLevel(gSamp, i.uv, 0).rgb;
        float3 ldr = c / (1.0 + c);
        return float4(ldr, 1.0);
    }
    "#;
    const W: u32 = 32;
    const H: u32 = 32;

    let alb_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let f16_desc = tex2d_desc(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let ds_desc = tex2d_desc(W, H, DXGI_FORMAT_R32_TYPELESS, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let hdr_desc = tex2d_desc(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    let g_alb = fx.create_tex2d(&alb_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let g_nrm = fx.create_tex2d(&f16_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let g_pos = fx.create_tex2d(&f16_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;
    let ds_cv = clear_value_ds(DXGI_FORMAT_D32_FLOAT, 1.0, 0);
    let g_dep = fx.create_tex2d(&ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, Some(&ds_cv))?;
    let hdr_tex = fx.create_tex2d(&hdr_desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None)?;
    let ldr_tex = fx.create_tex2d(&alb_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None)?;

    // RTVs: 0=alb, 1=nrm, 2=pos, 3=ldr
    fx.device.create_render_target_view(&g_alb, None, fx.rtv_cpu(0));
    fx.device.create_render_target_view(&g_nrm, None, fx.rtv_cpu(1));
    fx.device.create_render_target_view(&g_pos, None, fx.rtv_cpu(2));
    fx.device.create_render_target_view(&ldr_tex, None, fx.rtv_cpu(3));
    fx.device.create_depth_stencil_view(
        &g_dep,
        Some(&D3d12DepthStencilViewDesc {
            format: DXGI_FORMAT_D32_FLOAT,
            view_dimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            flags: D3D12_DSV_FLAG_NONE,
            u: D3d12DsvUnion { texture2d: D3d12Tex2dDsv { mip_slice: 0 } },
        }),
        fx.dsv_cpu(0),
    );

    // CSU heap slots: 0..3 = G-Buffer SRVs, 4 = HDR UAV, 5 = HDR SRV
    fx.device.create_shader_resource_view(&g_alb, None, fx.csu_gpu_cpu(0));
    fx.device.create_shader_resource_view(&g_nrm, None, fx.csu_gpu_cpu(1));
    fx.device.create_shader_resource_view(&g_pos, None, fx.csu_gpu_cpu(2));
    fx.device.create_shader_resource_view(
        &g_dep,
        Some(&D3d12ShaderResourceViewDesc {
            format: DXGI_FORMAT_R32_FLOAT,
            view_dimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            u: D3d12SrvUnion {
                texture2d: D3d12Tex2dSrv {
                    most_detailed_mip: 0,
                    mip_levels: 1,
                    plane_slice: 0,
                    resource_min_lod_clamp: 0.0,
                },
            },
        }),
        fx.csu_gpu_cpu(3),
    );
    fx.device.create_unordered_access_view(&hdr_tex, None, None, fx.csu_gpu_cpu(4));
    fx.device.create_shader_resource_view(&hdr_tex, None, fx.csu_gpu_cpu(5));

    // Pass 1 PSO (3 MRT + D32F)
    let rs_gbuf = fx.create_root_signature(
        &[root_param_constants(0, 16, D3D12_SHADER_VISIBILITY_VERTEX)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs_gbuf = fx.compile_hlsl("vs_def_gbuf", HLSL_GBUF_VS, "main", "vs_5_0")?;
    let ps_gbuf = fx.compile_hlsl("ps_def_gbuf", HLSL_GBUF_PS, "main", "ps_5_0")?;
    let mut gbuf_pdesc = D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs_gbuf,
        &vs_gbuf,
        &ps_gbuf,
        DXGI_FORMAT_R8G8B8A8_UNORM,
    );
    gbuf_pdesc.num_render_targets = 3;
    gbuf_pdesc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    gbuf_pdesc.rtv_formats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    gbuf_pdesc.rtv_formats[2] = DXGI_FORMAT_R16G16B16A16_FLOAT;
    gbuf_pdesc.dsv_format = DXGI_FORMAT_D32_FLOAT;
    gbuf_pdesc.depth_stencil_state.depth_enable = 1;
    gbuf_pdesc.depth_stencil_state.depth_write_mask = D3D12_DEPTH_WRITE_MASK_ALL;
    gbuf_pdesc.depth_stencil_state.depth_func = D3D12_COMPARISON_FUNC_LESS;
    let pso_gbuf = fx.create_graphics_pso(&gbuf_pdesc)?;

    // Pass 2 PSO (Compute lighting)
    let cs_srv_r = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0)];
    let cs_uav_r = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0)];
    let rs_light = fx.create_root_signature(
        &[
            root_param_table(&cs_srv_r, D3D12_SHADER_VISIBILITY_ALL),
            root_param_table(&cs_uav_r, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs_light = fx.compile_hlsl("cs_def_light", HLSL_LIGHT_CS, "main", "cs_5_0")?;
    let pso_light = fx.create_compute_pso(&rs_light, &cs_light)?;

    // Pass 3 PSO (Fullscreen Reinhard tonemap)
    let tm_srv_r = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let rs_tm = fx.create_root_signature(
        &[root_param_table(&tm_srv_r, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[static_point_sampler(0)],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs_fs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps_tm = fx.compile_hlsl("ps_def_tonemap", HLSL_TONEMAP_PS, "main", "ps_5_0")?;
    let pso_tm = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &rs_tm, &vs_fs, &ps_tm, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    fx.reset_direct()?;
    // Pass 1: G-Buffer
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(0), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(1), &[0.0, 0.0, 1.0, 1.0], None);
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(2), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.clear_depth_stencil_view(fx.dsv_cpu(0), D3D12_CLEAR_FLAG_DEPTH, 1.0, 0);
    fx.direct_list.rs_set_viewports(&[viewport(W, H)]);
    fx.direct_list.rs_set_scissor_rects(&[scissor_rect(W, H)]);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(0), fx.rtv_cpu(1), fx.rtv_cpu(2)], Some(&fx.dsv_cpu(0)));
    fx.direct_list.set_graphics_root_signature(&rs_gbuf);
    fx.direct_list.set_pipeline_state(&pso_gbuf);
    fx.direct_list.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // Far quad (fullscreen, z=0.8, albedo=(0.2,0.4,1.0), normal=(0,0,1)) -> ambient only
    let far_obj = f32_slice_as_u32(&[
        -1.0, -1.0, 1.0, 1.0,
        0.2, 0.4, 1.0, 1.0,
        0.0, 0.0, 1.0, 0.8,
        0.0, 0.0, 2.0, 1.0,
    ]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &far_obj, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Near quad (left half, z=0.3, albedo=(1.0,0.5,0.2), normal=(0.6,0.8,0.0)) -> full HDR diffuse!
    let near_obj = f32_slice_as_u32(&[
        -1.0, -1.0, 0.0, 1.0,
        1.0, 0.5, 0.2, 1.0,
        0.6, 0.8, 0.0, 0.3,
        1.0, 0.0, 0.0, 1.0,
    ]);
    fx.direct_list.set_graphics_root_32bit_constants(0, &near_obj, 0);
    fx.direct_list.draw_instanced(6, 1, 0, 0);

    // Transition G-Buffer -> NON_PIXEL_SHADER_RESOURCE
    for t in [&g_alb, &g_nrm, &g_pos] {
        fx.direct_list.resource_barrier_transition(
            t,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
    }
    fx.direct_list.resource_barrier_transition(
        &g_dep,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    );

    // Pass 2: Compute Lighting
    fx.direct_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
    fx.direct_list.set_compute_root_signature(&rs_light);
    fx.direct_list.set_pipeline_state(&pso_light);
    fx.direct_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(0));
    fx.direct_list.set_compute_root_descriptor_table(1, fx.csu_gpu_gpu(4));
    fx.direct_list.dispatch(W / 8, H / 8, 1);

    // Transition HDR -> PIXEL_SHADER_RESOURCE
    fx.direct_list.resource_barrier_transition(
        &hdr_tex,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );

    // Pass 3: Reinhard Tone-map -> LDR RT
    fx.direct_list.clear_render_target_view(fx.rtv_cpu(3), &[0.0, 0.0, 0.0, 1.0], None);
    fx.direct_list.om_set_render_targets(&[fx.rtv_cpu(3)], None);
    fx.direct_list.set_graphics_root_signature(&rs_tm);
    fx.direct_list.set_pipeline_state(&pso_tm);
    fx.direct_list.set_graphics_root_descriptor_table(0, fx.csu_gpu_gpu(5));
    fx.direct_list.draw_instanced(3, 1, 0, 0);
    fx.close_and_exec_direct(wd, "deferred_3pass")?;

    let (pix, lay) =
        fx.readback_texture_subresource(&ldr_tex, &alb_desc, 0, D3D12_RESOURCE_STATE_RENDER_TARGET, wd)?;
    let pitch = lay.footprint.row_pitch as usize;
    let lit_near = pixel_rgba(&pix, pitch, 8, 16); // ~(206, 173, 117, 255)
    let amb_far = pixel_rgba(&pix, pitch, 24, 16); // ~(12, 23, 51, 255)
    expect_rgba_near(lit_near, [206, 173, 117, 255], 5, "Deferred near HDR->Reinhard")?;
    expect_rgba_near(amb_far, [12, 23, 51, 255], 4, "Deferred far ambient->Reinhard")?;
    let c = crc32(&pix);
    Ok(format!(
        "3-pass Deferred (3MRT+Depth -> CS HDR Lighting -> Reinhard Tonemap) verified (near={lit_near:?}, far={amb_far:?}, CRC=0x{c:08X})"
    ))
}

fn test_multiqueue_split_barrier_bundle_soak_20x(
    fx: &Dx12Fixture,
    wd: &WatchdogHandle,
) -> Result<String, String> {
    // 20 iterations:
    //   1) COPY queue uploads color constant buffer -> signals fence
    //   2) DIRECT queue waits fence -> cmdlist 1 clears & executes Bundle (reading CBV) + BEGIN_ONLY barrier (RT -> SRV)
    //      -> cmdlist 2 END_ONLY barrier (RT -> SRV) + copies RT to readback (Wait: transition SRV->COPY_SOURCE) -> signals fence
    //   3) COMPUTE queue waits fence -> reduces RT pixel data in buffer -> signals fence -> verify exact values!
    const HLSL_PS_CBV: &str = r#"
    cbuffer ColCB : register(b0) { float4 gCol; };
    float4 main() : SV_Target0 { return gCol; }
    "#;
    const HLSL_CS_SUM: &str = r#"
    Texture2D<float4> gTex : register(t0);
    RWStructuredBuffer<uint> gOut : register(u0);
    [numthreads(1, 1, 1)]
    void main() {
        float4 c = gTex.Load(int3(8, 8, 0));
        gOut[0] = (uint)round(c.r * 255.0)
                | ((uint)round(c.g * 255.0) << 8)
                | ((uint)round(c.b * 255.0) << 16)
                | (255u << 24);
    }
    "#;
    const W: u32 = 16;
    const H: u32 = 16;

    let up_cb = fx.create_buffer(D3D12_HEAP_TYPE_UPLOAD, 256, 0, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let dev_cb = fx.create_buffer(D3D12_HEAP_TYPE_DEFAULT, 256, 0, D3D12_RESOURCE_STATE_COMMON)?;
    let rt_desc = tex2d_desc(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let rt_tex = fx.create_tex2d(&rt_desc, D3D12_RESOURCE_STATE_COMMON, None)?;
    let cs_out = fx.create_buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        256,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    )?;
    let rb = fx.create_buffer(D3D12_HEAP_TYPE_READBACK, 256, 0, D3D12_RESOURCE_STATE_COPY_DEST)?;

    fx.device.create_render_target_view(&rt_tex, None, fx.rtv_cpu(0));
    fx.device.create_shader_resource_view(&rt_tex, None, fx.csu_gpu_cpu(0));

    let gfx_rs = fx.create_root_signature(
        &[root_param_inline(D3D12_ROOT_PARAMETER_TYPE_CBV, 0, D3D12_SHADER_VISIBILITY_PIXEL)],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let vs = fx.compile_hlsl("vs_fullscreen", HLSL_VS_FULLSCREEN, "main", "vs_5_0")?;
    let ps = fx.compile_hlsl("ps_soak_cbv", HLSL_PS_CBV, "main", "ps_5_0")?;
    let gfx_pso = fx.create_graphics_pso(&D3d12GraphicsPipelineStateDesc::for_shaders(
        &gfx_rs, &vs, &ps, DXGI_FORMAT_R8G8B8A8_UNORM,
    ))?;

    let cs_srv_r = [desc_range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0)];
    let cs_rs = fx.create_root_signature(
        &[
            root_param_table(&cs_srv_r, D3D12_SHADER_VISIBILITY_ALL),
            root_param_inline(D3D12_ROOT_PARAMETER_TYPE_UAV, 0, D3D12_SHADER_VISIBILITY_ALL),
        ],
        &[],
        D3D12_ROOT_SIGNATURE_FLAG_NONE,
    )?;
    let cs = fx.compile_hlsl("cs_soak_pack_rgba", HLSL_CS_SUM, "main", "cs_5_0")?;
    let cs_pso = fx.create_compute_pso(&cs_rs, &cs)?;

    // Record reusable Bundle
    let b_alloc = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_BUNDLE).map_err(format_hresult)?;
    let bundle = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_BUNDLE, &b_alloc).map_err(format_hresult)?;
    bundle.set_pipeline_state(&gfx_pso);
    bundle.ia_set_primitive_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    bundle.draw_instanced(3, 1, 0, 0);
    if bundle.close() < 0 {
        return Err("soak bundle.close failed".to_string());
    }

    // Two direct command lists for split barrier across cmdlists
    let d_a1 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let d_a2 = fx.device.create_command_allocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(format_hresult)?;
    let d_l1 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &d_a1).map_err(format_hresult)?;
    let d_l2 = fx.device.create_command_list(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &d_a2).map_err(format_hresult)?;
    let _ = d_l1.close();
    let _ = d_l2.close();

    for iter in 0..20u32 {
        wd.beat("mq_split_bundle_soak", iter as u64);
        let r_u8 = (20 + iter * 11) as u8;
        let g_u8 = (230 - iter * 9) as u8;
        let b_u8 = (40 + ((iter * 37) % 200)) as u8;
        let col = [r_u8 as f32 / 255.0, g_u8 as f32 / 255.0, b_u8 as f32 / 255.0, 1.0f32];
        fx.write_upload_buffer(&up_cb, bytemuck::cast_slice(&col))?;

        // 1) COPY queue: upload -> dev_cb (promoted COMMON -> COPY_DEST, decays to COMMON)
        fx.reset_copy()?;
        fx.copy_list.copy_buffer_region(&dev_cb, 0, &up_cb, 0, 16);
        if fx.copy_list.close() < 0 {
            return Err("soak copy_list.close failed".to_string());
        }
        fx.copy_queue.execute_command_list(&fx.copy_list);
        let f_copy = fx.next_fence_value();
        if fx.copy_queue.signal(&fx.fence, f_copy) < 0 {
            return Err("soak copy_queue.signal failed".to_string());
        }

        // 2) DIRECT queue waits COPY -> cmdlist 1 (Bundle draw + BEGIN_ONLY RT->NON_PIXEL_SRV) + cmdlist 2 (END_ONLY)
        if fx.direct_queue.wait(&fx.fence, f_copy) < 0 {
            return Err("soak direct_queue.wait failed".to_string());
        }
        if d_a1.reset() < 0 || d_l1.reset(&d_a1, None) < 0 || d_a2.reset() < 0 || d_l2.reset(&d_a2, None) < 0 {
            return Err("soak direct reset failed".to_string());
        }
        d_l1.resource_barrier_transition(
            &rt_tex,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        d_l1.rs_set_viewports(&[viewport(W, H)]);
        d_l1.rs_set_scissor_rects(&[scissor_rect(W, H)]);
        d_l1.om_set_render_targets(&[fx.rtv_cpu(0)], None);
        d_l1.set_graphics_root_signature(&gfx_rs);
        d_l1.set_graphics_root_cbv(0, dev_cb.get_gpu_virtual_address());
        d_l1.execute_bundle(&bundle);
        d_l1.resource_barrier_transition_flagged(
            &rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY,
        );
        if d_l1.close() < 0 {
            return Err("soak d_l1.close failed".to_string());
        }

        d_l2.resource_barrier_transition_flagged(
            &rt_tex,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_BARRIER_FLAG_END_ONLY,
        );
        d_l2.resource_barrier_transition(
            &rt_tex,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        if d_l2.close() < 0 {
            return Err("soak d_l2.close failed".to_string());
        }

        fx.direct_queue.execute_command_lists_raw(&[d_l1.as_ptr(), d_l2.as_ptr()]);
        let f_dir = fx.next_fence_value();
        if fx.direct_queue.signal(&fx.fence, f_dir) < 0 {
            return Err("soak direct_queue.signal failed".to_string());
        }

        // 3) COMPUTE queue waits DIRECT -> reads RT as SRV, packs RGBA into cs_out -> copies to rb
        if fx.compute_queue.wait(&fx.fence, f_dir) < 0 {
            return Err("soak compute_queue.wait failed".to_string());
        }
        fx.reset_compute()?;
        fx.compute_list.resource_barrier_transition(
            &rt_tex,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );
        fx.compute_list.resource_barrier_transition(
            &cs_out,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        fx.compute_list.set_descriptor_heaps(&[&fx.csu_gpu_heap]);
        fx.compute_list.set_compute_root_signature(&cs_rs);
        fx.compute_list.set_pipeline_state(&cs_pso);
        fx.compute_list.set_compute_root_descriptor_table(0, fx.csu_gpu_gpu(0));
        fx.compute_list.set_compute_root_uav(1, cs_out.get_gpu_virtual_address());
        fx.compute_list.dispatch(1, 1, 1);
        fx.compute_list.resource_barrier_transition(
            &rt_tex,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        fx.compute_list.resource_barrier_transition(
            &cs_out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        fx.compute_list.copy_buffer_region(&rb, 0, &cs_out, 0, 4);
        fx.compute_list.resource_barrier_transition(
            &cs_out,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        fx.close_and_exec_compute(wd, "soak_compute")?;

        let raw = fx.read_readback_buffer(&rb, 4)?;
        let packed = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let got = [
            (packed & 0xFF) as u8,
            ((packed >> 8) & 0xFF) as u8,
            ((packed >> 16) & 0xFF) as u8,
            ((packed >> 24) & 0xFF) as u8,
        ];
        expect_rgba_near(got, [r_u8, g_u8, b_u8, 255], 2, &format!("MQ+Split+Bundle soak iter {iter}"))?;
    }
    Ok("20x multi-queue (COPY->DIRECT+Bundle+SplitBarrier->COMPUTE) soak verified".to_string())
}
