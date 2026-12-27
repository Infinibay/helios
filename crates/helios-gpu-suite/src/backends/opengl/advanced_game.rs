//! OpenGL 4.6 (Mesa Zink / WGL) Wave 2 deep coverage suite (`advanced_game.rs` — 71 tests).
//!
//! Covers real-world game engine, Blender, OBS, CAD, emulator, and Zink edge cases:
//! 1. Compressed Textures (`gl_fmt_bc*` — 12 tests): BC1, BC1 sRGB, BC2, BC3, BC3 sRGB,
//!    BC4, BC4 signed, BC5, BC6H HDR unsigned float, BC7, BC7 sRGB, BC3 subimage.
//! 2. Tessellation Shaders (`gl_pipe_tess_*` — 4 tests): triangle patch, quad patch,
//!    fractional_even_spacing, full 5-stage VS->TCS->TES->GS->FS pipeline.
//! 3. Shadow Mapping & Reverse-Z (`gl_pipe_shadow_*` — 4 tests): `sampler2DShadow` PCF,
//!    `glClipControl(GL_UPPER_LEFT, GL_ZERO_TO_ONE)` Reverse-Z, `GL_ZERO_TO_ONE` + `glDepthRange`,
//!    and `GL_DEPTH_CLAMP`.
//! 4. Direct State Access GL 4.5 (`gl_mem_dsa_*`, `gl_fmt_dsa_*`, `gl_pipe_dsa_*` — 10 tests).
//! 5. Shared WGL Contexts (`gl_sync_shared_ctx_*` — 4 tests): same-thread & cross-thread
//!    `hShareContext` texture upload, FBO render transfer, and compute SSBO ping-pong.
//! 6. Advanced GL 4.6 Features & Extra Formats (37 tests): SSO, `glTextureView`, cubemap array,
//!    layered GS (`gl_Layer`), multi-viewport (`gl_ViewportIndex`), `gl_DrawID`,
//!    `glMultiDrawElementsIndirectCount`, primitive queries, 11 extra formats (SNORM, UNORM16,
//!    I32, UI16, D32FS8), shader derivatives/grad/gather/frontFacing, MSAA alpha-to-coverage,
//!    polygon offset, clip distance, provoking vertex, dual-source blend, logic op XOR,
//!    per-MRT independent blend, 3D image compute, SSBO atomics (min/max/CAS), 3-pass deferred
//!    G-buffer renderer, and 60x mixed DSA+compute+FBO soak.

#![cfg(windows)]

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::{
    crc32, inspect_packed_frame, verify_f32_approx, verify_non_blank, verify_rgba8_solid,
    verify_u32_slice_eq,
};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use crate::win32_window::TestWindow;
use std::ffi::{c_char, c_void, CString};
use std::mem::size_of;
use std::ptr;

pub type FixtureTestFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;

pub const TESTS: &[(&str, FixtureTestFn)] = &[
    // 1. Compressed Textures (12)
    ("gl_fmt_bc1_rgba_dxt1", test_fmt_bc1_rgba_dxt1),
    ("gl_fmt_bc1_srgb_alpha", test_fmt_bc1_srgb_alpha),
    ("gl_fmt_bc2_rgba_dxt3", test_fmt_bc2_rgba_dxt3),
    ("gl_fmt_bc3_rgba_dxt5", test_fmt_bc3_rgba_dxt5),
    ("gl_fmt_bc3_srgb_alpha", test_fmt_bc3_srgb_alpha),
    ("gl_fmt_bc4_r_rgtc1", test_fmt_bc4_r_rgtc1),
    ("gl_fmt_bc4_signed_rgtc1", test_fmt_bc4_signed_rgtc1),
    ("gl_fmt_bc5_rg_rgtc2", test_fmt_bc5_rg_rgtc2),
    ("gl_fmt_bc6h_rgb_ufloat", test_fmt_bc6h_rgb_ufloat),
    ("gl_fmt_bc7_rgba_unorm", test_fmt_bc7_rgba_unorm),
    ("gl_fmt_bc7_srgb_alpha", test_fmt_bc7_srgb_alpha),
    ("gl_fmt_bc3_compressed_subimage", test_fmt_bc3_compressed_subimage),
    // 2. Tessellation Shaders (4)
    ("gl_pipe_tess_triangle_patch", test_pipe_tess_triangle_patch),
    ("gl_pipe_tess_quad_patch", test_pipe_tess_quad_patch),
    ("gl_pipe_tess_fractional_even", test_pipe_tess_fractional_even),
    ("gl_pipe_tess_to_geometry_pipeline", test_pipe_tess_to_geometry_pipeline),
    // 3. Shadow Mapping & Reverse-Z (4)
    ("gl_pipe_shadow_map_pcf", test_pipe_shadow_map_pcf),
    ("gl_pipe_shadow_reverse_z_upper_left", test_pipe_shadow_reverse_z_upper_left),
    ("gl_pipe_shadow_clip_control_zero_to_one", test_pipe_shadow_clip_control_zero_to_one),
    ("gl_pipe_shadow_depth_clamp", test_pipe_shadow_depth_clamp),
    // 4. Direct State Access — GL 4.5 DSA (10)
    ("gl_mem_dsa_buffer_storage_subdata", test_mem_dsa_buffer_storage_subdata),
    ("gl_mem_dsa_copy_named_buffer", test_mem_dsa_copy_named_buffer),
    ("gl_mem_dsa_clear_named_buffer", test_mem_dsa_clear_named_buffer),
    ("gl_mem_dsa_map_named_buffer_range", test_mem_dsa_map_named_buffer_range),
    ("gl_fmt_dsa_texture_storage_subimage", test_fmt_dsa_texture_storage_subimage),
    ("gl_fmt_dsa_texture_mipmap", test_fmt_dsa_texture_mipmap),
    ("gl_fmt_dsa_framebuffer_clear_read", test_fmt_dsa_framebuffer_clear_read),
    ("gl_fmt_dsa_framebuffer_blit", test_fmt_dsa_framebuffer_blit),
    ("gl_pipe_dsa_vao_vertex_binding", test_pipe_dsa_vao_vertex_binding),
    ("gl_pipe_dsa_vao_multi_stream_divisor", test_pipe_dsa_vao_multi_stream_divisor),
    // 5. Shared WGL Contexts (4)
    ("gl_sync_shared_ctx_tex_upload_same_thread", test_sync_shared_ctx_tex_upload_same_thread),
    ("gl_sync_shared_ctx_fbo_render_to_b", test_sync_shared_ctx_fbo_render_to_b),
    ("gl_sync_shared_ctx_cross_thread_tex", test_sync_shared_ctx_cross_thread_tex),
    ("gl_sync_shared_ctx_compute_ssbo_pingpong", test_sync_shared_ctx_compute_ssbo_pingpong),
    // 6. Advanced GL 4.6 Features & Extra Formats (37)
    ("gl_pipe_separate_shader_objects", test_pipe_separate_shader_objects),
    ("gl_pipe_sso_program_uniform_swap", test_pipe_sso_program_uniform_swap),
    ("gl_fmt_texture_view_rgba8_as_r32ui", test_fmt_texture_view_rgba8_as_r32ui),
    ("gl_fmt_texture_view_2d_array_slice", test_fmt_texture_view_2d_array_slice),
    ("gl_fmt_tex_cubemap_array_12_faces", test_fmt_tex_cubemap_array_12_faces),
    ("gl_pipe_gs_layered_render_4_layers", test_pipe_gs_layered_render_4_layers),
    ("gl_pipe_gs_multi_viewport_4", test_pipe_gs_multi_viewport_4),
    ("gl_pipe_draw_id_multi_indirect", test_pipe_draw_id_multi_indirect),
    ("gl_pipe_multi_draw_elements_indirect_count", test_pipe_multi_draw_elements_indirect_count),
    ("gl_pipe_query_primitives_generated_gs", test_pipe_query_primitives_generated_gs),
    ("gl_pipe_query_tfb_primitives_written", test_pipe_query_tfb_primitives_written),
    // Extra formats (11)
    ("gl_fmt_r8_snorm", test_fmt_r8_snorm),
    ("gl_fmt_rgba8_snorm", test_fmt_rgba8_snorm),
    ("gl_fmt_r16_unorm", test_fmt_r16_unorm),
    ("gl_fmt_rgba16_unorm", test_fmt_rgba16_unorm),
    ("gl_fmt_r16_snorm", test_fmt_r16_snorm),
    ("gl_fmt_rgba16_snorm", test_fmt_rgba16_snorm),
    ("gl_fmt_r32i", test_fmt_r32i),
    ("gl_fmt_rgba32i", test_fmt_rgba32i),
    ("gl_fmt_r16ui", test_fmt_r16ui),
    ("gl_fmt_rgba16ui", test_fmt_rgba16ui),
    ("gl_fmt_depth32f_stencil8", test_fmt_depth32f_stencil8),
    // Shader intrinsics, pipeline states, 3D image, atomics, deferred, soak (15)
    ("gl_pipe_shader_dfdx_dfdy", test_pipe_shader_dfdx_dfdy),
    ("gl_pipe_shader_texture_grad", test_pipe_shader_texture_grad),
    ("gl_pipe_shader_texture_gather", test_pipe_shader_texture_gather),
    ("gl_pipe_shader_front_facing", test_pipe_shader_front_facing),
    ("gl_pipe_alpha_to_coverage_msaa4", test_pipe_alpha_to_coverage_msaa4),
    ("gl_pipe_polygon_offset_depth_bias", test_pipe_polygon_offset_depth_bias),
    ("gl_pipe_user_clip_distance", test_pipe_user_clip_distance),
    ("gl_pipe_provoking_vertex_first", test_pipe_provoking_vertex_first),
    ("gl_pipe_dual_source_blending", test_pipe_dual_source_blending),
    ("gl_pipe_logic_op_xor", test_pipe_logic_op_xor),
    ("gl_pipe_mrt_independent_blend", test_pipe_mrt_independent_blend),
    ("gl_compute_image3d_load_store", test_compute_image3d_load_store),
    ("gl_compute_ssbo_atomics_min_max_cas", test_compute_ssbo_atomics_min_max_cas),
    ("gl_pipe_deferred_gbuffer_multipass", test_pipe_deferred_gbuffer_multipass),
    ("gl_stress_dsa_compute_fbo_soak_60x", test_stress_dsa_compute_fbo_soak_60x),
];

// ===========================================================================
// Shared helpers & deterministic BC1..BC7 CPU block encoders
// ===========================================================================

macro_rules! require_proc {
    ($opt:expr, $name:expr) => {
        match $opt {
            Some(f) => f,
            None => {
                return CaseOutcome::Skip(format!("optional GL entry point {} unavailable", $name))
            }
        }
    };
}

fn require_ext(fx: &GlFixture, ext: &str) -> Result<(), CaseOutcome> {
    if fx.has_extension(ext) {
        Ok(())
    } else {
        Err(CaseOutcome::Skip(format!(
            "extension {ext} not advertised on {}",
            fx.ctx.renderer
        )))
    }
}

/// Pack 5:6:5 RGB into a `u16` endpoint for BC1/BC2/BC3.
#[inline]
const fn pack_rgb565(r5: u16, g6: u16, b5: u16) -> u16 {
    ((r5 & 0x1F) << 11) | ((g6 & 0x3F) << 5) | (b5 & 0x1F)
}

/// Encode an 8-byte BC1 (DXT1) 4x4 block with all 16 texels selecting `idx2` (0..=3).
fn encode_bc1_block(c0: u16, c1: u16, idx2: u8) -> [u8; 8] {
    let idx_u32 = ((idx2 & 0x3) as u32) * 0x5555_5555;
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&idx_u32.to_le_bytes());
    out
}

/// Encode a 16-byte BC2 (DXT3) 4x4 block with uniform 4-bit alpha nibble `a4` (0..=15).
fn encode_bc2_block(a4: u8, c0: u16, c1: u16, idx2: u8) -> [u8; 16] {
    let ab = ((a4 & 0xF) << 4) | (a4 & 0xF);
    let color = encode_bc1_block(c0, c1, idx2);
    let mut out = [ab; 16];
    out[8..16].copy_from_slice(&color);
    out
}

/// Encode an 8-byte BC4 / BC3-alpha 4x4 block with all 16 texels selecting 3-bit `idx3` (0..=7).
fn encode_bc4_block(a0: u8, a1: u8, idx3: u8) -> [u8; 8] {
    let mut bits: u64 = 0;
    let v = (idx3 as u64) & 0x7;
    for i in 0..16u32 {
        bits |= v << (i * 3);
    }
    let idx_bytes = bits.to_le_bytes();
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    out[2..8].copy_from_slice(&idx_bytes[0..6]);
    out
}

/// Encode a 16-byte BC3 (DXT5) 4x4 block.
fn encode_bc3_block(a0: u8, a1: u8, a_idx3: u8, c0: u16, c1: u16, c_idx2: u8) -> [u8; 16] {
    let alpha = encode_bc4_block(a0, a1, a_idx3);
    let color = encode_bc1_block(c0, c1, c_idx2);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&alpha);
    out[8..16].copy_from_slice(&color);
    out
}

/// Encode a 16-byte BC5 (RGTC2) 4x4 block (independent R and G 8-byte BC4 blocks).
fn encode_bc5_block(r0: u8, r1: u8, r_idx3: u8, g0: u8, g1: u8, g_idx3: u8) -> [u8; 16] {
    let r = encode_bc4_block(r0, r1, r_idx3);
    let g = encode_bc4_block(g0, g1, g_idx3);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&r);
    out[8..16].copy_from_slice(&g);
    out
}

/// Encode a 16-byte BC6H Mode 10 (`00011`, 1-subset, explicit 10-bit unsigned endpoints,
/// 4-bit indices). Requires `idx4 < 8` so anchor texel 0 (3-bit MSB=0) matches texels 1..15.
fn encode_bc6h_m10_block(ep0: [u16; 3], ep1: [u16; 3], idx4: u8) -> [u8; 16] {
    let mut v: u128 = 0b00011; // Mode 10: bits [4:0]
    v |= ((ep0[0] as u128) & 0x3FF) << 5; // rw[9:0]
    v |= ((ep0[1] as u128) & 0x3FF) << 15; // gw[9:0]
    v |= ((ep0[2] as u128) & 0x3FF) << 25; // bw[9:0]
    v |= ((ep1[0] as u128) & 0x3FF) << 35; // rx[9:0]
    v |= ((ep1[1] as u128) & 0x3FF) << 45; // gx[9:0]
    v |= ((ep1[2] as u128) & 0x3FF) << 55; // bx[9:0]
    let idx = (idx4 & 0x7) as u128;
    v |= idx << 65; // anchor texel 0: 3 bits [67:65]
    for i in 1..16u32 {
        v |= idx << (68 + (i - 1) * 4);
    }
    v.to_le_bytes()
}

/// Encode a 16-byte BC7 Mode 6 (`0b100_0000`, 1-subset, RGBA 7.7.7.7 + unique P-bit per endpoint).
/// All channels of `ep0` should share the same LSB parity (same for `ep1`), and `idx4 < 8`.
fn encode_bc7_m6_block(ep0: [u8; 4], ep1: [u8; 4], idx4: u8) -> [u8; 16] {
    let mut v: u128 = 1u128 << 6; // Mode 6: bits [6:0] = 0000001 (0x40)
    v |= ((ep0[0] >> 1) as u128) << 7; // R0 [13:7]
    v |= ((ep1[0] >> 1) as u128) << 14; // R1 [20:14]
    v |= ((ep0[1] >> 1) as u128) << 21; // G0 [27:21]
    v |= ((ep1[1] >> 1) as u128) << 28; // G1 [34:28]
    v |= ((ep0[2] >> 1) as u128) << 35; // B0 [41:35]
    v |= ((ep1[2] >> 1) as u128) << 42; // B1 [48:42]
    v |= ((ep0[3] >> 1) as u128) << 49; // A0 [55:49]
    v |= ((ep1[3] >> 1) as u128) << 56; // A1 [62:56]
    v |= ((ep0[0] & 1) as u128) << 63; // P0 [63]
    v |= ((ep1[0] & 1) as u128) << 64; // P1 [64]
    let idx = (idx4 & 0x7) as u128;
    v |= idx << 65; // anchor texel 0: 3 bits [67:65]
    for i in 1..16u32 {
        v |= idx << (68 + (i - 1) * 4);
    }
    v.to_le_bytes()
}

/// Build a 16x16 compressed texture (4x4 blocks = 16 blocks) divided into 4 quadrants:
/// - Q0 (bottom-left:  bx < 2, by < 2)
/// - Q1 (bottom-right: bx >= 2, by < 2)
/// - Q2 (top-left:     bx < 2, by >= 2)
/// - Q3 (top-right:    bx >= 2, by >= 2)
fn build_4quad_blocks<const N: usize>(quads: [[u8; N]; 4]) -> Vec<u8> {
    let mut data = Vec::with_capacity(16 * N);
    for by in 0..4usize {
        for bx in 0..4usize {
            let q = (if by >= 2 { 2 } else { 0 }) + (if bx >= 2 { 1 } else { 0 });
            data.extend_from_slice(&quads[q]);
        }
    }
    data
}

/// Upload a 16x16 compressed texture, sample it into a 16x16 RGBA8 FBO, and return the readback.
fn sample_compressed_16x16_rgba8(
    fx: &GlFixture,
    gl: &GlProcs,
    comp_tex_2d: FnGlCompressedTexImage2D,
    internal_fmt: GLenum,
    data: &[u8],
) -> Result<Vec<u8>, String> {
    let wgl = fx.wgl();
    let mut tex: GLuint = 0;
    unsafe {
        (wgl.gl_gen_textures)(1, &mut tex);
        (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
        (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        comp_tex_2d(
            GL_TEXTURE_2D,
            0,
            internal_fmt,
            16,
            16,
            0,
            data.len() as GLsizei,
            data.as_ptr() as *const c_void,
        );
    }
    if let Some(err) = wgl.drain_gl_errors() {
        fx.delete_textures(&[tex]);
        return Err(format!(
            "glCompressedTexImage2D(fmt=0x{internal_fmt:04X}) failed with GL error 0x{err:04X}"
        ));
    }
    let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
    unsafe {
        (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
        (wgl.gl_viewport)(0, 0, 16, 16);
    }
    fx.draw_textured_quad(tex);
    let px = fx.read_fbo_rgba8(fbo, 16, 16);
    fx.delete_fbo_tex(fbo, fbo_tex);
    fx.delete_textures(&[tex]);
    Ok(px)
}

fn check_4quads_rgba8(px: &[u8], w: u32, expected: [[u8; 4]; 4], tol: u8) -> Result<(), String> {
    let coords = [
        ("Q0(BL)", w / 4, w / 4),
        ("Q1(BR)", 3 * w / 4, w / 4),
        ("Q2(TL)", w / 4, 3 * w / 4),
        ("Q3(TR)", 3 * w / 4, 3 * w / 4),
    ];
    for (i, &(label, x, y)) in coords.iter().enumerate() {
        check_pixel_rgba8(label, sample_rgba8(px, w, x, y), expected[i], tol)?;
    }
    Ok(())
}

/// Convert sRGB byte `0..=255` to linear byte `0..=255` (IEC 61966-2-1).
fn srgb_u8_to_linear_u8(s: u8) -> u8 {
    let c = (s as f32) / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    (lin * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Scope guard that always restores the primary `GlContext` as current on drop.
struct RestorePrimaryCtx<'a>(&'a GlContext);

impl Drop for RestorePrimaryCtx<'_> {
    fn drop(&mut self) {
        let _ = self.0.make_current();
    }
}

fn wait_fence(gl: &GlProcs, sync: GLsync) -> Result<(), String> {
    if sync.is_null() {
        return Err("glFenceSync returned null".to_string());
    }
    let st = unsafe { (gl.client_wait_sync)(sync, GL_SYNC_FLUSH_COMMANDS_BIT, 2_000_000_000) };
    if st != GL_ALREADY_SIGNALED && st != GL_CONDITION_SATISFIED {
        Err(format!("glClientWaitSync failed: status=0x{st:04X}"))
    } else {
        Ok(())
    }
}

// ===========================================================================
// 1. Compressed Textures (12 tests)
// ===========================================================================

fn test_fmt_bc1_rgba_dxt1(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    let res = (|| {
        wd.beat("bc1_dxt1", 0);
        let red = pack_rgb565(31, 0, 0); // [255, 0, 0]
        let blue = pack_rgb565(0, 0, 31); // [0, 0, 255]
        let green = pack_rgb565(0, 63, 0); // [0, 255, 0]
        let data = build_4quad_blocks([
            encode_bc1_block(red, blue, 0),   // c0 > c1, idx0 -> [255, 0, 0, 255]
            encode_bc1_block(red, blue, 1),   // c0 > c1, idx1 -> [0, 0, 255, 255]
            encode_bc1_block(red, blue, 2),   // c0 > c1, idx2 -> [170, 0, 85, 255]
            encode_bc1_block(green, red, 3),  // c0 < c1, idx3 -> [0, 0, 0, 0] (1-bit alpha!)
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[255, 0, 0, 255], [0, 0, 255, 255], [170, 0, 85, 255], [0, 0, 0, 0]],
            6,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC1/DXT1 opaque+interp+1bit-alpha verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc1_rgba_dxt1", res)
}

fn test_fmt_bc1_srgb_alpha(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    if let Err(s) = require_ext(fx, "GL_EXT_texture_sRGB") {
        return s;
    }
    let res = (|| {
        wd.beat("bc1_srgb", 0);
        // Mid-tone RGB565: r5=16 -> 132, g6=32 -> 130, b5=24 -> 198
        let mid = pack_rgb565(16, 32, 24);
        let black = pack_rgb565(0, 0, 0);
        let white = pack_rgb565(31, 63, 31);
        let data = build_4quad_blocks([
            encode_bc1_block(mid, black, 0),
            encode_bc1_block(white, black, 0),
            encode_bc1_block(mid, black, 1),
            encode_bc1_block(black, white, 3), // transparent
        ]);
        let px = sample_compressed_16x16_rgba8(
            fx,
            gl,
            comp_tex_2d,
            GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT,
            &data,
        )?;
        let exp_mid = [
            srgb_u8_to_linear_u8(132),
            srgb_u8_to_linear_u8(130),
            srgb_u8_to_linear_u8(198),
            255,
        ];
        check_4quads_rgba8(&px, 16, [exp_mid, [255, 255, 255, 255], [0, 0, 0, 255], [0, 0, 0, 0]], 3)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: format!("BC1 sRGB->linear mid={exp_mid:?}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc1_srgb_alpha", res)
}

fn test_fmt_bc2_rgba_dxt3(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    let res = (|| {
        wd.beat("bc2_dxt3", 0);
        let red = pack_rgb565(31, 0, 0);
        let green = pack_rgb565(0, 63, 0);
        let blue = pack_rgb565(0, 0, 31);
        let data = build_4quad_blocks([
            encode_bc2_block(0x5, red, blue, 0),   // alpha=0x55=85,  [255,0,0,85]
            encode_bc2_block(0xA, green, blue, 0), // alpha=0xAA=170, [0,255,0,170]
            encode_bc2_block(0xF, red, blue, 1),   // alpha=0xFF=255, [0,0,255,255]
            encode_bc2_block(0x3, red, blue, 2),   // alpha=0x33=51,  [170,0,85,51]
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[255, 0, 0, 85], [0, 255, 0, 170], [0, 0, 255, 255], [170, 0, 85, 51]],
            6,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC2/DXT3 explicit 4-bit alpha + color verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc2_rgba_dxt3", res)
}

fn test_fmt_bc3_rgba_dxt5(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    let res = (|| {
        wd.beat("bc3_dxt5", 0);
        let green = pack_rgb565(0, 63, 0);
        let blue = pack_rgb565(0, 0, 31);
        // a0=210, a1=70 (step=20): idx0=210, idx1=70, idx2=190, idx3=170
        let data = build_4quad_blocks([
            encode_bc3_block(210, 70, 0, green, blue, 0), // [0, 255, 0, 210]
            encode_bc3_block(210, 70, 1, green, blue, 1), // [0, 0, 255, 70]
            encode_bc3_block(210, 70, 2, green, blue, 2), // [0, 170, 85, 190]
            encode_bc3_block(210, 70, 3, green, blue, 3), // [0, 85, 170, 170]
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[0, 255, 0, 210], [0, 0, 255, 70], [0, 170, 85, 190], [0, 85, 170, 170]],
            6,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC3/DXT5 interpolated alpha + color verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc3_rgba_dxt5", res)
}

fn test_fmt_bc3_srgb_alpha(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    if let Err(s) = require_ext(fx, "GL_EXT_texture_sRGB") {
        return s;
    }
    let res = (|| {
        wd.beat("bc3_srgb", 0);
        let mid = pack_rgb565(16, 32, 16); // [132, 130, 132]
        let black = pack_rgb565(0, 0, 0);
        // RGB gets sRGB->linear, alpha MUST stay linear! (200, 60, idx2 -> 180)
        let data = build_4quad_blocks([
            encode_bc3_block(200, 60, 0, mid, black, 0),
            encode_bc3_block(200, 60, 1, mid, black, 0),
            encode_bc3_block(200, 60, 2, mid, black, 0),
            encode_bc3_block(200, 60, 3, mid, black, 0),
        ]);
        let px = sample_compressed_16x16_rgba8(
            fx,
            gl,
            comp_tex_2d,
            GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT,
            &data,
        )?;
        let lr = srgb_u8_to_linear_u8(132);
        let lg = srgb_u8_to_linear_u8(130);
        let lb = srgb_u8_to_linear_u8(132);
        check_4quads_rgba8(
            &px,
            16,
            [[lr, lg, lb, 200], [lr, lg, lb, 60], [lr, lg, lb, 180], [lr, lg, lb, 160]],
            3,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: format!("BC3 sRGB RGB=[{lr},{lg},{lb}] + linear alpha verified"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc3_srgb_alpha", res)
}

fn test_fmt_bc4_r_rgtc1(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc4_rgtc1", 0);
        // r0=224, r1=84 (step=20): idx0=224, idx1=84, idx2=204, idx4=164
        let data = build_4quad_blocks([
            encode_bc4_block(224, 84, 0),
            encode_bc4_block(224, 84, 1),
            encode_bc4_block(224, 84, 2),
            encode_bc4_block(224, 84, 4),
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RED_RGTC1, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[224, 0, 0, 255], [84, 0, 0, 255], [204, 0, 0, 255], [164, 0, 0, 255]],
            2,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC4/RGTC1 unsigned R=[224,84,204,164] verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc4_r_rgtc1", res)
}

fn test_fmt_bc4_signed_rgtc1(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc4_snorm", 0);
        let wgl = fx.wgl();
        // Signed endpoints: a0 = +100i8, a1 = -100i8 (a0 > a1 in signed order!)
        let data = build_4quad_blocks([
            encode_bc4_block(100i8 as u8, (-100i8) as u8, 0), // +100/127 = +0.7874
            encode_bc4_block(100i8 as u8, (-100i8) as u8, 1), // -100/127 = -0.7874
            encode_bc4_block(100i8 as u8, (-100i8) as u8, 2), // +500/7 / 127 = +0.5624
            encode_bc4_block(100i8 as u8, (-100i8) as u8, 6), // -300/7 / 127 = -0.3375
        ]);
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            comp_tex_2d(
                GL_TEXTURE_2D,
                0,
                GL_COMPRESSED_SIGNED_RED_RGTC1,
                16,
                16,
                0,
                data.len() as GLsizei,
                data.as_ptr() as *const c_void,
            );
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_R32F, GL_RED, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let vals = fx.read_fbo_f32(fbo, 16, 16, GL_RED, 1);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let got = [
            vals[4 * 16 + 4],
            vals[4 * 16 + 12],
            vals[12 * 16 + 4],
            vals[12 * 16 + 12],
        ];
        let exp = [
            100.0 / 127.0,
            -100.0 / 127.0,
            (500.0 / 7.0) / 127.0,
            (-300.0 / 7.0) / 127.0,
        ];
        let crc = verify_f32_approx(&got, &exp, 0.02)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("BC4 signed R={got:.3?}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc4_signed_rgtc1", res)
}

fn test_fmt_bc5_rg_rgtc2(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc5_rgtc2", 0);
        let data = build_4quad_blocks([
            encode_bc5_block(210, 70, 0, 240, 100, 0), // [210, 240, 0, 255]
            encode_bc5_block(210, 70, 1, 240, 100, 1), // [70, 100, 0, 255]
            encode_bc5_block(210, 70, 2, 240, 100, 3), // [190, 200, 0, 255]
            encode_bc5_block(210, 70, 5, 240, 100, 2), // [130, 220, 0, 255]
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RG_RGTC2, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[210, 240, 0, 255], [70, 100, 0, 255], [190, 200, 0, 255], [130, 220, 0, 255]],
            2,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC5/RGTC2 dual-channel RG verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc5_rg_rgtc2", res)
}

fn test_fmt_bc6h_rgb_ufloat(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 2) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc6h_ufloat", 0);
        let wgl = fx.wgl();
        // Mode 10 unsigned 10-bit endpoints -> exact half-float values:
        //   0   -> 0.0
        //   462 -> ((462<<6)+32)*31>>6 = 0x3801 = 0.5005
        //   495 -> ((495<<6)+32)*31>>6 = 0x3C00 = 1.0000
        //   529 -> ((529<<6)+32)*31>>6 = 0x401E = 2.0586 (HDR > 1.0!)
        let data = build_4quad_blocks([
            encode_bc6h_m10_block([495, 0, 0], [495, 0, 0], 0),       // [1.0, 0.0, 0.0]
            encode_bc6h_m10_block([0, 462, 495], [0, 462, 495], 0),   // [0.0, 0.5, 1.0]
            encode_bc6h_m10_block([529, 495, 462], [529, 495, 462], 0), // [2.0586, 1.0, 0.5] HDR!
            encode_bc6h_m10_block([462, 529, 0], [462, 529, 0], 0),   // [0.5, 2.0586, 0.0] HDR!
        ]);
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            comp_tex_2d(
                GL_TEXTURE_2D,
                0,
                GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT,
                16,
                16,
                0,
                data.len() as GLsizei,
                data.as_ptr() as *const c_void,
            );
        }
        if let Some(err) = wgl.drain_gl_errors() {
            fx.delete_textures(&[tex]);
            return Err(format!("BC6H upload GL error 0x{err:04X}"));
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_RGBA16F, GL_RGBA, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let vals = fx.read_fbo_f32(fbo, 16, 16, GL_RGBA, 4);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let sample = |x: usize, y: usize| -> [f32; 4] {
            let i = (y * 16 + x) * 4;
            [vals[i], vals[i + 1], vals[i + 2], vals[i + 3]]
        };
        let got: Vec<f32> = [sample(4, 4), sample(12, 4), sample(4, 12), sample(12, 12)]
            .into_iter()
            .flatten()
            .collect();
        let exp = [
            1.0, 0.0, 0.0, 1.0,
            0.0, 0.5005, 1.0, 1.0,
            2.0586, 1.0, 0.5005, 1.0,
            0.5005, 2.0586, 0.0, 1.0,
        ];
        let crc = verify_f32_approx(&got, &exp, 0.03)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "BC6H Mode 10 unsigned HDR (2.06f) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc6h_rgb_ufloat", res)
}

fn test_fmt_bc7_rgba_unorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 2) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc7_unorm", 0);
        // Mode 6 even channels (p=0) + odd channels (p=1) + interpolated idx=7 (weight 30/64)
        let data = build_4quad_blocks([
            encode_bc7_m6_block([220, 60, 140, 200], [0, 0, 0, 0], 0),     // exact [220,60,140,200]
            encode_bc7_m6_block([25, 235, 105, 255], [0, 0, 0, 0], 0),     // odd p0=1 -> [25,235,105,255]
            encode_bc7_m6_block([0, 0, 0, 254], [254, 128, 64, 254], 7),   // w=30/64 -> [119,60,30,254]
            encode_bc7_m6_block([40, 180, 240, 120], [40, 180, 240, 120], 3), // solid [40,180,240,120]
        ]);
        let px = sample_compressed_16x16_rgba8(fx, gl, comp_tex_2d, GL_COMPRESSED_RGBA_BPTC_UNORM, &data)?;
        check_4quads_rgba8(
            &px,
            16,
            [[220, 60, 140, 200], [25, 235, 105, 255], [119, 60, 30, 254], [40, 180, 240, 120]],
            2,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC7 Mode 6 P-bit=0/1 + weight interp verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc7_rgba_unorm", res)
}

fn test_fmt_bc7_srgb_alpha(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 2) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let res = (|| {
        wd.beat("bc7_srgb", 0);
        // RGB sRGB->linear, alpha stays LINEAR!
        let data = build_4quad_blocks([
            encode_bc7_m6_block([180, 120, 60, 180], [0, 0, 0, 0], 0),
            encode_bc7_m6_block([254, 254, 254, 100], [0, 0, 0, 0], 0),
            encode_bc7_m6_block([128, 128, 128, 220], [0, 0, 0, 0], 0),
            encode_bc7_m6_block([0, 200, 100, 64], [0, 0, 0, 0], 0),
        ]);
        let px = sample_compressed_16x16_rgba8(
            fx,
            gl,
            comp_tex_2d,
            GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM,
            &data,
        )?;
        let exp = [
            [srgb_u8_to_linear_u8(180), srgb_u8_to_linear_u8(120), srgb_u8_to_linear_u8(60), 180],
            [srgb_u8_to_linear_u8(254), srgb_u8_to_linear_u8(254), srgb_u8_to_linear_u8(254), 100],
            [srgb_u8_to_linear_u8(128), srgb_u8_to_linear_u8(128), srgb_u8_to_linear_u8(128), 220],
            [0, srgb_u8_to_linear_u8(200), srgb_u8_to_linear_u8(100), 64],
        ];
        check_4quads_rgba8(&px, 16, exp, 3)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC7 sRGB RGB-linearized + linear alpha verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc7_srgb_alpha", res)
}

fn test_fmt_bc3_compressed_subimage(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let comp_tex_2d = require_proc!(gl.compressed_tex_image_2d, "glCompressedTexImage2D");
    let comp_sub_2d = require_proc!(gl.compressed_tex_sub_image_2d, "glCompressedTexSubImage2D");
    if let Err(s) = require_ext(fx, "GL_EXT_texture_compression_s3tc") {
        return s;
    }
    let res = (|| {
        wd.beat("bc3_subimage", 0);
        let wgl = fx.wgl();
        let red = pack_rgb565(31, 0, 0);
        let green = pack_rgb565(0, 63, 0);
        let blue = pack_rgb565(0, 0, 31);
        let blk_a = encode_bc3_block(200, 100, 0, red, blue, 0); // [255, 0, 0, 200]
        let blk_b = encode_bc3_block(120, 60, 0, green, blue, 0); // [0, 255, 0, 120]

        let mut base = Vec::with_capacity(16 * 16);
        for _ in 0..16 {
            base.extend_from_slice(&blk_a);
        }
        let mut patch = Vec::with_capacity(4 * 16);
        for _ in 0..4 {
            patch.extend_from_slice(&blk_b);
        }

        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            comp_tex_2d(
                GL_TEXTURE_2D,
                0,
                GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                16,
                16,
                0,
                base.len() as GLsizei,
                base.as_ptr() as *const c_void,
            );
            // Update 8x8 block-aligned center region at (4, 4)
            comp_sub_2d(
                GL_TEXTURE_2D,
                0,
                4,
                4,
                8,
                8,
                GL_COMPRESSED_RGBA_S3TC_DXT5_EXT,
                patch.len() as GLsizei,
                patch.as_ptr() as *const c_void,
            );
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        // Inside (4..12, 4..12) -> blk_b; outside -> blk_a
        check_pixel_rgba8("corner(1,1)", sample_rgba8(&px, 16, 1, 1), [255, 0, 0, 200], 2)?;
        check_pixel_rgba8("corner(14,14)", sample_rgba8(&px, 16, 14, 14), [255, 0, 0, 200], 2)?;
        check_pixel_rgba8("center(6,6)", sample_rgba8(&px, 16, 6, 6), [0, 255, 0, 120], 2)?;
        check_pixel_rgba8("center(10,10)", sample_rgba8(&px, 16, 10, 10), [0, 255, 0, 120], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "BC3 8x8 block-aligned glCompressedTexSubImage2D verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_bc3_compressed_subimage", res)
}

// ===========================================================================
// 2. Tessellation Shaders (4 tests)
// ===========================================================================

fn test_pipe_tess_triangle_patch(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let patch_param = require_proc!(gl.patch_parameteri, "glPatchParameteri");
    let res = (|| {
        wd.beat("tess_tri", 0);
        let vs = r#"#version 400 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let tcs = r#"#version 400 core
layout(vertices = 3) out;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 4.0;
        gl_TessLevelOuter[1] = 4.0;
        gl_TessLevelOuter[2] = 4.0;
        gl_TessLevelInner[0] = 4.0;
    }
}
"#;
        // Displace interior & edge midpoints radially outward so the silhouette bows out
        // past the original straight triangle edge — proving tessellation subdivided!
        let tes = r#"#version 400 core
layout(triangles, equal_spacing, ccw) in;
out vec3 vColor;
void main() {
    vec2 p = gl_TessCoord.x * gl_in[0].gl_Position.xy
           + gl_TessCoord.y * gl_in[1].gl_Position.xy
           + gl_TessCoord.z * gl_in[2].gl_Position.xy;
    float edge_bulge = 4.0 * (gl_TessCoord.x * gl_TessCoord.y
                            + gl_TessCoord.y * gl_TessCoord.z
                            + gl_TessCoord.z * gl_TessCoord.x);
    vec2 dir = length(p) > 0.001 ? normalize(p) : vec2(0.0);
    p += dir * (0.28 * edge_bulge);
    gl_Position = vec4(p, 0.0, 1.0);
    vColor = gl_TessCoord;
}
"#;
        let fs = r#"#version 400 core
in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_tess_program(vs, tcs, tes, fs)?;
        let verts: [f32; 6] = [-0.6, -0.5, 0.6, -0.5, 0.0, 0.6];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            patch_param(GL_PATCH_VERTICES, 3);
            (fx.wgl().gl_draw_arrays)(GL_PATCHES, 0, 3);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        let fc = inspect_packed_frame(&px, 64, 64);
        verify_non_blank(&fc)?;
        // Check displaced bottom edge midpoint (x=32, y=10 -> NDC y=-0.68, BELOW original y=-0.5!)
        let bulged = sample_rgba8(&px, 64, 32, 10);
        if bulged[0] < 40 || bulged[1] < 40 {
            return Err(format!(
                "tess triangle displacement missing at (32,10): got {bulged:?} (expected bulged R+G)"
            ));
        }
        // Corner (2, 2) must remain cleared black
        check_pixel_rgba8("corner(2,2)", sample_rgba8(&px, 64, 2, 2), [0, 0, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(fc.crc32),
            notes: format!("tess tri level=4 displaced(32,10)={bulged:?}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_tess_triangle_patch", res)
}

fn test_pipe_tess_quad_patch(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let patch_param = require_proc!(gl.patch_parameteri, "glPatchParameteri");
    let res = (|| {
        wd.beat("tess_quad", 0);
        let vs = r#"#version 400 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let tcs = r#"#version 400 core
layout(vertices = 4) out;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 4.0;
        gl_TessLevelOuter[1] = 4.0;
        gl_TessLevelOuter[2] = 4.0;
        gl_TessLevelOuter[3] = 4.0;
        gl_TessLevelInner[0] = 4.0;
        gl_TessLevelInner[1] = 4.0;
    }
}
"#;
        let tes = r#"#version 400 core
layout(quads, equal_spacing, ccw) in;
out vec2 vUv;
void main() {
    vec2 p0 = mix(gl_in[0].gl_Position.xy, gl_in[1].gl_Position.xy, gl_TessCoord.x);
    vec2 p1 = mix(gl_in[3].gl_Position.xy, gl_in[2].gl_Position.xy, gl_TessCoord.x);
    vec2 p = mix(p0, p1, gl_TessCoord.y);
    gl_Position = vec4(p, 0.0, 1.0);
    vUv = gl_TessCoord.xy;
}
"#;
        let fs = r#"#version 400 core
in vec2 vUv;
out vec4 FragColor;
void main() { FragColor = vec4(vUv.x, vUv.y, 0.5, 1.0); }
"#;
        let prog = gl.build_tess_program(vs, tcs, tes, fs)?;
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            patch_param(GL_PATCH_VERTICES, 4);
            (fx.wgl().gl_draw_arrays)(GL_PATCHES, 0, 4);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        // Bilinear uv at (16,16)=(0.25,0.25), (48,16)=(0.75,0.25), (16,48)=(0.25,0.75), (48,48)=(0.75,0.75)
        check_4quads_rgba8(
            &px,
            64,
            [[65, 65, 128, 255], [193, 65, 128, 255], [65, 193, 128, 255], [193, 193, 128, 255]],
            4,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "tess quad patch bilinear UV gradient verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_tess_quad_patch", res)
}

fn test_pipe_tess_fractional_even(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let patch_param = require_proc!(gl.patch_parameteri, "glPatchParameteri");
    let res = (|| {
        wd.beat("tess_frac_even", 0);
        let vs = r#"#version 400 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let tcs = r#"#version 400 core
layout(vertices = 4) out;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 3.5;
        gl_TessLevelOuter[1] = 3.5;
        gl_TessLevelOuter[2] = 3.5;
        gl_TessLevelOuter[3] = 3.5;
        gl_TessLevelInner[0] = 5.5;
        gl_TessLevelInner[1] = 5.5;
    }
}
"#;
        let tes = r#"#version 400 core
layout(quads, fractional_even_spacing, ccw) in;
out vec2 vUv;
void main() {
    vec2 p0 = mix(gl_in[0].gl_Position.xy, gl_in[1].gl_Position.xy, gl_TessCoord.x);
    vec2 p1 = mix(gl_in[3].gl_Position.xy, gl_in[2].gl_Position.xy, gl_TessCoord.x);
    gl_Position = vec4(mix(p0, p1, gl_TessCoord.y), 0.0, 1.0);
    vUv = gl_TessCoord.xy;
}
"#;
        let fs = r#"#version 400 core
in vec2 vUv;
out vec4 FragColor;
void main() { FragColor = vec4(0.2, vUv.x, vUv.y, 1.0); }
"#;
        let prog = gl.build_tess_program(vs, tcs, tes, fs)?;
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao: GLuint = 0;
        let mut q: GLuint = 0;
        let mut prims: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());
            (gl.gen_queries)(1, &mut q);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            patch_param(GL_PATCH_VERTICES, 4);
            (gl.begin_query)(GL_PRIMITIVES_GENERATED, q);
            (fx.wgl().gl_draw_arrays)(GL_PATCHES, 0, 4);
            (gl.end_query)(GL_PRIMITIVES_GENERATED);
            (gl.get_query_objectuiv)(q, GL_QUERY_RESULT, &mut prims);

            (gl.delete_queries)(1, &q);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        // Fractional even outer=3.5->4, inner=5.5->6 generates >= 40 triangles!
        if prims < 16 {
            return Err(format!("fractional_even_spacing generated only {prims} prims (expected >= 16)"));
        }
        let fc = inspect_packed_frame(&px, 32, 32);
        verify_non_blank(&fc)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(fc.crc32),
            notes: format!("fractional_even_spacing prims_generated={prims}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_tess_fractional_even", res)
}

fn test_pipe_tess_to_geometry_pipeline(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let patch_param = require_proc!(gl.patch_parameteri, "glPatchParameteri");
    let res = (|| {
        wd.beat("tess_gs_5stage", 0);
        let vs = r#"#version 400 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let tcs = r#"#version 400 core
layout(vertices = 3) out;
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = 2.0;
        gl_TessLevelOuter[1] = 2.0;
        gl_TessLevelOuter[2] = 2.0;
        gl_TessLevelInner[0] = 2.0;
    }
}
"#;
        let tes = r#"#version 400 core
layout(triangles, equal_spacing, ccw) in;
void main() {
    vec2 p = gl_TessCoord.x * gl_in[0].gl_Position.xy
           + gl_TessCoord.y * gl_in[1].gl_Position.xy
           + gl_TessCoord.z * gl_in[2].gl_Position.xy;
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;
        let gs = r#"#version 400 core
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
out vec3 vColor;
void main() {
    int id = gl_PrimitiveIDIn % 4;
    vec3 col = (id == 0) ? vec3(1.0, 0.2, 0.2)
             : (id == 1) ? vec3(0.2, 1.0, 0.2)
             : (id == 2) ? vec3(0.2, 0.3, 1.0)
                         : vec3(1.0, 0.9, 0.1);
    for (int i = 0; i < 3; ++i) {
        gl_Position = gl_in[i].gl_Position;
        vColor = col;
        EmitVertex();
    }
    EndPrimitive();
}
"#;
        let fs = r#"#version 400 core
in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_tess_gs_program(vs, tcs, tes, gs, fs)?;
        let verts: [f32; 6] = [-0.9, -0.9, 0.9, -0.9, 0.0, 0.9];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        let mut q: GLuint = 0;
        let mut prims: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());
            (gl.gen_queries)(1, &mut q);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            patch_param(GL_PATCH_VERTICES, 3);
            (gl.begin_query)(GL_PRIMITIVES_GENERATED, q);
            (fx.wgl().gl_draw_arrays)(GL_PATCHES, 0, 3);
            (gl.end_query)(GL_PRIMITIVES_GENERATED);
            (gl.get_query_objectuiv)(q, GL_QUERY_RESULT, &mut prims);

            (gl.delete_queries)(1, &q);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        if prims < 4 {
            return Err(format!("VS->TCS->TES->GS emitted only {prims} prims (expected >= 4)"));
        }
        let fc = inspect_packed_frame(&px, 64, 64);
        verify_non_blank(&fc)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(fc.crc32),
            notes: format!("5-stage VS->TCS->TES->GS->FS prims={prims}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_tess_to_geometry_pipeline", res)
}

// ===========================================================================
// 3. Shadow Mapping & Reverse-Z (4 tests)
// ===========================================================================

fn test_pipe_shadow_map_pcf(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shadow_pcf", 0);
        let wgl = fx.wgl();
        // Pass 1: depth-only 64x64 GL_DEPTH_COMPONENT32F shadow map
        let mut depth_tex: GLuint = 0;
        let mut depth_fbo: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut depth_tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, depth_tex);
            (wgl.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH_COMPONENT32F,
                64,
                64,
                0,
                GL_DEPTH_COMPONENT,
                GL_FLOAT,
                ptr::null(),
            );
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL as GLint);

            (gl.gen_framebuffers)(1, &mut depth_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, depth_fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth_tex, 0);
            if let Some(db) = wgl.gl_draw_buffer {
                db(GL_NONE);
            }
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_NONE);
            }
        }
        let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if st != GL_FRAMEBUFFER_COMPLETE {
            fx.delete_fbo_tex(depth_fbo, depth_tex);
            return Err(format!("shadow depth FBO incomplete: 0x{st:04X}"));
        }

        // Occluder on left half (x in [-1, 0]) at NDC z = -0.2 -> depth = 0.4
        let left_verts: [f32; 24] = [
            -1.0, -1.0, 0.0, 0.0,
             0.0, -1.0, 0.5, 0.0,
             0.0,  1.0, 0.5, 1.0,
            -1.0, -1.0, 0.0, 0.0,
             0.0,  1.0, 0.5, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &left_verts, GL_STATIC_DRAW);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (wgl.gl_viewport)(0, 0, 64, 64);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_LESS);
            (wgl.gl_clear_depth)(1.0);
            (wgl.gl_clear)(GL_DEPTH_BUFFER_BIT);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), -0.2);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        fx.delete_buffers(&[vbo]);

        // Pass 2: sample sampler2DShadow at ref depth 0.6 -> left shadowed (0.0), right lit (1.0)
        let fs_shadow = r#"#version 330 core
in vec2 vUv;
uniform sampler2DShadow uShadow;
out vec4 FragColor;
void main() {
    float lit = texture(uShadow, vec3(vUv, 0.6));
    float c = mix(50.0 / 255.0, 230.0 / 255.0, lit);
    FragColor = vec4(c, c, c, 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs_shadow)?;
        let (fbo, col_tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, depth_tex);
            (gl.uniform1i)(fx.uniform_loc(prog, "uShadow"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, col_tex);
        fx.delete_fbo_tex(depth_fbo, depth_tex);

        check_pixel_rgba8("shadowed(12,32)", sample_rgba8(&px, 64, 12, 32), [50, 50, 50, 255], 3)?;
        check_pixel_rgba8("lit(52,32)", sample_rgba8(&px, 64, 52, 32), [230, 230, 230, 255], 3)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "sampler2DShadow PCF shadowed=50 lit=230 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shadow_map_pcf", res)
}

fn test_pipe_shadow_reverse_z_upper_left(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let clip_control = require_proc!(gl.clip_control, "glClipControl");
    let res = (|| {
        wd.beat("reverse_z", 0);
        let wgl = fx.wgl();
        let (fbo, col_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut depth_rb: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut depth_rb);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, depth_rb);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F as GLenum, 32, 32);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);
        }
        let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if st != GL_FRAMEBUFFER_COMPLETE {
            unsafe { (gl.delete_renderbuffers)(1, &depth_rb) };
            fx.delete_fbo_tex(fbo, col_tex);
            return Err(format!("Reverse-Z FBO incomplete: 0x{st:04X}"));
        }

        // Top-half NDC quad (y in [0, 1]) to verify GL_UPPER_LEFT flips it to y_win in [0, 16)
        let top_ndc: [f32; 24] = [
            -1.0, 0.0, 0.0, 0.0,
             1.0, 0.0, 1.0, 0.0,
             1.0, 1.0, 1.0, 1.0,
            -1.0, 0.0, 0.0, 0.0,
             1.0, 1.0, 1.0, 1.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &top_ndc, GL_STATIC_DRAW);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            clip_control(GL_UPPER_LEFT, GL_ZERO_TO_ONE);
            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear_depth)(0.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_GEQUAL);
        }
        // Reverse-Z: larger Z is closer!
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.25); // far green
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.75); // near red -> beats 0.25
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.50); // mid blue -> rejected by 0.75

        // Now draw top-NDC yellow quad at z=0.90 -> beats 0.75 AND appears at y_win in [0, 16) due to UPPER_LEFT
        unsafe {
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 1.0, 1.0, 0.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.90);
            (gl.bind_vertex_array)(vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            // Always restore ClipControl before leaving!
            clip_control(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_renderbuffers)(1, &depth_rb);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, col_tex);
        fx.delete_buffers(&[vbo]);

        // y=8 (bottom of readback = NDC y>0 under UPPER_LEFT) -> YELLOW
        // y=24 (top of readback = NDC y<0 under UPPER_LEFT) -> RED (0.75 beat 0.25 & blocked 0.50)
        check_pixel_rgba8("upper_left_flipped(16,8)", sample_rgba8(&px, 32, 16, 8), [255, 255, 0, 255], 1)?;
        check_pixel_rgba8("reverse_z_red(16,24)", sample_rgba8(&px, 32, 16, 24), [255, 0, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "Reverse-Z (GL_UPPER_LEFT + GL_ZERO_TO_ONE + GEQUAL) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shadow_reverse_z_upper_left", res)
}

fn test_pipe_shadow_clip_control_zero_to_one(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let clip_control = require_proc!(gl.clip_control, "glClipControl");
    let depth_range = require_proc!(fx.wgl().gl_depth_range, "glDepthRange");
    let res = (|| {
        wd.beat("clip_zero_to_one", 0);
        let wgl = fx.wgl();
        let (fbo, col_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut depth_rb: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut depth_rb);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, depth_rb);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F as GLenum, 32, 32);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);

            clip_control(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
            depth_range(0.2, 0.8);
            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear_depth)(1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_LESS);
        }
        // z=0.5 -> depth=0.50 (green); z=0.0 -> depth=0.20 (cyan, closer!); z=-0.1 -> clipped!
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.5);
        fx.draw_solid_quad(0.0, 1.0, 1.0, 1.0, 0.0);
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, -0.1); // must be clipped by z >= 0!

        unsafe {
            clip_control(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
            depth_range(0.0, 1.0);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.delete_renderbuffers)(1, &depth_rb);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, col_tex);

        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 255, 255, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_ZERO_TO_ONE + glDepthRange(0.2,0.8) clipped z=-0.1 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shadow_clip_control_zero_to_one", res)
}

fn test_pipe_shadow_depth_clamp(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("depth_clamp", 0);
        let wgl = fx.wgl();
        let (fbo, col_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut depth_rb: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut depth_rb);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, depth_rb);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F as GLenum, 32, 32);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);

            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear_depth)(1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_LEQUAL);
            (wgl.gl_disable)(GL_DEPTH_CLAMP);
        }
        // Without GL_DEPTH_CLAMP, z=1.5 is clipped -> stays black!
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 1.5);
        let px_clipped = fx.read_fbo_rgba8(fbo, 32, 32);
        verify_rgba8_solid(&px_clipped, 32, 32, 32 * 4, [0, 0, 0, 255], 1)?;

        // With GL_DEPTH_CLAMP, z=1.5 clamps to 1.0 -> passes GL_LEQUAL -> draws cyan!
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_enable)(GL_DEPTH_CLAMP);
        }
        fx.draw_solid_quad(0.0, 0.9, 1.0, 1.0, 1.5);
        unsafe {
            (wgl.gl_disable)(GL_DEPTH_CLAMP);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.delete_renderbuffers)(1, &depth_rb);
        }
        let px_clamped = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, col_tex);

        let crc = verify_rgba8_solid(&px_clamped, 32, 32, 32 * 4, [0, 230, 255, 255], 2)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(crc),
            notes: "GL_DEPTH_CLAMP z=1.5 clipped->clamped verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shadow_depth_clamp", res)
}

// ===========================================================================
// 4. Direct State Access — GL 4.5 DSA (10 tests)
// ===========================================================================

fn test_mem_dsa_buffer_storage_subdata(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let named_sub = require_proc!(gl.named_buffer_sub_data, "glNamedBufferSubData");
    let get_named_sub = require_proc!(gl.get_named_buffer_sub_data, "glGetNamedBufferSubData");
    let res = (|| {
        wd.beat("dsa_buf_subdata", 0);
        let init: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(0x0101_0001) ^ 0xA5A5_5A5A).collect();
        let patch: Vec<u32> = (0..64u32).map(|i| 0xDEAD_0000 | i).collect();
        let mut expected = init.clone();
        expected[64..128].copy_from_slice(&patch);

        let mut buf: GLuint = 0;
        let mut got = vec![0u32; 256];
        unsafe {
            create_buffers(1, &mut buf);
            named_storage(
                buf,
                (init.len() * size_of::<u32>()) as GLsizeiptr,
                init.as_ptr() as *const c_void,
                GL_DYNAMIC_STORAGE_BIT,
            );
            named_sub(
                buf,
                (64 * size_of::<u32>()) as GLintptr,
                (patch.len() * size_of::<u32>()) as GLsizeiptr,
                patch.as_ptr() as *const c_void,
            );
            get_named_sub(
                buf,
                0,
                (got.len() * size_of::<u32>()) as GLsizeiptr,
                got.as_mut_ptr() as *mut c_void,
            );
        }
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA NamedBufferStorage+SubData+GetSubData 1KB verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_mem_dsa_buffer_storage_subdata", res)
}

fn test_mem_dsa_copy_named_buffer(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let copy_named = require_proc!(gl.copy_named_buffer_sub_data, "glCopyNamedBufferSubData");
    let get_named_sub = require_proc!(gl.get_named_buffer_sub_data, "glGetNamedBufferSubData");
    let res = (|| {
        wd.beat("dsa_copy_buf", 0);
        let src_data: Vec<u32> = (0..128u32).map(|i| 0x7000_0000 + i * 13).collect();
        let dst_init = vec![0x1111_1111u32; 128];
        let mut expected = dst_init.clone();
        expected[32..96].copy_from_slice(&src_data[16..80]);

        let mut bufs = [0u32; 2];
        let mut got = vec![0u32; 128];
        unsafe {
            create_buffers(2, bufs.as_mut_ptr());
            named_storage(bufs[0], (128 * 4) as GLsizeiptr, src_data.as_ptr() as *const c_void, 0);
            named_storage(bufs[1], (128 * 4) as GLsizeiptr, dst_init.as_ptr() as *const c_void, 0);
            copy_named(bufs[0], bufs[1], (16 * 4) as GLintptr, (32 * 4) as GLintptr, (64 * 4) as GLsizeiptr);
            get_named_sub(bufs[1], 0, (128 * 4) as GLsizeiptr, got.as_mut_ptr() as *mut c_void);
        }
        fx.delete_buffers(&bufs);
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA CopyNamedBufferSubData with offsets verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_mem_dsa_copy_named_buffer", res)
}

fn test_mem_dsa_clear_named_buffer(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let clear_named = require_proc!(gl.clear_named_buffer_data, "glClearNamedBufferData");
    let clear_named_sub = require_proc!(gl.clear_named_buffer_sub_data, "glClearNamedBufferSubData");
    let get_named_sub = require_proc!(gl.get_named_buffer_sub_data, "glGetNamedBufferSubData");
    let res = (|| {
        wd.beat("dsa_clear_buf", 0);
        let fill_a: u32 = 0xDEAD_BEEF;
        let fill_b: u32 = 0x1234_5678;
        let mut expected = vec![fill_a; 128];
        expected[32..80].fill(fill_b);

        let mut buf: GLuint = 0;
        let mut got = vec![0u32; 128];
        unsafe {
            create_buffers(1, &mut buf);
            named_storage(buf, (128 * 4) as GLsizeiptr, ptr::null(), GL_DYNAMIC_STORAGE_BIT);
            clear_named(
                buf,
                GL_R32UI as GLenum,
                GL_RED_INTEGER,
                GL_UNSIGNED_INT,
                &fill_a as *const u32 as *const c_void,
            );
            clear_named_sub(
                buf,
                GL_R32UI as GLenum,
                (32 * 4) as GLintptr,
                (48 * 4) as GLsizeiptr,
                GL_RED_INTEGER,
                GL_UNSIGNED_INT,
                &fill_b as *const u32 as *const c_void,
            );
            get_named_sub(buf, 0, (128 * 4) as GLsizeiptr, got.as_mut_ptr() as *mut c_void);
        }
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA ClearNamedBufferData+SubData verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_mem_dsa_clear_named_buffer", res)
}

fn test_mem_dsa_map_named_buffer_range(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let map_named = require_proc!(gl.map_named_buffer_range, "glMapNamedBufferRange");
    let unmap_named = require_proc!(gl.unmap_named_buffer, "glUnmapNamedBuffer");
    let res = (|| {
        wd.beat("dsa_map_buf", 0);
        let expected: Vec<u32> = (0..128u32).map(|i| 0xCAFE_0000 ^ (i * 17)).collect();
        let mut buf: GLuint = 0;
        let mut got = vec![0u32; 128];
        unsafe {
            create_buffers(1, &mut buf);
            named_storage(
                buf,
                (128 * 4) as GLsizeiptr,
                ptr::null(),
                GL_MAP_WRITE_BIT | GL_MAP_READ_BIT,
            );
            let wptr = map_named(buf, 0, (128 * 4) as GLsizeiptr, GL_MAP_WRITE_BIT) as *mut u32;
            if wptr.is_null() {
                fx.delete_buffers(&[buf]);
                return Err("glMapNamedBufferRange(WRITE) returned null".into());
            }
            ptr::copy_nonoverlapping(expected.as_ptr(), wptr, 128);
            unmap_named(buf);

            let rptr = map_named(buf, 0, (128 * 4) as GLsizeiptr, GL_MAP_READ_BIT) as *const u32;
            if rptr.is_null() {
                fx.delete_buffers(&[buf]);
                return Err("glMapNamedBufferRange(READ) returned null".into());
            }
            ptr::copy_nonoverlapping(rptr, got.as_mut_ptr(), 128);
            unmap_named(buf);
        }
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA MapNamedBufferRange write+read verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_mem_dsa_map_named_buffer_range", res)
}

fn test_fmt_dsa_texture_storage_subimage(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_textures = require_proc!(gl.create_textures, "glCreateTextures");
    let tex_storage_2d = require_proc!(gl.texture_storage_2d, "glTextureStorage2D");
    let tex_sub_2d = require_proc!(gl.texture_sub_image_2d, "glTextureSubImage2D");
    let tex_param_i = require_proc!(gl.texture_parameteri, "glTextureParameteri");
    let bind_tex_unit = require_proc!(gl.bind_texture_unit, "glBindTextureUnit");
    let res = (|| {
        wd.beat("dsa_tex_sub", 0);
        let mut src = vec![0u8; 32 * 32 * 4];
        for y in 0..32usize {
            for x in 0..32usize {
                let i = (y * 32 + x) * 4;
                let col = match (x >= 16, y >= 16) {
                    (false, false) => [220u8, 40, 40, 255],
                    (true, false) => [40, 220, 40, 255],
                    (false, true) => [40, 40, 220, 255],
                    (true, true) => [230, 200, 30, 255],
                };
                src[i..i + 4].copy_from_slice(&col);
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            create_textures(GL_TEXTURE_2D, 1, &mut tex);
            tex_storage_2d(tex, 1, GL_RGBA8 as GLenum, 32, 32);
            tex_param_i(tex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            tex_param_i(tex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_param_i(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            tex_param_i(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            tex_sub_2d(tex, 0, 0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, src.as_ptr() as *const c_void);
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_tex2d);
            bind_tex_unit(0, tex);
            (gl.uniform1i)(fx.uniform_loc(fx.prog_tex2d, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_tex2d, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            bind_tex_unit(0, 0);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        check_4quads_rgba8(
            &px,
            32,
            [[220, 40, 40, 255], [40, 220, 40, 255], [40, 40, 220, 255], [230, 200, 30, 255]],
            1,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "DSA CreateTextures+Storage2D+SubImage2D+BindTextureUnit verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_dsa_texture_storage_subimage", res)
}

fn test_fmt_dsa_texture_mipmap(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_textures = require_proc!(gl.create_textures, "glCreateTextures");
    let tex_storage_2d = require_proc!(gl.texture_storage_2d, "glTextureStorage2D");
    let tex_sub_2d = require_proc!(gl.texture_sub_image_2d, "glTextureSubImage2D");
    let tex_param_i = require_proc!(gl.texture_parameteri, "glTextureParameteri");
    let gen_mip = require_proc!(gl.generate_texture_mipmap, "glGenerateTextureMipmap");
    let bind_tex_unit = require_proc!(gl.bind_texture_unit, "glBindTextureUnit");
    let res = (|| {
        wd.beat("dsa_tex_mipmap", 0);
        // 16x16 checkerboard of [240, 40, 0, 255] and [0, 200, 240, 255] -> level 4 avg = [120, 120, 120, 255]
        let mut src = vec![0u8; 16 * 16 * 4];
        for y in 0..16usize {
            for x in 0..16usize {
                let i = (y * 16 + x) * 4;
                let c = if (x + y) % 2 == 0 {
                    [240u8, 40, 0, 255]
                } else {
                    [0u8, 200, 240, 255]
                };
                src[i..i + 4].copy_from_slice(&c);
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            create_textures(GL_TEXTURE_2D, 1, &mut tex);
            tex_storage_2d(tex, 5, GL_RGBA8 as GLenum, 16, 16);
            tex_param_i(tex, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
            tex_param_i(tex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_sub_2d(tex, 0, 0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, src.as_ptr() as *const c_void);
            gen_mip(tex);
        }
        let fs = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 FragColor;
void main() { FragColor = textureLod(uTex, vUv, 4.0); }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            bind_tex_unit(0, tex);
            (gl.uniform1i)(fx.uniform_loc(prog, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            bind_tex_unit(0, 0);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [120, 120, 120, 255], 3)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA GenerateTextureMipmap level4 avg=[120,120,120] verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_dsa_texture_mipmap", res)
}

fn test_fmt_dsa_framebuffer_clear_read(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_fbos = require_proc!(gl.create_framebuffers, "glCreateFramebuffers");
    let create_textures = require_proc!(gl.create_textures, "glCreateTextures");
    let tex_storage_2d = require_proc!(gl.texture_storage_2d, "glTextureStorage2D");
    let named_fbo_tex = require_proc!(gl.named_framebuffer_texture, "glNamedFramebufferTexture");
    let check_named = require_proc!(gl.check_named_framebuffer_status, "glCheckNamedFramebufferStatus");
    let clear_named = require_proc!(gl.clear_named_framebufferfv, "glClearNamedFramebufferfv");
    let res = (|| {
        wd.beat("dsa_fbo_clear", 0);
        let mut fbo: GLuint = 0;
        let mut tex: GLuint = 0;
        let col = [51.0f32 / 255.0, 153.0 / 255.0, 204.0 / 255.0, 1.0];
        unsafe {
            create_textures(GL_TEXTURE_2D, 1, &mut tex);
            tex_storage_2d(tex, 1, GL_RGBA8 as GLenum, 32, 32);
            create_fbos(1, &mut fbo);
            named_fbo_tex(fbo, GL_COLOR_ATTACHMENT0, tex, 0);
            if let Some(db) = gl.named_framebuffer_draw_buffer {
                db(fbo, GL_COLOR_ATTACHMENT0);
            }
            if let Some(rb) = gl.named_framebuffer_read_buffer {
                rb(fbo, GL_COLOR_ATTACHMENT0);
            }
            let st = check_named(fbo, GL_FRAMEBUFFER);
            if st != GL_FRAMEBUFFER_COMPLETE {
                fx.delete_fbo_tex(fbo, tex);
                return Err(format!("DSA FBO incomplete: 0x{st:04X}"));
            }
            clear_named(fbo, GL_COLOR, 0, col.as_ptr());
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [51, 153, 204, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA CreateFramebuffers+NamedTexture+ClearNamedfv verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_dsa_framebuffer_clear_read", res)
}

fn test_fmt_dsa_framebuffer_blit(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_fbos = require_proc!(gl.create_framebuffers, "glCreateFramebuffers");
    let create_textures = require_proc!(gl.create_textures, "glCreateTextures");
    let tex_storage_2d = require_proc!(gl.texture_storage_2d, "glTextureStorage2D");
    let named_fbo_tex = require_proc!(gl.named_framebuffer_texture, "glNamedFramebufferTexture");
    let check_named = require_proc!(gl.check_named_framebuffer_status, "glCheckNamedFramebufferStatus");
    let clear_named = require_proc!(gl.clear_named_framebufferfv, "glClearNamedFramebufferfv");
    let blit_named = require_proc!(gl.blit_named_framebuffer, "glBlitNamedFramebuffer");
    let res = (|| {
        wd.beat("dsa_fbo_blit", 0);
        let mut fbos = [0u32; 2];
        let mut texs = [0u32; 2];
        let src_col = [180.0f32 / 255.0, 90.0 / 255.0, 240.0 / 255.0, 1.0];
        let zero = [0.0f32, 0.0, 0.0, 1.0];
        unsafe {
            create_textures(GL_TEXTURE_2D, 2, texs.as_mut_ptr());
            create_fbos(2, fbos.as_mut_ptr());
            for i in 0..2 {
                tex_storage_2d(texs[i], 1, GL_RGBA8 as GLenum, 32, 32);
                named_fbo_tex(fbos[i], GL_COLOR_ATTACHMENT0, texs[i], 0);
                if check_named(fbos[i], GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE {
                    fx.delete_fbo_tex(fbos[0], texs[0]);
                    fx.delete_fbo_tex(fbos[1], texs[1]);
                    return Err(format!("DSA blit FBO[{i}] incomplete"));
                }
            }
            clear_named(fbos[0], GL_COLOR, 0, src_col.as_ptr());
            clear_named(fbos[1], GL_COLOR, 0, zero.as_ptr());
            blit_named(
                fbos[0],
                fbos[1],
                0,
                0,
                32,
                32,
                0,
                0,
                32,
                32,
                GL_COLOR_BUFFER_BIT,
                GL_NEAREST as GLenum,
            );
        }
        let px = fx.read_fbo_rgba8(fbos[1], 32, 32);
        fx.delete_fbo_tex(fbos[0], texs[0]);
        fx.delete_fbo_tex(fbos[1], texs[1]);

        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [180, 90, 240, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA BlitNamedFramebuffer verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_dsa_framebuffer_blit", res)
}

fn test_pipe_dsa_vao_vertex_binding(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_vaos = require_proc!(gl.create_vertex_arrays, "glCreateVertexArrays");
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let vao_vbuf = require_proc!(gl.vertex_array_vertex_buffer, "glVertexArrayVertexBuffer");
    let vao_ebuf = require_proc!(gl.vertex_array_element_buffer, "glVertexArrayElementBuffer");
    let vao_enable = require_proc!(gl.enable_vertex_array_attrib, "glEnableVertexArrayAttrib");
    let vao_fmt = require_proc!(gl.vertex_array_attrib_format, "glVertexArrayAttribFormat");
    let vao_bind = require_proc!(gl.vertex_array_attrib_binding, "glVertexArrayAttribBinding");
    let res = (|| {
        wd.beat("dsa_vao", 0);
        let verts: [f32; 16] = [
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let mut vao: GLuint = 0;
        let mut bufs = [0u32; 2];
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            create_buffers(2, bufs.as_mut_ptr());
            named_storage(bufs[0], size_of::<[f32; 16]>() as GLsizeiptr, verts.as_ptr() as *const c_void, 0);
            named_storage(bufs[1], size_of::<[u16; 6]>() as GLsizeiptr, idx.as_ptr() as *const c_void, 0);

            create_vaos(1, &mut vao);
            vao_vbuf(vao, 0, bufs[0], 0, 16);
            vao_ebuf(vao, bufs[1]);
            vao_enable(vao, 0);
            vao_fmt(vao, 0, 2, GL_FLOAT, GL_FALSE, 0);
            vao_bind(vao, 0, 0);
            vao_enable(vao, 1);
            vao_fmt(vao, 1, 2, GL_FLOAT, GL_FALSE, 8);
            vao_bind(vao, 1, 0);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 75.0 / 255.0, 210.0 / 255.0, 130.0 / 255.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
            (gl.bind_vertex_array)(vao);
            (fx.wgl().gl_draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, ptr::null());
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&bufs);

        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [75, 210, 130, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "DSA VAO VertexBuffer+ElementBuffer+AttribFormat verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_dsa_vao_vertex_binding", res)
}

fn test_pipe_dsa_vao_multi_stream_divisor(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 5) { Ok(g) => g, Err(s) => return s };
    let create_vaos = require_proc!(gl.create_vertex_arrays, "glCreateVertexArrays");
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let vao_vbuf = require_proc!(gl.vertex_array_vertex_buffer, "glVertexArrayVertexBuffer");
    let vao_enable = require_proc!(gl.enable_vertex_array_attrib, "glEnableVertexArrayAttrib");
    let vao_fmt = require_proc!(gl.vertex_array_attrib_format, "glVertexArrayAttribFormat");
    let vao_bind = require_proc!(gl.vertex_array_attrib_binding, "glVertexArrayAttribBinding");
    let vao_div = require_proc!(gl.vertex_array_binding_divisor, "glVertexArrayBindingDivisor");
    let res = (|| {
        wd.beat("dsa_vao_divisor", 0);
        let vs = r#"#version 450 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aOffset;
layout(location = 2) in vec3 aColor;
out vec3 vColor;
void main() {
    gl_Position = vec4(aPos + aOffset, 0.0, 1.0);
    vColor = aColor;
}
"#;
        let fs = r#"#version 450 core
in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        // Unit quadrant [0, 1]^2
        let quad: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        // Per-instance: (offset_x, offset_y, r, g, b)
        let inst: [f32; 20] = [
            -1.0, -1.0, 1.0, 0.0, 0.0, // BL red
             0.0, -1.0, 0.0, 1.0, 0.0, // BR green
            -1.0,  0.0, 0.0, 0.0, 1.0, // TL blue
             0.0,  0.0, 1.0, 1.0, 0.0, // TR yellow
        ];
        let mut vao: GLuint = 0;
        let mut bufs = [0u32; 2];
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            create_buffers(2, bufs.as_mut_ptr());
            named_storage(bufs[0], size_of::<[f32; 12]>() as GLsizeiptr, quad.as_ptr() as *const c_void, 0);
            named_storage(bufs[1], size_of::<[f32; 20]>() as GLsizeiptr, inst.as_ptr() as *const c_void, 0);

            create_vaos(1, &mut vao);
            vao_vbuf(vao, 0, bufs[0], 0, 8);
            vao_vbuf(vao, 1, bufs[1], 0, 20);
            vao_div(vao, 1, 1);

            vao_enable(vao, 0);
            vao_fmt(vao, 0, 2, GL_FLOAT, GL_FALSE, 0);
            vao_bind(vao, 0, 0);

            vao_enable(vao, 1);
            vao_fmt(vao, 1, 2, GL_FLOAT, GL_FALSE, 0);
            vao_bind(vao, 1, 1);

            vao_enable(vao, 2);
            vao_fmt(vao, 2, 3, GL_FLOAT, GL_FALSE, 8);
            vao_bind(vao, 2, 1);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(vao);
            (gl.draw_arrays_instanced)(GL_TRIANGLES, 0, 6, 4);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&bufs);

        check_4quads_rgba8(
            &px,
            32,
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]],
            1,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "DSA VAO 2-stream + BindingDivisor instancing verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_dsa_vao_multi_stream_divisor", res)
}

// ===========================================================================
// 5. Shared WGL Contexts (4 tests — CRITICAL for Blender/OBS/Chromium/Zink!)
// ===========================================================================

fn test_sync_shared_ctx_tex_upload_same_thread(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shared_ctx_tex", 0);
        let wgl = fx.wgl();
        let shared_ctx = fx.ctx.create_shared_context()?;
        let _restore = RestorePrimaryCtx(&fx.ctx);

        // Context A: create & upload 32x32 4-quadrant texture + glFenceSync + glFlush
        let mut src = vec![0u8; 32 * 32 * 4];
        for y in 0..32usize {
            for x in 0..32usize {
                let i = (y * 32 + x) * 4;
                let c = match (x >= 16, y >= 16) {
                    (false, false) => [200u8, 40, 60, 255],
                    (true, false) => [50, 210, 70, 255],
                    (false, true) => [40, 90, 230, 255],
                    (true, true) => [240, 220, 40, 255],
                };
                src[i..i + 4].copy_from_slice(&c);
            }
        }
        let mut shared_tex: GLuint = 0;
        let sync: GLsync;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut shared_tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, shared_tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                32,
                32,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                src.as_ptr() as *const c_void,
            );
            sync = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (wgl.gl_flush)();
        }

        // Switch to Context B (same thread): wait on A's sync, create B's local FBO+VAO, sample A's texture!
        shared_ctx.make_current()?;
        unsafe { (gl.wait_sync)(sync, 0, GL_TIMEOUT_IGNORED) };
        wait_fence(gl, sync)?;

        let (fbo_b, tex_b) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao_b: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao_b);
            (gl.bind_vertex_array)(vao_b);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, fx.quad_vbo); // shared VBO from A!
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_b);
            (wgl.gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_tex2d); // shared program from A!
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, shared_tex);
            (gl.uniform1i)(fx.uniform_loc(fx.prog_tex2d, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_tex2d, "uZ"), 0.0);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
        }
        let px = fx.read_fbo_rgba8(fbo_b, 32, 32);
        unsafe {
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao_b);
        }
        fx.delete_fbo_tex(fbo_b, tex_b);
        let b_err = wgl.drain_gl_errors();

        // Restore Context A and clean up shared objects + Context B
        fx.ctx.make_current()?;
        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
        }
        fx.delete_textures(&[shared_tex]);
        drop(shared_ctx);

        if let Some(e) = b_err {
            return Err(format!("GL error in shared Context B: 0x{e:04X}"));
        }
        check_4quads_rgba8(
            &px,
            32,
            [[200, 40, 60, 255], [50, 210, 70, 255], [40, 90, 230, 255], [240, 220, 40, 255]],
            1,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "Shared WGL ctx A->B texture+VBO+program+sync verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_shared_ctx_tex_upload_same_thread", res)
}

fn test_sync_shared_ctx_fbo_render_to_b(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shared_ctx_fbo", 0);
        let wgl = fx.wgl();
        let shared_ctx = fx.ctx.create_shared_context()?;
        let _restore = RestorePrimaryCtx(&fx.ctx);

        // Context A renders a colored quad into FBO A's color texture
        let (fbo_a, tex_a) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_a);
            (wgl.gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(90.0 / 255.0, 175.0 / 255.0, 245.0 / 255.0, 1.0, 0.0);
        let sync = unsafe {
            let s = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (wgl.gl_flush)();
            s
        };

        // Switch to Context B: wait sync, sample Context A's rendered FBO texture!
        shared_ctx.make_current()?;
        unsafe { (gl.wait_sync)(sync, 0, GL_TIMEOUT_IGNORED) };
        wait_fence(gl, sync)?;

        let (fbo_b, tex_b) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao_b: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao_b);
            (gl.bind_vertex_array)(vao_b);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, fx.quad_vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_b);
            (wgl.gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_tex2d);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex_a);
            (gl.uniform1i)(fx.uniform_loc(fx.prog_tex2d, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_tex2d, "uZ"), 0.0);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
        }
        let px = fx.read_fbo_rgba8(fbo_b, 32, 32);
        unsafe {
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao_b);
        }
        fx.delete_fbo_tex(fbo_b, tex_b);
        let b_err = wgl.drain_gl_errors();

        fx.ctx.make_current()?;
        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
        }
        fx.delete_fbo_tex(fbo_a, tex_a);
        drop(shared_ctx);

        if let Some(e) = b_err {
            return Err(format!("GL error in shared Context B: 0x{e:04X}"));
        }
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [90, 175, 245, 255], 1)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(crc),
            notes: "Shared WGL ctx A FBO render -> B sample verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_shared_ctx_fbo_render_to_b", res)
}

fn test_sync_shared_ctx_cross_thread_tex(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shared_ctx_mt", 0);
        let wgl = fx.wgl();
        let shared_ctx = fx.ctx.create_shared_context()?;

        // Thread 1 (Context A stays current!): render to FBO A texture + fence + flush
        let (fbo_a, tex_a) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_a);
            (wgl.gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(215.0 / 255.0, 110.0 / 255.0, 45.0 / 255.0, 1.0, 0.0);
        let sync = unsafe {
            let s = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (wgl.gl_flush)();
            s
        };

        // Pass Copy function pointers & integer handles to OS Thread 2
        let hglrc_b_addr = shared_ctx.hglrc_addr();
        let sync_addr = sync as usize;
        let quad_vbo = fx.quad_vbo;
        let prog_tex2d = fx.prog_tex2d;
        let loc_tex = fx.uniform_loc(prog_tex2d, "uTex");
        let loc_z = fx.uniform_loc(prog_tex2d, "uZ");

        let fn_wait_sync = gl.wait_sync;
        let fn_client_wait_sync = gl.client_wait_sync;
        let fn_gen_vaos = gl.gen_vertex_arrays;
        let fn_bind_vao = gl.bind_vertex_array;
        let fn_del_vaos = gl.delete_vertex_arrays;
        let fn_bind_buf = gl.bind_buffer;
        let fn_enable_attr = gl.enable_vertex_attrib_array;
        let fn_attr_ptr = gl.vertex_attrib_pointer;
        let fn_gen_fbos = gl.gen_framebuffers;
        let fn_bind_fbo = gl.bind_framebuffer;
        let fn_fbo_tex2d = gl.framebuffer_texture_2d;
        let fn_check_fbo = gl.check_framebuffer_status;
        let fn_del_fbos = gl.delete_framebuffers;
        let fn_draw_bufs = gl.draw_buffers;
        let fn_use_prog = gl.use_program;
        let fn_active_tex = gl.active_texture;
        let fn_u1i = gl.uniform1i;
        let fn_u1f = gl.uniform1f;

        let worker = std::thread::spawn(move || -> Result<Vec<u8>, String> {
            let win2 = TestWindow::new("Helios GL Shared Thread2", 64, 64, false)?;
            wgl.setup_window_pixel_format(win2.hdc())?;
            wgl.make_current_raw(win2.hdc(), hglrc_b_addr as Hglrc)?;

            let run = (|| -> Result<Vec<u8>, String> {
                let s = sync_addr as GLsync;
                unsafe { fn_wait_sync(s, 0, GL_TIMEOUT_IGNORED) };
                let st = unsafe { fn_client_wait_sync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 2_000_000_000) };
                if st != GL_ALREADY_SIGNALED && st != GL_CONDITION_SATISFIED {
                    return Err(format!("Thread 2 glClientWaitSync failed: 0x{st:04X}"));
                }

                let mut fbo_b: GLuint = 0;
                let mut tex_b: GLuint = 0;
                let mut vao_b: GLuint = 0;
                let mut px = vec![0u8; 32 * 32 * 4];
                unsafe {
                    (wgl.gl_gen_textures)(1, &mut tex_b);
                    (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex_b);
                    (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                    (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                    (wgl.gl_tex_image_2d)(
                        GL_TEXTURE_2D,
                        0,
                        GL_RGBA8,
                        32,
                        32,
                        0,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        ptr::null(),
                    );
                    fn_gen_fbos(1, &mut fbo_b);
                    fn_bind_fbo(GL_FRAMEBUFFER, fbo_b);
                    fn_fbo_tex2d(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_b, 0);
                    let att = GL_COLOR_ATTACHMENT0;
                    fn_draw_bufs(1, &att);
                    let fbo_st = fn_check_fbo(GL_FRAMEBUFFER);
                    if fbo_st != GL_FRAMEBUFFER_COMPLETE {
                        fn_bind_fbo(GL_FRAMEBUFFER, 0);
                        fn_del_fbos(1, &fbo_b);
                        (wgl.gl_delete_textures)(1, &tex_b);
                        return Err(format!("Thread 2 FBO incomplete: 0x{fbo_st:04X}"));
                    }

                    fn_gen_vaos(1, &mut vao_b);
                    fn_bind_vao(vao_b);
                    fn_bind_buf(GL_ARRAY_BUFFER, quad_vbo);
                    fn_enable_attr(0);
                    fn_attr_ptr(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
                    fn_enable_attr(1);
                    fn_attr_ptr(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

                    (wgl.gl_viewport)(0, 0, 32, 32);
                    fn_use_prog(prog_tex2d);
                    fn_active_tex(GL_TEXTURE0);
                    (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex_a);
                    if loc_tex >= 0 {
                        fn_u1i(loc_tex, 0);
                    }
                    if loc_z >= 0 {
                        fn_u1f(loc_z, 0.0);
                    }
                    (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
                    (wgl.gl_finish)();
                    if let Some(rb) = wgl.gl_read_buffer {
                        rb(GL_COLOR_ATTACHMENT0);
                    }
                    (wgl.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                    (wgl.gl_read_pixels)(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, px.as_mut_ptr() as *mut c_void);

                    fn_bind_vao(0);
                    fn_del_vaos(1, &vao_b);
                    fn_bind_fbo(GL_FRAMEBUFFER, 0);
                    fn_del_fbos(1, &fbo_b);
                    (wgl.gl_delete_textures)(1, &tex_b);
                }
                if let Some(err) = wgl.drain_gl_errors() {
                    return Err(format!("Thread 2 GL error: 0x{err:04X}"));
                }
                Ok(px)
            })();

            wgl.unbind_current();
            drop(win2);
            run
        });

        let px_thread2 = worker
            .join()
            .map_err(|_| "shared-ctx worker thread panicked".to_string())??;

        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
        }
        fx.delete_fbo_tex(fbo_a, tex_a);
        drop(shared_ctx);

        let crc = verify_rgba8_solid(&px_thread2, 32, 32, 32 * 4, [215, 110, 45, 255], 1)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(crc),
            notes: "Cross-thread shared WGL ctx A(T1)->B(T2) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_shared_ctx_cross_thread_tex", res)
}

fn test_sync_shared_ctx_compute_ssbo_pingpong(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(s) => return s,
    };
    let res = (|| {
        wd.beat("shared_ctx_ssbo", 0);
        let wgl = fx.wgl();
        let shared_ctx = fx.ctx.create_shared_context()?;
        let _restore = RestorePrimaryCtx(&fx.ctx);

        let cs = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Data { uint vals[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    vals[i] = vals[i] * 3u + 7u;
}
"#;
        let prog = gl.build_compute(cs)?;
        let init: Vec<u32> = (1..=256u32).collect();
        let expected: Vec<u32> = init.iter().map(|&v| v * 3 + 7).collect();
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &init, GL_DYNAMIC_COPY);
        let sync_a = unsafe {
            let s = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (wgl.gl_flush)();
            s
        };

        // Context B runs compute shader mutating shared SSBO + emits fence sync_b
        shared_ctx.make_current()?;
        unsafe {
            (gl.wait_sync)(sync_a, 0, GL_TIMEOUT_IGNORED);
            (gl.use_program)(prog);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            dispatch(4, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        }
        let sync_b = unsafe {
            let s = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (wgl.gl_flush)();
            s
        };
        let b_err = wgl.drain_gl_errors();

        // Context A waits on sync_b and reads back mutated SSBO!
        fx.ctx.make_current()?;
        unsafe { (gl.wait_sync)(sync_b, 0, GL_TIMEOUT_IGNORED) };
        wait_fence(gl, sync_b)?;
        let got: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, 256);

        unsafe {
            if !sync_a.is_null() {
                (gl.delete_sync)(sync_a);
            }
            if !sync_b.is_null() {
                (gl.delete_sync)(sync_b);
            }
            (gl.delete_program)(prog);
        }
        fx.delete_buffers(&[ssbo]);
        drop(shared_ctx);

        if let Some(e) = b_err {
            return Err(format!("GL error in shared Context B compute: 0x{e:04X}"));
        }
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "Shared WGL ctx A upload -> B compute SSBO -> A readback verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_shared_ctx_compute_ssbo_pingpong", res)
}

// ===========================================================================
// 6. Advanced GL 4.6 Features & Extra Formats (37 tests)
// ===========================================================================

fn build_separable_program(
    gl: &GlProcs,
    create_spv: FnGlCreateShaderProgramv,
    stage: GLenum,
    src: &str,
) -> Result<GLuint, String> {
    let csrc = CString::new(src).map_err(|_| "SSO shader contains NUL".to_string())?;
    let ptr = csrc.as_ptr();
    let prog = unsafe { create_spv(stage, 1, &ptr) };
    if prog == 0 {
        return Err(format!("glCreateShaderProgramv(0x{stage:X}) returned 0"));
    }
    let mut status: GLint = 0;
    unsafe { (gl.get_programiv)(prog, GL_LINK_STATUS, &mut status) };
    if status == 0 {
        let mut len: GLint = 0;
        unsafe { (gl.get_programiv)(prog, GL_INFO_LOG_LENGTH, &mut len) };
        let mut buf = vec![0u8; (len.max(1) as usize).min(2048)];
        let mut written: GLsizei = 0;
        unsafe {
            (gl.get_program_info_log)(prog, buf.len() as GLsizei, &mut written, buf.as_mut_ptr() as *mut c_char);
            (gl.delete_program)(prog);
        }
        let log = String::from_utf8_lossy(&buf[..written.max(0) as usize]);
        return Err(format!("SSO program link failed: {}", log.trim()));
    }
    Ok(prog)
}

fn test_pipe_separate_shader_objects(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 1) { Ok(g) => g, Err(s) => return s };
    let create_spv = require_proc!(gl.create_shader_programv, "glCreateShaderProgramv");
    let use_stages = require_proc!(gl.use_program_stages, "glUseProgramStages");
    let bind_pipe = require_proc!(gl.bind_program_pipeline, "glBindProgramPipeline");
    let del_pipes = require_proc!(gl.delete_program_pipelines, "glDeleteProgramPipelines");
    let gen_or_create = gl.create_program_pipelines.or(gl.gen_program_pipelines);
    let make_pipes = require_proc!(gen_or_create, "glCreateProgramPipelines");
    let res = (|| {
        wd.beat("sso_basic", 0);
        let vs_src = r#"#version 450 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUv;
out gl_PerVertex { vec4 gl_Position; };
layout(location = 0) out vec2 vUv;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vUv = aUv;
}
"#;
        let fs_src = r#"#version 450 core
layout(location = 0) in vec2 vUv;
out vec4 FragColor;
void main() { FragColor = vec4(0.25, 0.75, 0.50, 1.0); }
"#;
        let vs_prog = build_separable_program(gl, create_spv, GL_VERTEX_SHADER, vs_src)?;
        let fs_prog = match build_separable_program(gl, create_spv, GL_FRAGMENT_SHADER, fs_src) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(vs_prog) };
                return Err(e);
            }
        };
        let mut pipe: GLuint = 0;
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            make_pipes(1, &mut pipe);
            use_stages(pipe, GL_VERTEX_SHADER_BIT, vs_prog);
            use_stages(pipe, GL_FRAGMENT_SHADER_BIT, fs_prog);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(0);
            bind_pipe(pipe);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            bind_pipe(0);
            del_pipes(1, &pipe);
            (gl.delete_program)(vs_prog);
            (gl.delete_program)(fs_prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [64, 191, 128, 255], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "Separate Shader Objects (ProgramPipeline VS+FS) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_separate_shader_objects", res)
}

fn test_pipe_sso_program_uniform_swap(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 1) { Ok(g) => g, Err(s) => return s };
    let create_spv = require_proc!(gl.create_shader_programv, "glCreateShaderProgramv");
    let use_stages = require_proc!(gl.use_program_stages, "glUseProgramStages");
    let bind_pipe = require_proc!(gl.bind_program_pipeline, "glBindProgramPipeline");
    let del_pipes = require_proc!(gl.delete_program_pipelines, "glDeleteProgramPipelines");
    let prog_u4f = require_proc!(gl.program_uniform4f, "glProgramUniform4f");
    let gen_or_create = gl.create_program_pipelines.or(gl.gen_program_pipelines);
    let make_pipes = require_proc!(gen_or_create, "glCreateProgramPipelines");
    let res = (|| {
        wd.beat("sso_swap", 0);
        let vs_src = r#"#version 450 core
layout(location = 0) in vec2 aPos;
out gl_PerVertex { vec4 gl_Position; };
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let fs_a = r#"#version 450 core
uniform vec4 uCol;
out vec4 FragColor;
void main() { FragColor = uCol; }
"#;
        let fs_b = r#"#version 450 core
out vec4 FragColor;
void main() { FragColor = vec4(0.1, 0.9, 0.8, 1.0); }
"#;
        let vs_prog = build_separable_program(gl, create_spv, GL_VERTEX_SHADER, vs_src)?;
        let fs_prog_a = build_separable_program(gl, create_spv, GL_FRAGMENT_SHADER, fs_a)?;
        let fs_prog_b = build_separable_program(gl, create_spv, GL_FRAGMENT_SHADER, fs_b)?;
        let loc_col = fx.uniform_loc(fs_prog_a, "uCol");
        let mut pipe: GLuint = 0;
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            make_pipes(1, &mut pipe);
            use_stages(pipe, GL_VERTEX_SHADER_BIT, vs_prog);
            use_stages(pipe, GL_FRAGMENT_SHADER_BIT, fs_prog_a);
            if loc_col >= 0 {
                prog_u4f(fs_prog_a, loc_col, 0.8, 0.2, 0.4, 1.0);
            }

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(0);
            bind_pipe(pipe);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
        }
        let px_a = fx.read_fbo_rgba8(fbo, 32, 32);

        // Hot-swap fragment stage on the SAME pipeline to fs_prog_b!
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            use_stages(pipe, GL_FRAGMENT_SHADER_BIT, fs_prog_b);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            bind_pipe(0);
            del_pipes(1, &pipe);
            (gl.delete_program)(vs_prog);
            (gl.delete_program)(fs_prog_a);
            (gl.delete_program)(fs_prog_b);
        }
        let px_b = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);

        verify_rgba8_solid(&px_a, 32, 32, 32 * 4, [204, 51, 102, 255], 2)?;
        let crc = verify_rgba8_solid(&px_b, 32, 32, 32 * 4, [26, 230, 204, 255], 2)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(crc),
            notes: "SSO ProgramUniform4f + hot-swap FS stage verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_sso_program_uniform_swap", res)
}

fn test_fmt_texture_view_rgba8_as_r32ui(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let tex_storage_2d = require_proc!(gl.tex_storage_2d, "glTexStorage2D");
    let tex_view = require_proc!(gl.texture_view, "glTextureView");
    let res = (|| {
        wd.beat("tex_view_r32ui", 0);
        let wgl = fx.wgl();
        // RGBA8 bytes [0x11, 0x22, 0x33, 0x44] -> little-endian packed R32UI = 0x44332211
        let mut src = Vec::with_capacity(16 * 16 * 4);
        for _ in 0..(16 * 16) {
            src.extend_from_slice(&[0x11u8, 0x22, 0x33, 0x44]);
        }
        let mut orig: GLuint = 0;
        let mut view: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut orig);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, orig);
            tex_storage_2d(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 16, 16);
            (wgl.gl_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, src.as_ptr() as *const c_void);

            (wgl.gl_gen_textures)(1, &mut view);
            tex_view(view, GL_TEXTURE_2D, orig, GL_R32UI as GLenum, 0, 1, 0, 1);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, view);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
        let fs = r#"#version 430 core
in vec2 vUv;
uniform usampler2D uTex;
out uint FragVal;
void main() { FragVal = texelFetch(uTex, ivec2(gl_FragCoord.xy), 0).r; }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, view);
            (gl.uniform1i)(fx.uniform_loc(prog, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let got = fx.read_fbo_u32(fbo, 16, 16, GL_RED_INTEGER, 1);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[view, orig]);

        let expected = vec![0x4433_2211u32; 16 * 16];
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "glTextureView RGBA8->R32UI packed 0x44332211 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_texture_view_rgba8_as_r32ui", res)
}

fn test_fmt_texture_view_2d_array_slice(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let tex_storage_3d = require_proc!(gl.tex_storage_3d, "glTexStorage3D");
    let tex_view = require_proc!(gl.texture_view, "glTextureView");
    let res = (|| {
        wd.beat("tex_view_slice", 0);
        let wgl = fx.wgl();
        let layer_cols: [[u8; 4]; 4] = [
            [250, 20, 20, 255],
            [20, 250, 20, 255],
            [45, 130, 240, 255], // layer 2 target
            [240, 240, 30, 255],
        ];
        let mut arr: GLuint = 0;
        let mut view: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut arr);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D_ARRAY, arr);
            tex_storage_3d(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8 as GLenum, 16, 16, 4);
            for (layer, col) in layer_cols.iter().enumerate() {
                let data: Vec<u8> = col.iter().copied().cycle().take(16 * 16 * 4).collect();
                (gl.tex_sub_image_3d)(
                    GL_TEXTURE_2D_ARRAY,
                    0,
                    0,
                    0,
                    layer as GLint,
                    16,
                    16,
                    1,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    data.as_ptr() as *const c_void,
                );
            }
            (wgl.gl_gen_textures)(1, &mut view);
            tex_view(view, GL_TEXTURE_2D, arr, GL_RGBA8 as GLenum, 0, 1, 2, 1);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, view);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(view);
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[view, arr]);

        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, layer_cols[2], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "glTextureView 2D_ARRAY layer 2 -> 2D verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_texture_view_2d_array_slice", res)
}

fn test_fmt_tex_cubemap_array_12_faces(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 2) { Ok(g) => g, Err(s) => return s };
    let tex_storage_3d = require_proc!(gl.tex_storage_3d, "glTexStorage3D");
    let res = (|| {
        wd.beat("cubemap_array", 0);
        let wgl = fx.wgl();
        let face_cols: [[u8; 4]; 12] = [
            [240, 20, 20, 255], [20, 240, 20, 255], [20, 20, 240, 255],
            [240, 240, 20, 255], [240, 20, 240, 255], [20, 240, 240, 255],
            [180, 90, 30, 255], [30, 180, 90, 255], [90, 30, 180, 255],
            [180, 180, 90, 255], [180, 90, 180, 255], [90, 180, 180, 255],
        ];
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_CUBE_MAP_ARRAY, tex);
            tex_storage_3d(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA8 as GLenum, 8, 8, 12);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            for (slice, col) in face_cols.iter().enumerate() {
                let data: Vec<u8> = col.iter().copied().cycle().take(8 * 8 * 4).collect();
                (gl.tex_sub_image_3d)(
                    GL_TEXTURE_CUBE_MAP_ARRAY,
                    0,
                    0,
                    0,
                    slice as GLint,
                    8,
                    8,
                    1,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    data.as_ptr() as *const c_void,
                );
            }
        }
        let fs = r#"#version 420 core
in vec2 vUv;
uniform samplerCubeArray uCubeArr;
uniform vec3 uDir;
uniform float uLayer;
out vec4 FragColor;
void main() { FragColor = texture(uCubeArr, vec4(uDir, uLayer)); }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(8, 8)?;
        let dirs: [(f32, f32, f32); 6] = [
            (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
        ];
        let mut combined_crc = 0u32;
        for (slice, &expected) in face_cols.iter().enumerate() {
            let layer = (slice / 6) as f32;
            let (dx, dy, dz) = dirs[slice % 6];
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (wgl.gl_viewport)(0, 0, 8, 8);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (wgl.gl_bind_texture)(GL_TEXTURE_CUBE_MAP_ARRAY, tex);
                (gl.uniform1i)(fx.uniform_loc(prog, "uCubeArr"), 0);
                (gl.uniform3f)(fx.uniform_loc(prog, "uDir"), dx, dy, dz);
                (gl.uniform1f)(fx.uniform_loc(prog, "uLayer"), layer);
                (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 8, 8);
            if let Err(e) = check_pixel_rgba8(&format!("slice_{slice}"), sample_rgba8(&px, 8, 4, 4), expected, 1) {
                unsafe { (gl.delete_program)(prog) };
                fx.delete_fbo_tex(fbo, fbo_tex);
                fx.delete_textures(&[tex]);
                return Err(e);
            }
            combined_crc ^= crc32(&px).rotate_left(slice as u32);
        }
        unsafe { (gl.delete_program)(prog) };
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);
        Ok(TestMetrics {
            frames: 12,
            crc32: Some(combined_crc),
            notes: "GL_TEXTURE_CUBE_MAP_ARRAY 2x6=12 faces verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_tex_cubemap_array_12_faces", res)
}

fn test_pipe_gs_layered_render_4_layers(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let fbo_tex_all = require_proc!(gl.framebuffer_texture, "glFramebufferTexture");
    let fbo_tex_layer = require_proc!(gl.framebuffer_texture_layer, "glFramebufferTextureLayer");
    let res = (|| {
        wd.beat("gs_layered", 0);
        let wgl = fx.wgl();
        let vs = r#"#version 400 core
void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }
"#;
        let gs = r#"#version 400 core
layout(points, invocations = 4) in;
layout(triangle_strip, max_vertices = 4) out;
out vec4 vColor;
void main() {
    gl_Layer = gl_InvocationID;
    vec4 cols[4] = vec4[4](
        vec4(0.9, 0.1, 0.1, 1.0),
        vec4(0.1, 0.9, 0.1, 1.0),
        vec4(0.1, 0.2, 0.9, 1.0),
        vec4(0.9, 0.8, 0.1, 1.0)
    );
    vColor = cols[gl_InvocationID];
    vec2 q[4] = vec2[4](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    for (int i = 0; i < 4; ++i) {
        gl_Position = vec4(q[i], 0.0, 1.0);
        EmitVertex();
    }
    EndPrimitive();
}
"#;
        let fs = r#"#version 400 core
in vec4 vColor;
out vec4 FragColor;
void main() { FragColor = vColor; }
"#;
        let prog = gl.build_vs_gs_fs(vs, gs, fs)?;
        let mut tex_arr: GLuint = 0;
        let mut fbo: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex_arr);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D_ARRAY, tex_arr);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (gl.tex_image_3d)(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 16, 16, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, ptr::null());

            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            fbo_tex_all(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex_arr, 0);
            let att = GL_COLOR_ATTACHMENT0;
            (gl.draw_buffers)(1, &att);
        }
        let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if st != GL_FRAMEBUFFER_COMPLETE {
            unsafe { (gl.delete_program)(prog) };
            fx.delete_fbo_tex(fbo, tex_arr);
            return Err(format!("layered FBO incomplete: 0x{st:04X}"));
        }
        unsafe {
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.empty_vao);
            (wgl.gl_draw_arrays)(GL_POINTS, 0, 1); // ONE draw writes all 4 layers!
            (gl.delete_program)(prog);
        }

        let expected: [[u8; 4]; 4] = [
            [230, 26, 26, 255],
            [26, 230, 26, 255],
            [26, 51, 230, 255],
            [230, 204, 26, 255],
        ];
        let mut combined_crc = 0u32;
        for (layer, &exp) in expected.iter().enumerate() {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                fbo_tex_layer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex_arr, 0, layer as GLint);
            }
            let px = fx.read_fbo_rgba8(fbo, 16, 16);
            if let Err(e) = verify_rgba8_solid(&px, 16, 16, 16 * 4, exp, 2) {
                fx.delete_fbo_tex(fbo, tex_arr);
                return Err(format!("layer {layer}: {e}"));
            }
            combined_crc ^= crc32(&px).rotate_left((layer as u32) * 7);
        }
        fx.delete_fbo_tex(fbo, tex_arr);
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(combined_crc),
            notes: "GS gl_Layer single-draw 4-layer 2D_ARRAY verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_gs_layered_render_4_layers", res)
}

fn test_pipe_gs_multi_viewport_4(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 1) { Ok(g) => g, Err(s) => return s };
    let vp_idx = require_proc!(gl.viewport_indexedf, "glViewportIndexedf");
    let res = (|| {
        wd.beat("gs_multi_vp", 0);
        let wgl = fx.wgl();
        let vs = r#"#version 410 core
void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }
"#;
        let gs = r#"#version 410 core
layout(points, invocations = 4) in;
layout(triangle_strip, max_vertices = 4) out;
out vec4 vColor;
void main() {
    gl_ViewportIndex = gl_InvocationID;
    vec4 cols[4] = vec4[4](
        vec4(1.0, 0.0, 0.0, 1.0),
        vec4(0.0, 1.0, 0.0, 1.0),
        vec4(0.0, 0.0, 1.0, 1.0),
        vec4(1.0, 1.0, 0.0, 1.0)
    );
    vColor = cols[gl_InvocationID];
    vec2 q[4] = vec2[4](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
    for (int i = 0; i < 4; ++i) {
        gl_Position = vec4(q[i], 0.0, 1.0);
        EmitVertex();
    }
    EndPrimitive();
}
"#;
        let fs = r#"#version 410 core
in vec4 vColor;
out vec4 FragColor;
void main() { FragColor = vColor; }
"#;
        let prog = gl.build_vs_gs_fs(vs, gs, fs)?;
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            vp_idx(0, 0.0, 0.0, 32.0, 32.0);
            vp_idx(1, 32.0, 0.0, 32.0, 32.0);
            vp_idx(2, 0.0, 32.0, 32.0, 32.0);
            vp_idx(3, 32.0, 32.0, 32.0, 32.0);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.empty_vao);
            (wgl.gl_draw_arrays)(GL_POINTS, 0, 1);
            // Restore all viewports
            (wgl.gl_viewport)(0, 0, 256, 256);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);

        check_4quads_rgba8(
            &px,
            64,
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]],
            1,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "GS gl_ViewportIndex + glViewportIndexedf 4-VP verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_gs_multi_viewport_4", res)
}

fn test_pipe_draw_id_multi_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 6) { Ok(g) => g, Err(s) => return s };
    let mdi = require_proc!(gl.multi_draw_arrays_indirect, "glMultiDrawArraysIndirect");
    let res = (|| {
        wd.beat("draw_id_mdi", 0);
        let vs = r#"#version 460 core
out vec3 vColor;
void main() {
    vec2 unit[6] = vec2[6](
        vec2(0,0), vec2(1,0), vec2(1,1),
        vec2(0,0), vec2(1,1), vec2(0,1)
    );
    vec2 offs[4] = vec2[4](vec2(-1,-1), vec2(0,-1), vec2(-1,0), vec2(0,0));
    vec3 cols[4] = vec3[4](vec3(1,0,0), vec3(0,1,0), vec3(0,0,1), vec3(1,0,1));
    int d = gl_DrawID & 3;
    gl_Position = vec4(unit[gl_VertexID % 6] + offs[d], 0.0, 1.0);
    vColor = cols[d];
}
"#;
        let fs = r#"#version 460 core
in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        // 4 DrawArraysIndirectCommand structs: [count, instanceCount, first, baseInstance]
        let cmds: [u32; 16] = [
            6, 1, 0, 0,
            6, 1, 0, 0,
            6, 1, 0, 0,
            6, 1, 0, 0,
        ];
        let ind_buf = fx.upload_buffer(GL_DRAW_INDIRECT_BUFFER, &cmds, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.empty_vao);
            (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, ind_buf);
            mdi(GL_TRIANGLES, ptr::null(), 4, 0);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[ind_buf]);

        check_4quads_rgba8(
            &px,
            32,
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 0, 255, 255]],
            1,
        )?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "GL 4.6 gl_DrawID + glMultiDrawArraysIndirect 4 draws verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_draw_id_multi_indirect", res)
}

fn test_pipe_multi_draw_elements_indirect_count(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(s) => return s,
    };
    if !fx.ctx.version.at_least(4, 6) {
        return CaseOutcome::Skip("requires GL 4.6 for glMultiDrawElementsIndirectCount".into());
    }
    let mdeic = require_proc!(
        gl.multi_draw_elements_indirect_count,
        "glMultiDrawElementsIndirectCount"
    );
    let res = (|| {
        wd.beat("mdeic_count3", 0);
        // Compute shader writes draw count = 3 into parameter buffer
        let cs = r#"#version 460 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer ParamBuf { uint drawCount; };
void main() { drawCount = 3u; }
"#;
        let cs_prog = gl.build_compute(cs)?;
        let param_buf = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0u32], GL_DYNAMIC_COPY);
        unsafe {
            (gl.use_program)(cs_prog);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, param_buf);
            dispatch(1, 1, 1);
            barrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (gl.delete_program)(cs_prog);
        }

        // 6 horizontal bands across 96x16 FBO (each 16px wide), 4 vertices per band
        let mut verts: Vec<f32> = Vec::with_capacity(6 * 4 * 5);
        let mut indices: Vec<u16> = Vec::with_capacity(6 * 6);
        let mut cmds: Vec<u32> = Vec::with_capacity(6 * 5);
        let band_cols: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0],
        ];
        for (i, col) in band_cols.iter().enumerate() {
            let x0 = -1.0 + (i as f32) * (2.0 / 6.0);
            let x1 = x0 + (2.0 / 6.0);
            verts.extend_from_slice(&[
                x0, -1.0, col[0], col[1], col[2],
                x1, -1.0, col[0], col[1], col[2],
                x1,  1.0, col[0], col[1], col[2],
                x0,  1.0, col[0], col[1], col[2],
            ]);
            let base_v = (i * 4) as u16;
            indices.extend_from_slice(&[base_v, base_v + 1, base_v + 2, base_v, base_v + 2, base_v + 3]);
            // DrawElementsIndirectCommand: [count, instanceCount, firstIndex, baseVertex, baseInstance]
            cmds.extend_from_slice(&[6, 1, (i * 6) as u32, 0, 0]);
        }

        let vs = r#"#version 460 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
out vec3 vColor;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vColor = aColor;
}
"#;
        let fs = r#"#version 460 core
in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let ind_buf = fx.upload_buffer(GL_DRAW_INDIRECT_BUFFER, &cmds, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(96, 16)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 20, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, 20, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 96, 16);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, ind_buf);
            (gl.bind_buffer)(GL_PARAMETER_BUFFER, param_buf);
            mdeic(GL_TRIANGLES, GL_UNSIGNED_SHORT, ptr::null(), 0, 6, 0);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 96, 16);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo, ebo, ind_buf, param_buf]);

        // Bands 0,1,2 MUST be drawn (R, G, B); bands 3,4,5 MUST stay cleared black!
        let exp_bands: [[u8; 4]; 6] = [
            [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255],
            [0, 0, 0, 255], [0, 0, 0, 255], [0, 0, 0, 255],
        ];
        for (i, &exp) in exp_bands.iter().enumerate() {
            let x = (i as u32) * 16 + 8;
            check_pixel_rgba8(&format!("band_{i}"), sample_rgba8(&px, 96, x, 8), exp, 1)?;
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "glMultiDrawElementsIndirectCount GPU count=3/6 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_multi_draw_elements_indirect_count", res)
}

fn test_pipe_query_primitives_generated_gs(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_prims_gs", 0);
        let vs = r#"#version 330 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let gs = r#"#version 330 core
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
void main() {
    vec2 c = gl_in[0].gl_Position.xy;
    float s = 0.2;
    gl_Position = vec4(c + vec2(-s, -s), 0.0, 1.0); EmitVertex();
    gl_Position = vec4(c + vec2( s, -s), 0.0, 1.0); EmitVertex();
    gl_Position = vec4(c + vec2(-s,  s), 0.0, 1.0); EmitVertex();
    gl_Position = vec4(c + vec2( s,  s), 0.0, 1.0); EmitVertex();
    EndPrimitive();
}
"#;
        let fs = r#"#version 330 core
out vec4 FragColor;
void main() { FragColor = vec4(0.2, 0.8, 0.9, 1.0); }
"#;
        let prog = gl.build_vs_gs_fs(vs, gs, fs)?;
        let pts: [f32; 6] = [-0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &pts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        let mut q: GLuint = 0;
        let mut count: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());
            (gl.gen_queries)(1, &mut q);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            (gl.begin_query)(GL_PRIMITIVES_GENERATED, q);
            (fx.wgl().gl_draw_arrays)(GL_POINTS, 0, 3); // 3 pts * 2 tris = 6 primitives!
            (gl.end_query)(GL_PRIMITIVES_GENERATED);
            (gl.get_query_objectuiv)(q, GL_QUERY_RESULT, &mut count);

            (gl.delete_queries)(1, &q);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        if count != 6 {
            return Err(format!("GL_PRIMITIVES_GENERATED got {count}, expected 6"));
        }
        let fc = inspect_packed_frame(&px, 64, 64);
        verify_non_blank(&fc)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(fc.crc32),
            notes: "GL_PRIMITIVES_GENERATED == 6 (3 GS quads) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_query_primitives_generated_gs", res)
}

fn test_pipe_query_tfb_primitives_written(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_tfb_prims", 0);
        let vs = r#"#version 330 core
layout(location = 0) in float aVal;
out float vOut;
void main() { vOut = aVal * 2.0 + 1.0; }
"#;
        let prog = gl.build_tfb_program(vs, &["vOut"])?;
        let input: Vec<f32> = (0..15).map(|i| i as f32).collect(); // 5 triangles = 15 verts
        let expected: Vec<f32> = input.iter().map(|&x| x * 2.0 + 1.0).collect();
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &input, GL_STATIC_DRAW);
        let tfb_buf = fx.create_empty_buffer(GL_TRANSFORM_FEEDBACK_BUFFER, 15 * 4, GL_DYNAMIC_READ);
        let mut vao: GLuint = 0;
        let mut q: GLuint = 0;
        let mut written: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 1, GL_FLOAT, GL_FALSE, 4, ptr::null());
            (gl.gen_queries)(1, &mut q);

            (fx.wgl().gl_enable)(GL_RASTERIZER_DISCARD);
            (gl.use_program)(prog);
            (gl.bind_buffer_base)(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tfb_buf);
            (gl.begin_query)(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
            (gl.begin_transform_feedback)(GL_TRIANGLES);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 15);
            (gl.end_transform_feedback)();
            (gl.end_query)(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
            (fx.wgl().gl_disable)(GL_RASTERIZER_DISCARD);
            (gl.get_query_objectuiv)(q, GL_QUERY_RESULT, &mut written);

            (gl.delete_queries)(1, &q);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let got: Vec<f32> = fx.readback_buffer(GL_TRANSFORM_FEEDBACK_BUFFER, tfb_buf, 15);
        fx.delete_buffers(&[vbo, tfb_buf]);

        if written != 5 {
            return Err(format!("GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN got {written}, expected 5"));
        }
        let crc = verify_f32_approx(&got, &expected, 1e-4)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN == 5 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_query_tfb_primitives_written", res)
}

// ---------------------------------------------------------------------------
// Extra Formats (11 tests)
// ---------------------------------------------------------------------------

fn test_fmt_r8_snorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r8_snorm", 0);
        let wgl = fx.wgl();
        // 4 horizontal bands: -127, -64, +64, +127
        let mut data = vec![0i8; 16 * 16];
        for y in 0..16usize {
            for x in 0..16usize {
                data[y * 16 + x] = match x / 4 {
                    0 => -127,
                    1 => -64,
                    2 => 64,
                    _ => 127,
                };
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_R8_SNORM, 16, 16, 0, GL_RED, GL_BYTE, data.as_ptr() as *const c_void);
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_R32F, GL_RED, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let out = fx.read_fbo_f32(fbo, 16, 16, GL_RED, 1);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let got = [out[8 * 16 + 2], out[8 * 16 + 6], out[8 * 16 + 10], out[8 * 16 + 14]];
        let exp = [-1.0, -64.0 / 127.0, 64.0 / 127.0, 1.0];
        let crc = verify_f32_approx(&got, &exp, 0.015)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: format!("GL_R8_SNORM={got:.3?}"), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_r8_snorm", res)
}

fn test_fmt_rgba8_snorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba8_snorm", 0);
        let wgl = fx.wgl();
        let px_i8: [i8; 4] = [-100, 50, -25, 127];
        let data: Vec<i8> = px_i8.iter().copied().cycle().take(16 * 16 * 4).collect();
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8_SNORM, 16, 16, 0, GL_RGBA, GL_BYTE, data.as_ptr() as *const c_void);
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_RGBA32F, GL_RGBA, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let out = fx.read_fbo_f32(fbo, 16, 16, GL_RGBA, 4);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let exp = [-100.0 / 127.0, 50.0 / 127.0, -25.0 / 127.0, 1.0];
        let crc = verify_f32_approx(&out[0..4], &exp, 0.015)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_RGBA8_SNORM signed sampling verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rgba8_snorm", res)
}

fn test_fmt_r16_unorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r16", 0);
        let wgl = fx.wgl();
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_R16, GL_RED, GL_UNSIGNED_SHORT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        let target: u16 = 21845; // 1/3 * 65535 — impossible to represent accurately in 8-bit!
        fx.draw_solid_quad(target as f32 / 65535.0, 0.0, 0.0, 1.0, 0.0);
        let mut buf = vec![0u16; 16 * 16];
        unsafe {
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RED, GL_UNSIGNED_SHORT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        for (i, &v) in buf.iter().enumerate() {
            if v.abs_diff(target) > 8 {
                return Err(format!("GL_R16 mismatch at {i}: got {v}, expected {target}"));
            }
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: format!("GL_R16 16-bit precision got={}", buf[0]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_r16_unorm", res)
}

fn test_fmt_rgba16_unorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba16", 0);
        let wgl = fx.wgl();
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_RGBA16, GL_RGBA, GL_UNSIGNED_SHORT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        let target = [6554u16, 22937, 47513, 65535];
        fx.draw_solid_quad(
            target[0] as f32 / 65535.0,
            target[1] as f32 / 65535.0,
            target[2] as f32 / 65535.0,
            1.0,
            0.0,
        );
        let mut buf = vec![0u16; 16 * 16 * 4];
        unsafe {
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_SHORT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        for c in 0..4 {
            if buf[c].abs_diff(target[c]) > 8 {
                return Err(format!("GL_RGBA16 ch {c}: got {}, expected {}", buf[c], target[c]));
            }
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: format!("GL_RGBA16={:?}", &buf[0..4]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_rgba16_unorm", res)
}

fn test_fmt_r16_snorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r16_snorm", 0);
        let wgl = fx.wgl();
        let data = vec![-24576i16; 16 * 16]; // -0.75002
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_R16_SNORM, 16, 16, 0, GL_RED, GL_SHORT, data.as_ptr() as *const c_void);
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_R32F, GL_RED, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let out = fx.read_fbo_f32(fbo, 16, 16, GL_RED, 1);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let crc = verify_f32_approx(&[out[0]], &[-24576.0 / 32767.0], 0.002)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: format!("GL_R16_SNORM={:.5}", out[0]), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_r16_snorm", res)
}

fn test_fmt_rgba16_snorm(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba16_snorm", 0);
        let wgl = fx.wgl();
        let px_i16: [i16; 4] = [-24576, 12288, -8192, 32767];
        let data: Vec<i16> = px_i16.iter().copied().cycle().take(16 * 16 * 4).collect();
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA16_SNORM, 16, 16, 0, GL_RGBA, GL_SHORT, data.as_ptr() as *const c_void);
        }
        let (fbo, fbo_tex) = fx.create_fbo_format(16, 16, GL_RGBA32F, GL_RGBA, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
        }
        fx.draw_textured_quad(tex);
        let out = fx.read_fbo_f32(fbo, 16, 16, GL_RGBA, 4);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        let exp = [-24576.0 / 32767.0, 12288.0 / 32767.0, -8192.0 / 32767.0, 1.0];
        let crc = verify_f32_approx(&out[0..4], &exp, 0.002)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_RGBA16_SNORM 16-bit signed verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rgba16_snorm", res)
}

fn test_fmt_r32i(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r32i", 0);
        let wgl = fx.wgl();
        let fs = r#"#version 330 core
out int FragVal;
void main() { FragVal = -123456789; }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_R32I, GL_RED_INTEGER, GL_INT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let mut buf = vec![0i32; 16 * 16];
        unsafe {
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_COLOR_ATTACHMENT0);
            }
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RED_INTEGER, GL_INT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        for (i, &v) in buf.iter().enumerate() {
            if v != -123_456_789 {
                return Err(format!("GL_R32I mismatch at {i}: got {v}, expected -123456789"));
            }
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: "GL_R32I=-123456789 exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_r32i", res)
}

fn test_fmt_rgba32i(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba32i", 0);
        let wgl = fx.wgl();
        let fs = r#"#version 330 core
out ivec4 FragVal;
void main() { FragVal = ivec4(-1000000, 42, -99999999, 2147483000); }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_RGBA32I, GL_RGBA_INTEGER, GL_INT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let mut buf = vec![0i32; 16 * 16 * 4];
        unsafe {
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_COLOR_ATTACHMENT0);
            }
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RGBA_INTEGER, GL_INT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        let exp = [-1_000_000i32, 42, -99_999_999, 2_147_483_000];
        if buf[0..4] != exp {
            return Err(format!("GL_RGBA32I got {:?}, expected {exp:?}", &buf[0..4]));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: "GL_RGBA32I signed 4ch exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_rgba32i", res)
}

fn test_fmt_r16ui(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r16ui", 0);
        let wgl = fx.wgl();
        let fs = r#"#version 330 core
out uint FragVal;
void main() { FragVal = 54321u; }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_R16UI, GL_RED_INTEGER, GL_UNSIGNED_SHORT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let mut buf = vec![0u16; 16 * 16];
        unsafe {
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_COLOR_ATTACHMENT0);
            }
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RED_INTEGER, GL_UNSIGNED_SHORT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        if buf.iter().any(|&v| v != 54321) {
            return Err(format!("GL_R16UI got {}, expected 54321", buf[0]));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: "GL_R16UI=54321 exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_r16ui", res)
}

fn test_fmt_rgba16ui(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba16ui", 0);
        let wgl = fx.wgl();
        let fs = r#"#version 330 core
out uvec4 FragVal;
void main() { FragVal = uvec4(1000u, 20000u, 45000u, 65535u); }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_format(16, 16, GL_RGBA16UI, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let mut buf = vec![0u16; 16 * 16 * 4];
        unsafe {
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo);
            if let Some(rb) = wgl.gl_read_buffer {
                rb(GL_COLOR_ATTACHMENT0);
            }
            (wgl.gl_finish)();
            (wgl.gl_read_pixels)(0, 0, 16, 16, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        let exp = [1000u16, 20000, 45000, 65535];
        if buf[0..4] != exp {
            return Err(format!("GL_RGBA16UI got {:?}, expected {exp:?}", &buf[0..4]));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(bytemuck::cast_slice(&buf))),
            notes: "GL_RGBA16UI=[1000,20000,45000,65535] exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_rgba16ui", res)
}

fn test_fmt_depth32f_stencil8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_d32f_s8", 0);
        let wgl = fx.wgl();
        let (fbo, col_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut ds_tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut ds_tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, ds_tex);
            (wgl.gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH32F_STENCIL8,
                32,
                32,
                0,
                GL_DEPTH_STENCIL,
                GL_FLOAT_32_UNSIGNED_INT_24_8_REV,
                ptr::null(),
            );
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, ds_tex, 0);
        }
        let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if st != GL_FRAMEBUFFER_COMPLETE {
            fx.delete_fbo_tex(fbo, col_tex);
            fx.delete_textures(&[ds_tex]);
            return Err(format!("GL_DEPTH32F_STENCIL8 FBO incomplete: 0x{st:04X}"));
        }

        // Left-half quad writes stencil=1 at z=0.0 (depth 0.5)
        let left_verts: [f32; 24] = [
            -1.0, -1.0, 0.0, 0.0,  0.0, -1.0, 0.5, 0.0,  0.0, 1.0, 0.5, 1.0,
            -1.0, -1.0, 0.0, 0.0,  0.0,  1.0, 0.5, 1.0, -1.0, 1.0, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &left_verts, GL_STATIC_DRAW);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 0.2, 1.0);
            (wgl.gl_clear_depth)(1.0);
            (wgl.gl_clear_stencil)(0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_LESS);
            (wgl.gl_enable)(GL_STENCIL_TEST);
            (wgl.gl_stencil_func)(GL_ALWAYS, 1, 0xFF);
            (wgl.gl_stencil_op)(GL_KEEP, GL_KEEP, GL_REPLACE);

            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 0.5, 0.5, 0.5, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            // Now draw fullscreen GREEN at z=-0.4 (closer!) only where stencil == 1
            (wgl.gl_stencil_func)(GL_EQUAL, 1, 0xFF);
            (wgl.gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.4); // passes stencil+depth on left!
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.4);  // fails depth on left, fails stencil on right!

        unsafe {
            (wgl.gl_disable)(GL_STENCIL_TEST);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, col_tex);
        fx.delete_textures(&[ds_tex]);
        fx.delete_buffers(&[vbo]);

        check_pixel_rgba8("left_pass(8,16)", sample_rgba8(&px, 32, 8, 16), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("right_masked(24,16)", sample_rgba8(&px, 32, 24, 16), [0, 0, 51, 255], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "GL_DEPTH32F_STENCIL8 combined depth+stencil test verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_depth32f_stencil8", res)
}

// ---------------------------------------------------------------------------
// Shader Intrinsics, Pipeline States, 3D Image, Atomics, Deferred & Soak (15)
// ---------------------------------------------------------------------------

fn test_pipe_shader_dfdx_dfdy(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shader_dfdx", 0);
        // Over 64x64 viewport: vUv.x goes 0..1 -> vCoord.x = vUv.x * 32.0 => dFdx = 0.5
        // vUv.y goes 0..1 -> vCoord.y = vUv.y * 16.0 => dFdy = 0.25, fwidth(x+y) = 0.75
        let fs = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
void main() {
    vec2 c = vec2(vUv.x * 32.0, vUv.y * 16.0);
    FragColor = vec4(dFdx(c.x), dFdy(c.y), fwidth(c.x + c.y), 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_format(64, 64, GL_RGBA32F, GL_RGBA, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let vals = fx.read_fbo_f32(fbo, 64, 64, GL_RGBA, 4);
        fx.delete_fbo_tex(fbo, tex);

        let idx = (32 * 64 + 32) * 4;
        let crc = verify_f32_approx(&vals[idx..idx + 4], &[0.5, 0.25, 0.75, 1.0], 0.01)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("dFdx/dFdy/fwidth={:.3?}", &vals[idx..idx + 3]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shader_dfdx_dfdy", res)
}

fn test_pipe_shader_texture_grad(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shader_texgrad", 0);
        let wgl = fx.wgl();
        // 16x16 mip pyramid with distinct solid colors: mip0=RED, mip1=GREEN, mip2=BLUE, mip3=YELLOW, mip4=WHITE
        let mip_cols: [[u8; 4]; 5] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
            [255, 255, 255, 255],
        ];
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 4);
            for (lvl, col) in mip_cols.iter().enumerate() {
                let sz = (16 >> lvl) as usize;
                let data: Vec<u8> = col.iter().copied().cycle().take(sz * sz * 4).collect();
                (wgl.gl_tex_image_2d)(
                    GL_TEXTURE_2D,
                    lvl as GLint,
                    GL_RGBA8,
                    sz as GLsizei,
                    sz as GLsizei,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    data.as_ptr() as *const c_void,
                );
            }
        }
        // textureGrad selects mip0 on left third, mip1 on middle third, mip2 on right third!
        let fs = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 FragColor;
void main() {
    float step = (vUv.x < 0.333) ? (1.0 / 16.0)
               : (vUv.x < 0.666) ? (2.0 / 16.0)
                                 : (4.0 / 16.0);
    FragColor = textureGrad(uTex, vUv, vec2(step, 0.0), vec2(0.0, step));
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(48, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 48, 16);
            (gl.use_program)(prog);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (gl.uniform1i)(fx.uniform_loc(prog, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 48, 16);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        check_pixel_rgba8("mip0_red", sample_rgba8(&px, 48, 8, 8), [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("mip1_green", sample_rgba8(&px, 48, 24, 8), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("mip2_blue", sample_rgba8(&px, 48, 40, 8), [0, 0, 255, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "textureGrad explicit mip0/mip1/mip2 selection verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shader_texture_grad", res)
}

fn test_pipe_shader_texture_gather(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shader_texgather", 0);
        let wgl = fx.wgl();
        // 4x4 texture where texel (x, y) has R = (x + y*4) * 15 + 10
        let mut data = [0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let i = (y * 4 + x) * 4;
                let r = ((x + y * 4) * 15 + 10) as u8;
                data[i..i + 4].copy_from_slice(&[r, 0, 0, 255]);
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.as_ptr() as *const c_void);
        }
        // At uv=(0.5, 0.5), textureGather gathers (1,2), (2,2), (2,1), (1,1) into (.x, .y, .z, .w)!
        let fs = r#"#version 400 core
uniform sampler2D uTex;
out vec4 FragColor;
void main() { FragColor = textureGather(uTex, vec2(0.5, 0.5), 0); }
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(8, 8)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 8, 8);
            (gl.use_program)(prog);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, tex);
            (gl.uniform1i)(fx.uniform_loc(prog, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 8, 8);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex]);

        // (1,2)->9*15+10=145, (2,2)->10*15+10=160, (2,1)->6*15+10=100, (1,1)->5*15+10=85
        let exp = [145u8, 160, 100, 85];
        let crc = verify_rgba8_solid(&px, 8, 8, 8 * 4, exp, 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("textureGather(0.5,0.5)={exp:?} exact"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shader_texture_gather", res)
}

fn test_pipe_shader_front_facing(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("shader_front_facing", 0);
        let vs = r#"#version 330 core
layout(location = 0) in vec2 aPos;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); }
"#;
        let fs = r#"#version 330 core
out vec4 FragColor;
void main() { FragColor = gl_FrontFacing ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        // Left triangle: CCW (front-facing -> GREEN); Right triangle: CW (back-facing -> RED)
        let verts: [f32; 12] = [
            -0.9, -0.9, -0.1, -0.9, -0.5, 0.9, // CCW
             0.1, -0.9,  0.5,  0.9,  0.9, -0.9, // CW
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_disable)(GL_CULL_FACE);
            (fx.wgl().gl_front_face)(GL_CCW);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        check_pixel_rgba8("front_ccw(16,20)", sample_rgba8(&px, 64, 16, 20), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("back_cw(48,20)", sample_rgba8(&px, 64, 48, 20), [255, 0, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "gl_FrontFacing CCW=green CW=red verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_shader_front_facing", res)
}

fn test_pipe_alpha_to_coverage_msaa4(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("alpha_to_cov", 0);
        let wgl = fx.wgl();
        let max_samples = fx.get_int(GL_MAX_SAMPLES);
        if max_samples < 4 {
            return Err(format!("GL_MAX_SAMPLES={max_samples} < 4"));
        }
        let mut ms_fbo: GLuint = 0;
        let mut ms_rb: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut ms_rb);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, ms_rb);
            (gl.renderbuffer_storage_multisample)(GL_RENDERBUFFER, 4, GL_RGBA8 as GLenum, 48, 16);
            (gl.gen_framebuffers)(1, &mut ms_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ms_fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms_rb);
        }
        let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if st != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.delete_framebuffers)(1, &ms_fbo);
                (gl.delete_renderbuffers)(1, &ms_rb);
            }
            return Err(format!("MSAA4 FBO incomplete: 0x{st:04X}"));
        }
        let fs = r#"#version 330 core
in vec2 vUv;
out vec4 FragColor;
void main() {
    float a = (vUv.x < 0.333) ? 0.0 : (vUv.x < 0.666) ? 0.5 : 1.0;
    FragColor = vec4(1.0, 1.0, 1.0, a);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (res_fbo, res_tex) = fx.create_fbo_rgba8(48, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ms_fbo);
            (wgl.gl_viewport)(0, 0, 48, 16);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (wgl.gl_enable)(GL_MULTISAMPLE);
            (wgl.gl_enable)(GL_SAMPLE_ALPHA_TO_COVERAGE);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (wgl.gl_disable)(GL_SAMPLE_ALPHA_TO_COVERAGE);

            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, ms_fbo);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, res_fbo);
            (gl.blit_framebuffer)(0, 0, 48, 16, 0, 0, 48, 16, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);

            (gl.delete_program)(prog);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (gl.delete_framebuffers)(1, &ms_fbo);
            (gl.delete_renderbuffers)(1, &ms_rb);
        }
        let px = fx.read_fbo_rgba8(res_fbo, 48, 16);
        fx.delete_fbo_tex(res_fbo, res_tex);

        let left = sample_rgba8(&px, 48, 8, 8)[0];
        let mid = sample_rgba8(&px, 48, 24, 8)[0];
        let right = sample_rgba8(&px, 48, 40, 8)[0];
        if left > 10 || !(50..=210).contains(&mid) || right < 245 {
            return Err(format!(
                "GL_SAMPLE_ALPHA_TO_COVERAGE unexpected resolve R: left={left} mid={mid} right={right}"
            ));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: format!("MSAA4 alpha-to-coverage left={left} mid={mid} right={right}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_alpha_to_coverage_msaa4", res)
}

fn test_pipe_polygon_offset_depth_bias(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let poly_offset = require_proc!(fx.wgl().gl_polygon_offset, "glPolygonOffset");
    let res = (|| {
        wd.beat("polygon_offset", 0);
        let wgl = fx.wgl();
        let (fbo, col_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut depth_rb: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut depth_rb);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, depth_rb);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F as GLenum, 32, 32);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth_rb);

            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear_depth)(1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (wgl.gl_enable)(GL_DEPTH_TEST);
            (wgl.gl_depth_func)(GL_LESS);
        }
        // Coplanar z=0.0 quads:
        // 1) RED without offset
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.0);
        // 2) GREEN at SAME z=0.0 with negative depth bias (-4, -4) -> closer, passes GL_LESS!
        unsafe {
            (wgl.gl_enable)(GL_POLYGON_OFFSET_FILL);
            poly_offset(-4.0, -4.0);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.0);
        // 3) BLUE at SAME z=0.0 with positive depth bias (+4, +4) -> farther, fails GL_LESS!
        unsafe { poly_offset(4.0, 4.0) };
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.0);

        unsafe {
            poly_offset(0.0, 0.0);
            (wgl.gl_disable)(GL_POLYGON_OFFSET_FILL);
            (wgl.gl_disable)(GL_DEPTH_TEST);
            (gl.delete_renderbuffers)(1, &depth_rb);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, col_tex);

        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 255, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "glPolygonOffset coplanar depth bias (-4 wins, +4 loses) verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_polygon_offset_depth_bias", res)
}

fn test_pipe_user_clip_distance(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("clip_distance0", 0);
        let wgl = fx.wgl();
        let vs = r#"#version 330 core
layout(location = 0) in vec2 aPos;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    gl_ClipDistance[0] = aPos.x;
}
"#;
        let fs = r#"#version 330 core
out vec4 FragColor;
void main() { FragColor = vec4(1.0, 0.0, 0.0, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 32, 32);
            (wgl.gl_clear_color)(0.0, 0.0, 1.0, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (wgl.gl_enable)(GL_CLIP_DISTANCE0);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (wgl.gl_disable)(GL_CLIP_DISTANCE0);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);

        check_pixel_rgba8("clipped_left(6,16)", sample_rgba8(&px, 32, 6, 16), [0, 0, 255, 255], 1)?;
        check_pixel_rgba8("kept_right(26,16)", sample_rgba8(&px, 32, 26, 16), [255, 0, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "GL_CLIP_DISTANCE0 clipped x<0 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_user_clip_distance", res)
}

fn test_pipe_provoking_vertex_first(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let prov_vtx = require_proc!(gl.provoking_vertex, "glProvokingVertex");
    let res = (|| {
        wd.beat("provoking_vtx", 0);
        let wgl = fx.wgl();
        let vs = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
flat out vec3 vColor;
void main() {
    gl_Position = vec4(aPos, 0.0, 1.0);
    vColor = aColor;
}
"#;
        let fs = r#"#version 330 core
flat in vec3 vColor;
out vec4 FragColor;
void main() { FragColor = vec4(vColor, 1.0); }
"#;
        let prog = gl.build_program(vs, fs)?;
        // v0=RED, v1=GREEN, v2=BLUE
        let verts: [f32; 30] = [
            // Left triangle (drawn with LAST_VERTEX_CONVENTION -> BLUE)
            -0.95, -0.9, 1.0, 0.0, 0.0,
            -0.05, -0.9, 0.0, 1.0, 0.0,
            -0.50,  0.9, 0.0, 0.0, 1.0,
            // Right triangle (drawn with FIRST_VERTEX_CONVENTION -> RED)
             0.05, -0.9, 1.0, 0.0, 0.0,
             0.95, -0.9, 0.0, 1.0, 0.0,
             0.50,  0.9, 0.0, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 20, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, 20, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 64, 64);
            (wgl.gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            prov_vtx(GL_LAST_VERTEX_CONVENTION);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 3);
            prov_vtx(GL_FIRST_VERTEX_CONVENTION);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 3, 3);
            prov_vtx(GL_LAST_VERTEX_CONVENTION);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);

        check_pixel_rgba8("last_conv_blue(16,20)", sample_rgba8(&px, 64, 16, 20), [0, 0, 255, 255], 1)?;
        check_pixel_rgba8("first_conv_red(48,20)", sample_rgba8(&px, 64, 48, 20), [255, 0, 0, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "glProvokingVertex LAST=blue FIRST=red verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_provoking_vertex_first", res)
}

fn test_pipe_dual_source_blending(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("dual_src_blend", 0);
        let wgl = fx.wgl();
        // Dual-source blend: dst = src0 * 1 + dst * (1 - src1)
        // Clear dst = [200, 100, 50, 255]; src0 = [20, 40, 60, 255]; src1 = [0.5, 0.25, 0.0, 1.0]
        // Expected: R = 20 + 200*0.5 = 120, G = 40 + 100*0.75 = 115, B = 60 + 50*1.0 = 110
        let fs = r#"#version 330 core
layout(location = 0, index = 0) out vec4 outSrc0;
layout(location = 0, index = 1) out vec4 outSrc1;
void main() {
    outSrc0 = vec4(20.0/255.0, 40.0/255.0, 60.0/255.0, 1.0);
    outSrc1 = vec4(0.5, 0.25, 0.0, 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (wgl.gl_clear_color)(200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (wgl.gl_enable)(GL_BLEND);
            (wgl.gl_blend_func)(GL_ONE, GL_ONE_MINUS_SRC1_COLOR);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (wgl.gl_disable)(GL_BLEND);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, tex);

        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [120, 115, 110, 255], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "Dual-source blending SRC1_COLOR [120,115,110] verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_dual_source_blending", res)
}

fn test_pipe_logic_op_xor(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let logic_op = require_proc!(fx.wgl().gl_logic_op, "glLogicOp");
    let res = (|| {
        wd.beat("logic_op_xor", 0);
        let wgl = fx.wgl();
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 16, 16);
            (wgl.gl_clear_color)(0xAA as f32 / 255.0, 0x55 as f32 / 255.0, 0xF0 as f32 / 255.0, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (wgl.gl_enable)(GL_COLOR_LOGIC_OP);
            logic_op(GL_XOR);
        }
        // XOR with [0xFF, 0x0F, 0xAA, 0x00] -> [0x55=85, 0x5A=90, 0x5A=90, 0xFF=255]
        fx.draw_solid_quad(0xFF as f32 / 255.0, 0x0F as f32 / 255.0, 0xAA as f32 / 255.0, 0.0, 0.0);
        unsafe {
            logic_op(GL_COPY);
            (wgl.gl_disable)(GL_COLOR_LOGIC_OP);
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, tex);

        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [0x55, 0x5A, 0x5A, 0xFF], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_COLOR_LOGIC_OP GL_XOR bitwise [0x55,0x5A,0x5A,0xFF] exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_logic_op_xor", res)
}

fn test_pipe_mrt_independent_blend(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 0) { Ok(g) => g, Err(s) => return s };
    let enablei = require_proc!(gl.enablei, "glEnablei");
    let disablei = require_proc!(gl.disablei, "glDisablei");
    let blend_funci = require_proc!(gl.blend_funci, "glBlendFunci");
    let res = (|| {
        wd.beat("mrt_indep_blend", 0);
        let wgl = fx.wgl();
        let fs = r#"#version 400 core
layout(location = 0) out vec4 rt0;
layout(location = 1) out vec4 rt1;
void main() {
    rt0 = vec4(100.0/255.0, 60.0/255.0, 20.0/255.0, 1.0);
    rt1 = vec4(100.0/255.0, 60.0/255.0, 20.0/255.0, 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, fs)?;
        let mut fbo: GLuint = 0;
        let mut texs = [0u32; 2];
        unsafe {
            (wgl.gl_gen_textures)(2, texs.as_mut_ptr());
            for &t in &texs {
                (wgl.gl_bind_texture)(GL_TEXTURE_2D, t);
                (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, ptr::null());
            }
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texs[0], 0);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + 1, GL_TEXTURE_2D, texs[1], 0);
            let atts = [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1];
            (gl.draw_buffers)(2, atts.as_ptr());

            let base = [50.0f32 / 255.0, 40.0 / 255.0, 30.0 / 255.0, 1.0];
            (gl.clear_bufferfv)(GL_COLOR, 0, base.as_ptr());
            (gl.clear_bufferfv)(GL_COLOR, 1, base.as_ptr());

            // RT0: additive blend ON -> [150, 100, 50]; RT1: blend OFF -> overwrite [100, 60, 20]!
            enablei(GL_BLEND, 0);
            blend_funci(0, GL_ONE, GL_ONE);
            disablei(GL_BLEND, 1);

            (wgl.gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            disablei(GL_BLEND, 0);
            (gl.delete_program)(prog);
        }
        let px0 = fx.read_fbo_attachment_rgba8(fbo, GL_COLOR_ATTACHMENT0, 16, 16);
        let px1 = fx.read_fbo_attachment_rgba8(fbo, GL_COLOR_ATTACHMENT0 + 1, 16, 16);
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (gl.delete_framebuffers)(1, &fbo);
        }
        fx.delete_textures(&texs);

        let c0 = verify_rgba8_solid(&px0, 16, 16, 16 * 4, [150, 100, 50, 255], 2)?;
        let c1 = verify_rgba8_solid(&px1, 16, 16, 16 * 4, [100, 60, 20, 255], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(c0 ^ c1),
            notes: "Per-MRT independent blend RT0=add RT1=overwrite verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_mrt_independent_blend", res)
}

fn test_compute_image3d_load_store(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(s) => return s,
    };
    let bind_img = require_proc!(gl.bind_image_texture, "glBindImageTexture");
    let tex_storage_3d = require_proc!(gl.tex_storage_3d, "glTexStorage3D");
    let res = (|| {
        wd.beat("compute_img3d", 0);
        let wgl = fx.wgl();
        // Pass 1: store (x*32, y*32, z*32, 255) into 8x8x8 3D image
        let cs_write = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
layout(rgba8, binding = 0) writeonly uniform image3D uImg;
void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    vec4 v = vec4(float(p.x) * 32.0 / 255.0, float(p.y) * 32.0 / 255.0, float(p.z) * 32.0 / 255.0, 1.0);
    imageStore(uImg, p, v);
}
"#;
        // Pass 2: imageLoad + invert R channel + imageStore
        let cs_invert = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 8) in;
layout(rgba8, binding = 0) uniform image3D uImg;
void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    vec4 v = imageLoad(uImg, p);
    v.r = 1.0 - v.r;
    imageStore(uImg, p, v);
}
"#;
        let prog_w = gl.build_compute(cs_write)?;
        let prog_i = gl.build_compute(cs_invert)?;
        let mut tex3d: GLuint = 0;
        unsafe {
            (wgl.gl_gen_textures)(1, &mut tex3d);
            (wgl.gl_bind_texture)(GL_TEXTURE_3D, tex3d);
            tex_storage_3d(GL_TEXTURE_3D, 1, GL_RGBA8 as GLenum, 8, 8, 8);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (wgl.gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

            bind_img(0, tex3d, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(prog_w);
            dispatch(1, 1, 1);
            barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            bind_img(0, tex3d, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA8 as GLenum);
            (gl.use_program)(prog_i);
            dispatch(1, 1, 1);
            barrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            bind_img(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8 as GLenum);

            (gl.delete_program)(prog_w);
            (gl.delete_program)(prog_i);
        }
        // Sample slice z = 5 via sampler3D
        let fs = r#"#version 330 core
in vec2 vUv;
uniform sampler3D uVol;
out vec4 FragColor;
void main() { FragColor = texture(uVol, vec3(vUv, (5.0 + 0.5) / 8.0)); }
"#;
        let prog_fs = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(8, 8)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (wgl.gl_viewport)(0, 0, 8, 8);
            (gl.use_program)(prog_fs);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_3D, tex3d);
            (gl.uniform1i)(fx.uniform_loc(prog_fs, "uVol"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog_fs, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog_fs);
        }
        let px = fx.read_fbo_rgba8(fbo, 8, 8);
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[tex3d]);

        // At (x=2, y=3, z=5): R = 255 - 64 = 191, G = 96, B = 160, A = 255
        check_pixel_rgba8("slice5(2,3)", sample_rgba8(&px, 8, 2, 3), [191, 96, 160, 255], 2)?;
        // At (x=6, y=1, z=5): R = 255 - 192 = 63, G = 32, B = 160, A = 255
        check_pixel_rgba8("slice5(6,1)", sample_rgba8(&px, 8, 6, 1), [63, 32, 160, 255], 2)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "compute image3D load/store 8x8x8 slice5 verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_compute_image3d_load_store", res)
}

fn test_compute_ssbo_atomics_min_max_cas(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(s) => return s,
    };
    let res = (|| {
        wd.beat("compute_atomics", 0);
        let cs = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Atomics {
    uint minVal;
    uint maxVal;
    uint casTarget;
    uint casWinners;
};
void main() {
    uint v = 1000u + gl_GlobalInvocationID.x * 7u;
    atomicMin(minVal, v);
    atomicMax(maxVal, v);
    if (atomicCompSwap(casTarget, 0x100u, 0xCAFEu) == 0x100u) {
        atomicAdd(casWinners, 1u);
    }
}
"#;
        let prog = gl.build_compute(cs)?;
        let init: [u32; 4] = [0xFFFF_FFFF, 0, 0x100, 0];
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &init, GL_DYNAMIC_COPY);
        unsafe {
            (gl.use_program)(prog);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            dispatch(4, 1, 1); // 256 invocations: v in [1000, 1000 + 255*7 = 2785]
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (gl.delete_program)(prog);
        }
        let got: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, 4);
        fx.delete_buffers(&[ssbo]);

        let expected = [1000u32, 2785, 0xCAFE, 1];
        let crc = verify_u32_slice_eq(&got, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "SSBO atomicMin=1000 atomicMax=2785 CAS=0xCAFE winners=1 exact".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_compute_ssbo_atomics_min_max_cas", res)
}

fn test_pipe_deferred_gbuffer_multipass(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("deferred_gbuf", 0);
        let wgl = fx.wgl();
        // Pass 1: 3 MRT G-Buffer (RT0=RGBA8 albedo, RT1=RGBA16F normal, RT2=RGBA16F material)
        let fs_gbuf = r#"#version 330 core
in vec2 vUv;
layout(location = 0) out vec4 gAlbedo;
layout(location = 1) out vec4 gNormal;
layout(location = 2) out vec4 gMat;
void main() {
    gAlbedo = vec4(vUv.x, vUv.y, 0.4, 1.0);
    // Smooth hemisphere normal across screen
    vec2 p = vUv * 2.0 - 1.0;
    vec3 n = normalize(vec3(p.x * 0.6, p.y * 0.6, 1.0));
    gNormal = vec4(n, 1.0);
    gMat = vec4(0.3, 0.2, 0.1, 1.0); // (roughness, metallic, emissive)
}
"#;
        // Pass 2: Deferred directional lighting into RGBA16F HDR buffer
        let fs_light = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uAlbedo;
uniform sampler2D uNormal;
uniform sampler2D uMat;
out vec4 FragHdr;
void main() {
    vec3 albedo = texture(uAlbedo, vUv).rgb;
    vec3 n = normalize(texture(uNormal, vUv).rgb);
    vec3 mat = texture(uMat, vUv).rgb;
    vec3 l = normalize(vec3(0.5, 0.5, 1.0));
    float ndl = max(dot(n, l), 0.0);
    vec3 hdr = albedo * (0.2 + 2.4 * ndl) + vec3(mat.z);
    FragHdr = vec4(hdr, 1.0);
}
"#;
        // Pass 3: Reinhard tone-map HDR -> RGBA8 LDR
        let fs_post = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uHdr;
out vec4 FragColor;
void main() {
    vec3 hdr = texture(uHdr, vUv).rgb;
    vec3 ldr = hdr / (vec3(1.0) + hdr);
    FragColor = vec4(ldr, 1.0);
}
"#;
        let prog_gbuf = gl.build_program(QUAD_VS_330, fs_gbuf)?;
        let prog_light = gl.build_program(QUAD_VS_330, fs_light)?;
        let prog_post = gl.build_program(QUAD_VS_330, fs_post)?;

        let mut g_fbo: GLuint = 0;
        let mut g_texs = [0u32; 3];
        let fmts: [(GLint, GLenum); 3] = [
            (GL_RGBA8, GL_UNSIGNED_BYTE),
            (GL_RGBA16F, GL_FLOAT),
            (GL_RGBA16F, GL_FLOAT),
        ];
        unsafe {
            (wgl.gl_gen_textures)(3, g_texs.as_mut_ptr());
            (gl.gen_framebuffers)(1, &mut g_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, g_fbo);
            for (i, &(ifmt, ty)) in fmts.iter().enumerate() {
                (wgl.gl_bind_texture)(GL_TEXTURE_2D, g_texs[i]);
                (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                (wgl.gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                (wgl.gl_tex_image_2d)(GL_TEXTURE_2D, 0, ifmt, 64, 64, 0, GL_RGBA, ty, ptr::null());
                (gl.framebuffer_texture_2d)(
                    GL_FRAMEBUFFER,
                    GL_COLOR_ATTACHMENT0 + i as GLenum,
                    GL_TEXTURE_2D,
                    g_texs[i],
                    0,
                );
            }
            let atts = [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT0 + 1, GL_COLOR_ATTACHMENT0 + 2];
            (gl.draw_buffers)(3, atts.as_ptr());
        }
        let g_st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if g_st != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.delete_program)(prog_gbuf);
                (gl.delete_program)(prog_light);
                (gl.delete_program)(prog_post);
                (gl.delete_framebuffers)(1, &g_fbo);
            }
            fx.delete_textures(&g_texs);
            return Err(format!("G-buffer MRT FBO incomplete: 0x{g_st:04X}"));
        }

        let (hdr_fbo, hdr_tex) = fx.create_fbo_format(64, 64, GL_RGBA16F, GL_RGBA, GL_FLOAT)?;
        let (ldr_fbo, ldr_tex) = fx.create_fbo_rgba8(64, 64)?;

        unsafe {
            // Pass 1: G-Buffer
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, g_fbo);
            (wgl.gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog_gbuf);
            (gl.uniform1f)(fx.uniform_loc(prog_gbuf, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            // Pass 2: Deferred Lighting
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, hdr_fbo);
            (gl.use_program)(prog_light);
            for (u, &t) in g_texs.iter().enumerate() {
                (gl.active_texture)(GL_TEXTURE0 + u as GLenum);
                (wgl.gl_bind_texture)(GL_TEXTURE_2D, t);
            }
            (gl.uniform1i)(fx.uniform_loc(prog_light, "uAlbedo"), 0);
            (gl.uniform1i)(fx.uniform_loc(prog_light, "uNormal"), 1);
            (gl.uniform1i)(fx.uniform_loc(prog_light, "uMat"), 2);
            (gl.uniform1f)(fx.uniform_loc(prog_light, "uZ"), 0.0);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            // Pass 3: Tone Map Post-Process
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ldr_fbo);
            (gl.use_program)(prog_post);
            (gl.active_texture)(GL_TEXTURE0);
            (wgl.gl_bind_texture)(GL_TEXTURE_2D, hdr_tex);
            (gl.uniform1i)(fx.uniform_loc(prog_post, "uHdr"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog_post, "uZ"), 0.0);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            (gl.delete_program)(prog_gbuf);
            (gl.delete_program)(prog_light);
            (gl.delete_program)(prog_post);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (gl.delete_framebuffers)(1, &g_fbo);
        }
        let px = fx.read_fbo_rgba8(ldr_fbo, 64, 64);
        fx.delete_textures(&g_texs);
        fx.delete_fbo_tex(hdr_fbo, hdr_tex);
        fx.delete_fbo_tex(ldr_fbo, ldr_tex);

        let fc = inspect_packed_frame(&px, 64, 64);
        verify_non_blank(&fc)?;
        // Verify top-right (high albedo + facing light) is significantly brighter than bottom-left!
        let bl = sample_rgba8(&px, 64, 8, 8);
        let tr = sample_rgba8(&px, 64, 56, 56);
        if tr[0] <= bl[0] + 60 || tr[1] <= bl[1] + 60 {
            return Err(format!("deferred lighting gradient invalid: BL={bl:?} TR={tr:?}"));
        }
        Ok(TestMetrics {
            frames: 3,
            crc32: Some(fc.crc32),
            notes: format!("3-pass deferred G-buf(3 MRT)->HDR->LDR BL={bl:?} TR={tr:?}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_deferred_gbuffer_multipass", res)
}

fn test_stress_dsa_compute_fbo_soak_60x(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(s) => return s,
    };
    let create_buffers = require_proc!(gl.create_buffers, "glCreateBuffers");
    let named_storage = require_proc!(gl.named_buffer_storage, "glNamedBufferStorage");
    let named_sub = require_proc!(gl.named_buffer_sub_data, "glNamedBufferSubData");
    let res = (|| {
        let wgl = fx.wgl();
        let cs = r#"#version 450 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer InOut { uint iter; uint r; uint g; uint b; };
void main() {
    r = (iter * 4u + 15u) & 255u;
    g = (255u - iter * 3u) & 255u;
    b = (iter * 5u + 40u) & 255u;
}
"#;
        let fs = r#"#version 450 core
layout(std430, binding = 0) readonly buffer InOut { uint iter; uint r; uint g; uint b; };
out vec4 FragColor;
void main() { FragColor = vec4(float(r)/255.0, float(g)/255.0, float(b)/255.0, 1.0); }
"#;
        let cs_prog = gl.build_compute(cs)?;
        let fs_prog = gl.build_program(QUAD_VS_330, fs)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        let mut ssbo: GLuint = 0;
        unsafe {
            create_buffers(1, &mut ssbo);
            named_storage(ssbo, 16, ptr::null(), GL_DYNAMIC_STORAGE_BIT);
        }

        let mut running_crc = 0u32;
        for i in 0..60u32 {
            wd.beat("dsa_soak_60x", i as u64);
            let payload = [i, 0u32, 0u32, 0u32];
            unsafe {
                named_sub(ssbo, 0, 16, payload.as_ptr() as *const c_void);
                (gl.use_program)(cs_prog);
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
                dispatch(1, 1, 1);
                barrier(GL_SHADER_STORAGE_BARRIER_BIT);

                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (wgl.gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(fs_prog);
                (gl.uniform1f)(fx.uniform_loc(fs_prog, "uZ"), 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
            let wres = wait_fence(gl, sync);
            unsafe {
                if !sync.is_null() {
                    (gl.delete_sync)(sync);
                }
            }
            if let Err(e) = wres {
                unsafe {
                    (gl.delete_program)(cs_prog);
                    (gl.delete_program)(fs_prog);
                }
                fx.delete_buffers(&[ssbo]);
                fx.delete_fbo_tex(fbo, fbo_tex);
                return Err(format!("soak iter {i}: {e}"));
            }
            if i % 15 == 14 || i == 59 {
                let px = fx.read_fbo_rgba8(fbo, 16, 16);
                let exp = [
                    ((i * 4 + 15) & 255) as u8,
                    ((255 - i * 3) & 255) as u8,
                    ((i * 5 + 40) & 255) as u8,
                    255,
                ];
                let c = verify_rgba8_solid(&px, 16, 16, 16 * 4, exp, 1)
                    .map_err(|e| format!("soak iter {i}: {e}"))?;
                running_crc ^= c.rotate_left(i & 31);
            }
        }
        unsafe {
            (gl.delete_program)(cs_prog);
            (gl.delete_program)(fs_prog);
        }
        fx.delete_buffers(&[ssbo]);
        fx.delete_fbo_tex(fbo, fbo_tex);

        Ok(TestMetrics {
            frames: 60,
            crc32: Some(running_crc),
            notes: "60x mixed DSA+Compute+FBO+FenceSync soak verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_stress_dsa_compute_fbo_soak_60x", res)
}
