//! Wave 2 Compressed Textures (BC1-BC7), Tessellation (TCS/TES), Layered/Multi-VP GS,
//! Shadow-Map PCF, Reverse-Z, Subgroups, Indirect Count, Pipeline Statistics & Extra Formats
//! (38 tests: `vk_fmt_bc*`, `vk_pipe_tess_*`, `vk_pipe_gs_*`, `vk_pipe_shadow_*`, `vk_compute_subgroup_*`, etc.).

use crate::backends::vulkan::fixture::{
    build_compute_pipeline, build_graphics_pipeline, cmd_img_barrier, cmd_mem_barrier,
    cmd_set_full_vp_scissor, f16_to_f32, GfxPipeCfg, ImageSpec, VkContext, VkFixture,
};
use crate::backends::vulkan::spirv;
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, crc32_u32};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;
use std::ffi::CString;

pub const CASES: &[(&str, FixtureCaseFn)] = &[
    // 1. Compressed Textures BC1..BC7 + Mipchains (12)
    ("vk_fmt_bc1_rgba_unorm", test_bc1_rgba_unorm),
    ("vk_fmt_bc1_rgba_srgb", test_bc1_rgba_srgb),
    ("vk_fmt_bc2_unorm", test_bc2_unorm),
    ("vk_fmt_bc3_unorm", test_bc3_unorm),
    ("vk_fmt_bc3_srgb", test_bc3_srgb),
    ("vk_fmt_bc4_unorm", test_bc4_unorm),
    ("vk_fmt_bc5_unorm", test_bc5_unorm),
    ("vk_fmt_bc6h_ufloat", test_bc6h_ufloat),
    ("vk_fmt_bc7_unorm", test_bc7_unorm),
    ("vk_fmt_bc7_srgb", test_bc7_srgb),
    ("vk_fmt_bc1_mipchain_4_levels", test_bc1_mipchain_4_levels),
    ("vk_fmt_bc7_mipchain_4_levels", test_bc7_mipchain_4_levels),
    // 2. Tessellation (TCS + TES) & Layered / Multi-VP Geometry Shader (7)
    ("vk_pipe_tess_triangle_patch", test_tess_triangle_patch),
    ("vk_pipe_tess_quad_patch", test_tess_quad_patch),
    ("vk_pipe_tess_dynamic_levels_pc", test_tess_dynamic_levels_pc),
    ("vk_pipe_gs_layered_4_layers", test_gs_layered_4_layers),
    ("vk_pipe_gs_layered_depth_4_layers", test_gs_layered_depth_4_layers),
    ("vk_pipe_gs_multi_viewport_4", test_gs_multi_viewport_4),
    ("vk_pipe_gs_point_to_quad_expand", test_gs_point_to_quad_expand),
    // 3. Shadow-Map PCF, Reverse-Z, Subgroups, Indirect Count, Pipeline Stats, Extra Formats & Math (19)
    ("vk_pipe_shadow_map_d32_pcf", test_shadow_map_d32_pcf),
    ("vk_pipe_reverse_z_depth_ge", test_reverse_z_depth_ge),
    ("vk_compute_subgroup_add", test_subgroup_add),
    ("vk_compute_subgroup_ballot", test_subgroup_ballot),
    ("vk_compute_subgroup_broadcast_first", test_subgroup_broadcast_first),
    ("vk_pipe_draw_indexed_indirect_count", test_draw_indexed_indirect_count),
    ("vk_pipe_query_pipeline_stats_gfx", test_query_pipeline_stats_gfx),
    ("vk_pipe_query_pipeline_stats_compute", test_query_pipeline_stats_compute),
    ("vk_fmt_color_r8_snorm", test_fmt_r8_snorm),
    ("vk_fmt_color_rgba8_snorm", test_fmt_rgba8_snorm),
    ("vk_fmt_color_r16_unorm", test_fmt_r16_unorm),
    ("vk_fmt_color_rgba16_unorm", test_fmt_rgba16_unorm),
    ("vk_fmt_color_r32_sint", test_fmt_r32_sint),
    ("vk_fmt_color_rgba32_sint", test_fmt_rgba32_sint),
    ("vk_fmt_color_r16_uint", test_fmt_r16_uint),
    ("vk_fmt_color_rgba16_uint", test_fmt_rgba16_uint),
    ("vk_fmt_image_cube_array_2x6", test_fmt_cube_array_2x6),
    ("vk_fmt_depth_d32_sfloat_s8_uint", test_fmt_d32_sfloat_s8_uint),
    ("vk_compute_shader_math_fp32_int32", test_compute_shader_math_fp32_int32),
];

fn finish(fix: &VkFixture, res: Result<TestMetrics, String>) -> CaseOutcome {
    match res {
        Ok(m) => CaseOutcome::Pass(m),
        Err(error) => CaseOutcome::Fail {
            error,
            metrics: fix.metrics(""),
        },
    }
}

fn near_u8(got: u8, exp: u8, tol: i32) -> bool {
    (i32::from(got) - i32::from(exp)).abs() <= tol
}

fn px_rgba(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * w + x) as usize) * 4;
    [buf[idx], buf[idx + 1], buf[idx + 2], buf[idx + 3]]
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct PosColVtx {
    pos: [f32; 4],
    col: [f32; 4],
}

fn pos_col_input_desc() -> (
    [vk::VertexInputBindingDescription; 1],
    [vk::VertexInputAttributeDescription; 2],
) {
    (
        [vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(32)
            .input_rate(vk::VertexInputRate::VERTEX)],
        [
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .binding(0)
                .location(1)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(16),
        ],
    )
}

// ===========================================================================
// Deterministic CPU BC1..BC7 Block Encoders (Khronos Data Format Spec)
// ===========================================================================

fn pack_rgb565(r5: u8, g6: u8, b5: u8) -> u16 {
    ((u16::from(r5) & 0x1F) << 11) | ((u16::from(g6) & 0x3F) << 5) | (u16::from(b5) & 0x1F)
}

fn expand_rgb565(r5: u8, g6: u8, b5: u8) -> [u8; 3] {
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

fn srgb_u8_to_linear_u8(s: u8) -> u8 {
    let c = f32::from(s) / 255.0;
    let lin = if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    };
    (lin * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Encode a solid opaque 4x4 BC1 block (8 bytes) selecting `c0 = (r5, g6, b5)`.
fn encode_bc1_solid(r5: u8, g6: u8, b5: u8) -> [u8; 8] {
    let c0 = pack_rgb565(r5, g6, b5);
    let c1 = 0u16; // c0 >= c1 -> index 0 is ALWAYS opaque c0
    let mut b = [0u8; 8];
    b[0..2].copy_from_slice(&c0.to_le_bytes());
    b[2..4].copy_from_slice(&c1.to_le_bytes());
    // indices = 0x0000_0000 -> all 16 texels pick c0
    b
}

/// Encode a fully transparent 4x4 BC1_RGBA block (c0 <= c1, index 3 = (0,0,0,0)).
fn encode_bc1_transparent() -> [u8; 8] {
    let c0 = 0x0000u16;
    let c1 = 0xFFFFu16;
    let mut b = [0xFFu8; 8];
    b[0..2].copy_from_slice(&c0.to_le_bytes());
    b[2..4].copy_from_slice(&c1.to_le_bytes());
    b
}

/// Encode a solid 4x4 BC2 block (16 bytes): explicit 4-bit alpha `a4` + RGB565 color.
fn encode_bc2_solid(r5: u8, g6: u8, b5: u8, a4: u8) -> [u8; 16] {
    let mut b = [0u8; 16];
    let ab = ((a4 & 0x0F) << 4) | (a4 & 0x0F);
    b[0..8].fill(ab);
    let col = encode_bc1_solid(r5, g6, b5);
    b[8..16].copy_from_slice(&col);
    b
}

/// Encode a solid 4x4 BC4 single-channel block (8 bytes) with exact byte value `v`.
fn encode_bc4_solid(v: u8) -> [u8; 8] {
    [v, v, 0, 0, 0, 0, 0, 0]
}

/// Encode a solid 4x4 BC3 block (16 bytes): BC4 alpha + BC1 RGB565 color.
fn encode_bc3_solid(r5: u8, g6: u8, b5: u8, a: u8) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&encode_bc4_solid(a));
    b[8..16].copy_from_slice(&encode_bc1_solid(r5, g6, b5));
    b
}

/// Encode a solid 4x4 BC5 two-channel block (16 bytes) with exact `(r, g)`.
fn encode_bc5_solid(r: u8, g: u8) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&encode_bc4_solid(r));
    b[8..16].copy_from_slice(&encode_bc4_solid(g));
    b
}

/// Encode a solid 4x4 BC6H UFLOAT block (16 bytes) using Mode 11 (5-bit mode `0b00011`,
/// 10-bit untransformed endpoints, all texel indices = 0 selecting endpoint 0 `(rw, gw, bw)`).
fn encode_bc6h_ufloat_mode11_solid(rw: u16, gw: u16, bw: u16) -> [u8; 16] {
    let r = u128::from(rw & 0x3FF);
    let g = u128::from(gw & 0x3FF);
    let b = u128::from(bw & 0x3FF);
    // Bits [4:0] = 0b00011 (Mode 11)
    // [14:5] = rw, [24:15] = gw, [34:25] = bw
    // [44:35] = rx, [54:45] = gx, [64:55] = bx (set equal to endpoint 0)
    // [127:65] = 0 (all texels pick endpoint 0)
    let bits: u128 = 0b00011u128
        | (r << 5)
        | (g << 15)
        | (b << 25)
        | (r << 35)
        | (g << 45)
        | (b << 55);
    bits.to_le_bytes()
}

/// Reference BC6H UFLOAT 10-bit unquantization per Khronos Data Format Spec -> f32.
fn bc6h_ufloat_10bit_to_f32(x: u16) -> f32 {
    let x = u32::from(x & 0x3FF);
    let unq = if x == 0 {
        0u32
    } else if x == 0x3FF {
        0xFFFFu32
    } else {
        (x << 6) + 32
    };
    let fp16 = ((unq * 31) >> 6) as u16;
    f16_to_f32(fp16)
}

/// Encode a solid 4x4 BC7 block (16 bytes) using Mode 6 (7-bit RGBA endpoints + unique P-bit).
/// Every texel selects endpoint 0, yielding exact 8-bit `(r & !1 | p, g & !1 | p, b & !1 | p, a & !1 | p)`.
fn encode_bc7_mode6_solid(r: u8, g: u8, b: u8, a: u8, p: u8) -> [u8; 16] {
    let r7 = u128::from(r >> 1);
    let g7 = u128::from(g >> 1);
    let b7 = u128::from(b >> 1);
    let a7 = u128::from(a >> 1);
    let pb = u128::from(p & 1);
    // Mode 6: bits [6:0] = 0b100_0000 (bit 6 = 1)
    // R0[13:7], R1[20:14], G0[27:21], G1[34:28], B0[41:35], B1[48:42], A0[55:49], A1[62:56], P0[63], P1[64]
    let bits: u128 = (1u128 << 6)
        | (r7 << 7)
        | (r7 << 14)
        | (g7 << 21)
        | (g7 << 28)
        | (b7 << 35)
        | (b7 << 42)
        | (a7 << 49)
        | (a7 << 56)
        | (pb << 63)
        | (pb << 64);
    bits.to_le_bytes()
}

/// Build a 64x64 BC texture byte buffer composed of 4 32x32 quadrants (8x8 blocks each).
fn build_64x64_bc_quadrants<const BSIZE: usize>(quads: [[u8; BSIZE]; 4]) -> Vec<u8> {
    let blocks_x = 16usize;
    let blocks_y = 16usize;
    let mut out = Vec::with_capacity(blocks_x * blocks_y * BSIZE);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let q = (usize::from(bx >= 8)) + (usize::from(by >= 8) * 2);
            out.extend_from_slice(&quads[q]);
        }
    }
    out
}

/// Upload a compressed 64x64 texture, sample it via `FRAG_SAMPLE_TEX_SPV` into an RGBA8 RT,
/// and verify all 4 quadrant centers.
#[allow(clippy::too_many_arguments)]
fn run_bc_quadrant_rgba8_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    bc_bytes: &[u8],
    expected_quads: [[u8; 4]; 4],
    tol: i32,
    check_alpha: bool,
    label: &str,
) -> CaseOutcome {
    if !fix.ctx.info.texture_compression_bc {
        return CaseOutcome::Skip("device lacks textureCompressionBC feature".into());
    }
    if !fix.format_supports(format, vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return CaseOutcome::Skip(format!("{label} lacks SAMPLED_IMAGE format support"));
    }
    wd.beat("bc_tex", format.as_raw() as u64);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        let tex = fix.create_image(&ImageSpec::color_2d(
            format,
            w,
            h,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b),
                None,
            )
        }
        .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.upload_image_2d(
                &tex,
                bc_bytes,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
            )?;
            let ii = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(tex.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&ii)],
                    &[],
                );
            }
            let pc = [0.0f32; 12];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let pts = [(16, 16), (48, 16), (16, 48), (48, 48)];
            let ch_end = if check_alpha { 4 } else { 3 };
            for (qi, &(x, y)) in pts.iter().enumerate() {
                let got = px_rgba(&data, w, x, y);
                let exp = expected_quads[qi];
                for ch in 0..ch_end {
                    if !near_u8(got[ch], exp[ch], tol) {
                        return Err(format!(
                            "{label} quad {qi} @({x},{y}) got {got:?}, exp {exp:?} (tol {tol})"
                        ));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), label))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        fix.destroy_image(rt);
        fix.destroy_image(tex);
        res
    })())
}

// ===========================================================================
// 1. Compressed Textures BC1..BC7 + Mipchains (12 tests)
// ===========================================================================

fn test_bc1_rgba_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let q0 = expand_rgb565(31, 0, 0);
    let q1 = expand_rgb565(0, 63, 0);
    let q2 = expand_rgb565(10, 20, 31);
    let bytes = build_64x64_bc_quadrants([
        encode_bc1_solid(31, 0, 0),
        encode_bc1_solid(0, 63, 0),
        encode_bc1_solid(10, 20, 31),
        encode_bc1_transparent(),
    ]);
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC1_RGBA_UNORM_BLOCK, &bytes,
        [
            [q0[0], q0[1], q0[2], 255],
            [q1[0], q1[1], q1[2], 255],
            [q2[0], q2[1], q2[2], 255],
            [0, 0, 0, 0],
        ],
        2, true, "BC1_RGBA_UNORM_BLOCK 64x64 (3 solid + 1-bit alpha)",
    )
}

fn test_bc1_rgba_srgb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let e0 = expand_rgb565(24, 48, 12);
    let e1 = expand_rgb565(31, 32, 0);
    let e2 = expand_rgb565(16, 16, 31);
    let bytes = build_64x64_bc_quadrants([
        encode_bc1_solid(24, 48, 12),
        encode_bc1_solid(31, 32, 0),
        encode_bc1_solid(16, 16, 31),
        encode_bc1_transparent(),
    ]);
    let s = |rgb: [u8; 3]| [srgb_u8_to_linear_u8(rgb[0]), srgb_u8_to_linear_u8(rgb[1]), srgb_u8_to_linear_u8(rgb[2]), 255];
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC1_RGBA_SRGB_BLOCK, &bytes,
        [s(e0), s(e1), s(e2), [0, 0, 0, 0]],
        3, true, "BC1_RGBA_SRGB_BLOCK 64x64 sRGB-to-linear decode",
    )
}

fn test_bc2_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let e0 = expand_rgb565(31, 16, 0);
    let e1 = expand_rgb565(0, 63, 15);
    let e2 = expand_rgb565(8, 32, 31);
    let e3 = expand_rgb565(24, 48, 24);
    let bytes = build_64x64_bc_quadrants([
        encode_bc2_solid(31, 16, 0, 0xF),
        encode_bc2_solid(0, 63, 15, 0xA),
        encode_bc2_solid(8, 32, 31, 0x5),
        encode_bc2_solid(24, 48, 24, 0x0),
    ]);
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC2_UNORM_BLOCK, &bytes,
        [
            [e0[0], e0[1], e0[2], 0xFF],
            [e1[0], e1[1], e1[2], 0xAA],
            [e2[0], e2[1], e2[2], 0x55],
            [e3[0], e3[1], e3[2], 0x00],
        ],
        2, true, "BC2_UNORM_BLOCK 64x64 (explicit 4-bit alpha)",
    )
}

fn test_bc3_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let e0 = expand_rgb565(28, 12, 4);
    let e1 = expand_rgb565(4, 52, 12);
    let e2 = expand_rgb565(12, 20, 29);
    let e3 = expand_rgb565(20, 40, 20);
    let bytes = build_64x64_bc_quadrants([
        encode_bc3_solid(28, 12, 4, 255),
        encode_bc3_solid(4, 52, 12, 192),
        encode_bc3_solid(12, 20, 29, 96),
        encode_bc3_solid(20, 40, 20, 32),
    ]);
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC3_UNORM_BLOCK, &bytes,
        [
            [e0[0], e0[1], e0[2], 255],
            [e1[0], e1[1], e1[2], 192],
            [e2[0], e2[1], e2[2], 96],
            [e3[0], e3[1], e3[2], 32],
        ],
        2, true, "BC3_UNORM_BLOCK 64x64 (8-bit alpha + RGB565)",
    )
}

fn test_bc3_srgb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let e0 = expand_rgb565(24, 48, 16);
    let e1 = expand_rgb565(16, 24, 28);
    let e2 = expand_rgb565(31, 63, 0);
    let e3 = expand_rgb565(12, 32, 24);
    let bytes = build_64x64_bc_quadrants([
        encode_bc3_solid(24, 48, 16, 220),
        encode_bc3_solid(16, 24, 28, 140),
        encode_bc3_solid(31, 63, 0, 80),
        encode_bc3_solid(12, 32, 24, 255),
    ]);
    let s = |rgb: [u8; 3], a: u8| [srgb_u8_to_linear_u8(rgb[0]), srgb_u8_to_linear_u8(rgb[1]), srgb_u8_to_linear_u8(rgb[2]), a];
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC3_SRGB_BLOCK, &bytes,
        [s(e0, 220), s(e1, 140), s(e2, 80), s(e3, 255)],
        3, true, "BC3_SRGB_BLOCK 64x64 sRGB RGB + linear alpha",
    )
}

fn test_bc4_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let bytes = build_64x64_bc_quadrants([
        encode_bc4_solid(240),
        encode_bc4_solid(160),
        encode_bc4_solid(80),
        encode_bc4_solid(20),
    ]);
    // Single-channel format samples as (R, 0, 0, 1)
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC4_UNORM_BLOCK, &bytes,
        [
            [240, 0, 0, 255],
            [160, 0, 0, 255],
            [80, 0, 0, 255],
            [20, 0, 0, 255],
        ],
        2, true, "BC4_UNORM_BLOCK 64x64 single-channel R",
    )
}

fn test_bc5_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let bytes = build_64x64_bc_quadrants([
        encode_bc5_solid(250, 30),
        encode_bc5_solid(128, 220),
        encode_bc5_solid(40, 180),
        encode_bc5_solid(200, 100),
    ]);
    // Two-channel normal-map format samples as (R, G, 0, 1)
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC5_UNORM_BLOCK, &bytes,
        [
            [250, 30, 0, 255],
            [128, 220, 0, 255],
            [40, 180, 0, 255],
            [200, 100, 0, 255],
        ],
        2, true, "BC5_UNORM_BLOCK 64x64 dual-channel RG",
    )
}

fn test_bc6h_ufloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.texture_compression_bc {
        return CaseOutcome::Skip("device lacks textureCompressionBC feature".into());
    }
    if !fix.format_supports(vk::Format::BC6H_UFLOAT_BLOCK, vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return CaseOutcome::Skip("BC6H_UFLOAT_BLOCK not supported".into());
    }
    wd.beat("bc6h_ufloat", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        // Mode 11 10-bit endpoints: 495 -> 1.0, 528 -> ~2.0, 462 -> ~0.5, 429 -> ~0.25, 0 -> 0.0
        let eps: [(u16, u16, u16); 4] = [
            (495, 462, 429), // (~1.0, ~0.5, ~0.25)
            (528, 495, 0),   // (~2.0, ~1.0, 0.0) — HDR > 1.0!
            (0, 528, 462),   // (0.0, ~2.0, ~0.5)
            (429, 0, 528),   // (~0.25, 0.0, ~2.0)
        ];
        let bc_bytes = build_64x64_bc_quadrants([
            encode_bc6h_ufloat_mode11_solid(eps[0].0, eps[0].1, eps[0].2),
            encode_bc6h_ufloat_mode11_solid(eps[1].0, eps[1].1, eps[1].2),
            encode_bc6h_ufloat_mode11_solid(eps[2].0, eps[2].1, eps[2].2),
            encode_bc6h_ufloat_mode11_solid(eps[3].0, eps[3].1, eps[3].2),
        ]);
        let tex = fix.create_image(&ImageSpec::color_2d(
            vk::Format::BC6H_UFLOAT_BLOCK, w, h,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R16G16B16A16_SFLOAT, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None) }
            .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(vk::Format::R16G16B16A16_SFLOAT, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.upload_image_2d(&tex, &bc_bytes, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ)?;
            let ii = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(tex.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii)],
                    &[],
                );
            }
            let pc = [0.0f32; 12];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 8, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let pts = [(16u32, 16u32), (48, 16), (16, 48), (48, 48)];
            for (qi, &(x, y)) in pts.iter().enumerate() {
                let off = ((y * w + x) as usize) * 8;
                let got = [
                    f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]])),
                    f16_to_f32(u16::from_le_bytes([data[off + 2], data[off + 3]])),
                    f16_to_f32(u16::from_le_bytes([data[off + 4], data[off + 5]])),
                    f16_to_f32(u16::from_le_bytes([data[off + 6], data[off + 7]])),
                ];
                let exp = [
                    bc6h_ufloat_10bit_to_f32(eps[qi].0),
                    bc6h_ufloat_10bit_to_f32(eps[qi].1),
                    bc6h_ufloat_10bit_to_f32(eps[qi].2),
                    1.0,
                ];
                for ch in 0..4 {
                    if (got[ch] - exp[ch]).abs() > 0.03 {
                        return Err(format!("BC6H_UFLOAT quad {qi} got {got:?}, exp {exp:?}"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), "BC6H_UFLOAT_BLOCK HDR Mode 11 (values up to 2.0)"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        fix.destroy_image(rt);
        fix.destroy_image(tex);
        res
    })())
}

fn test_bc7_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    // Mode 6 with matching LSB per quad -> EXACT 8-bit RGBA decode!
    let bytes = build_64x64_bc_quadrants([
        encode_bc7_mode6_solid(240, 60, 120, 254, 0),
        encode_bc7_mode6_solid(21, 231, 91, 201, 1),
        encode_bc7_mode6_solid(80, 140, 250, 128, 0),
        encode_bc7_mode6_solid(255, 255, 1, 65, 1),
    ]);
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC7_UNORM_BLOCK, &bytes,
        [
            [240, 60, 120, 254],
            [21, 231, 91, 201],
            [80, 140, 250, 128],
            [255, 255, 1, 65],
        ],
        2, true, "BC7_UNORM_BLOCK 64x64 Mode 6 exact RGBA",
    )
}

fn test_bc7_srgb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let raw = [
        [240u8, 180, 120, 254],
        [101u8, 221, 161, 191],
        [188u8, 188, 188, 128],
        [255u8, 127, 63, 255],
    ];
    let bytes = build_64x64_bc_quadrants([
        encode_bc7_mode6_solid(raw[0][0], raw[0][1], raw[0][2], raw[0][3], 0),
        encode_bc7_mode6_solid(raw[1][0], raw[1][1], raw[1][2], raw[1][3], 1),
        encode_bc7_mode6_solid(raw[2][0], raw[2][1], raw[2][2], raw[2][3], 0),
        encode_bc7_mode6_solid(raw[3][0], raw[3][1], raw[3][2], raw[3][3], 1),
    ]);
    let s = |c: [u8; 4]| [srgb_u8_to_linear_u8(c[0]), srgb_u8_to_linear_u8(c[1]), srgb_u8_to_linear_u8(c[2]), c[3]];
    run_bc_quadrant_rgba8_test(
        fix, wd, vk::Format::BC7_SRGB_BLOCK, &bytes,
        [s(raw[0]), s(raw[1]), s(raw[2]), s(raw[3])],
        3, true, "BC7_SRGB_BLOCK 64x64 Mode 6 sRGB-to-linear",
    )
}

fn run_bc_mipchain_test<const BSIZE: usize>(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    mip_blocks: [[u8; BSIZE]; 4],
    mip_expected: [[u8; 4]; 4],
    label: &str,
) -> CaseOutcome {
    if !fix.ctx.info.texture_compression_bc {
        return CaseOutcome::Skip("device lacks textureCompressionBC feature".into());
    }
    if !fix.format_supports(format, vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return CaseOutcome::Skip(format!("{label} lacks SAMPLED_IMAGE support"));
    }
    wd.beat("bc_mipchain", format.as_raw() as u64);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let mut tspec = ImageSpec::color_2d(
            format, 64, 64,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        );
        tspec.mip_levels = 4;
        let tex = fix.create_image(&tspec)?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;

        // Build contiguous staging buffer for mip 0 (64x64=256 blks), mip 1 (32x32=64), mip 2 (16x16=16), mip 3 (8x8=4)
        let dims = [64u32, 32, 16, 8];
        let mut stage_data = Vec::new();
        let mut regions = Vec::with_capacity(4);
        for (lvl, &d) in dims.iter().enumerate() {
            let off = stage_data.len() as u64;
            let nblocks = ((d / 4) * (d / 4)) as usize;
            for _ in 0..nblocks {
                stage_data.extend_from_slice(&mip_blocks[lvl]);
            }
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(off)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: lvl as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: d, height: d, depth: 1 }),
            );
        }
        let staging = fix.ctx.create_buffer(stage_data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, fix.host_coherent_flags())?;

        let sampler = unsafe {
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .min_lod(0.0)
                    .max_lod(4.0),
                None,
            )
        }
        .map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None) }
            .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], 16, 16)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_LOD_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        gcfg.push_const_size = 16;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&staging, &stage_data)?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, tex.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE, 0, 4, 0, 1);
                dev.cmd_copy_buffer_to_image(cb, staging.buffer, tex.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
                cmd_img_barrier(dev, cb, tex.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ, 0, 4, 0, 1);
            })?;
            let ii = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(tex.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii)],
                    &[],
                );
            }

            let mut acc_crc = 0u32;
            for (lvl, exp) in mip_expected.iter().enumerate() {
                let pc: [f32; 4] = [lvl as f32, 0.0, 0.0, 0.0];
                fix.run_oneshot(|dev, cb| unsafe {
                    let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                    let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 16 } })
                        .clear_values(&clr);
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, 16, 16);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                    dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                })?;
                let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
                acc_crc ^= crc32(&data);
                let p = px_rgba(&data, 16, 8, 8);
                for ch in 0..3 {
                    if !near_u8(p[ch], exp[ch], 2) {
                        return Err(format!("{label} mip {lvl} got {p:?}, exp {exp:?}"));
                    }
                }
            }
            Ok(fix.metrics_crc(acc_crc, label))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(staging);
        fix.destroy_image(rt);
        fix.destroy_image(tex);
        res
    })())
}

fn test_bc1_mipchain_4_levels(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_bc_mipchain_test(
        fix, wd, vk::Format::BC1_RGBA_UNORM_BLOCK,
        [
            encode_bc1_solid(31, 0, 0),
            encode_bc1_solid(0, 63, 0),
            encode_bc1_solid(0, 0, 31),
            encode_bc1_solid(31, 63, 0),
        ],
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 0, 255]],
        "BC1 64x64 4-level mipchain textureLod",
    )
}

fn test_bc7_mipchain_4_levels(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_bc_mipchain_test(
        fix, wd, vk::Format::BC7_UNORM_BLOCK,
        [
            encode_bc7_mode6_solid(240, 20, 20, 254, 0),
            encode_bc7_mode6_solid(20, 240, 20, 254, 0),
            encode_bc7_mode6_solid(20, 20, 240, 254, 0),
            encode_bc7_mode6_solid(240, 240, 20, 254, 0),
        ],
        [[240, 20, 20, 254], [20, 240, 20, 254], [20, 20, 240, 254], [240, 240, 20, 254]],
        "BC7 64x64 4-level mipchain textureLod",
    )
}

// ===========================================================================
// 2. Tessellation (TCS + TES) & Layered / Multi-VP Geometry Shader (7 tests)
// ===========================================================================

fn build_tess_pipeline(
    ctx: &VkContext,
    tesc_spv: &[u32],
    tese_spv: &[u32],
    patch_control_points: u32,
    rp: vk::RenderPass,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let dev = &ctx.device;
    let vm = ctx.create_shader_module(spirv::VERT_TESS_PASS_SPV)?;
    let tcm = ctx.create_shader_module(tesc_spv)?;
    let tem = ctx.create_shader_module(tese_spv)?;
    let fm = ctx.create_shader_module(spirv::FRAG_VTX_COLOR_SPV)?;

    let push_r = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::TESSELLATION_CONTROL | vk::ShaderStageFlags::TESSELLATION_EVALUATION)
        .offset(0)
        .size(16)];
    let pl = unsafe {
        dev.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_r),
            None,
        )
    }
    .map_err(|e| format!("tess pl: {e}"))?;

    let entry = CString::new("main").expect("valid cstr");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(&entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::TESSELLATION_CONTROL).module(tcm).name(&entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::TESSELLATION_EVALUATION).module(tem).name(&entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(&entry),
    ];
    let (vbinds, vattrs) = pos_col_input_desc();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vbinds)
        .vertex_attribute_descriptions(&vattrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::PATCH_LIST);
    let tess = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(patch_control_points);
    let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default();
    let cb_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
    let dyn_s = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_s);

    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .tessellation_state(&tess)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .render_pass(rp)
        .subpass(0)];

    let res = unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) };
    unsafe {
        dev.destroy_shader_module(fm, None);
        dev.destroy_shader_module(tem, None);
        dev.destroy_shader_module(tcm, None);
        dev.destroy_shader_module(vm, None);
    }
    match res {
        Ok(pipes) => Ok((pl, pipes[0])),
        Err((_, e)) => {
            unsafe { dev.destroy_pipeline_layout(pl, None) };
            Err(format!("tess pipeline: {e}"))
        }
    }
}

fn test_tess_triangle_patch(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.tessellation_shader {
        return CaseOutcome::Skip("device lacks tessellationShader feature".into());
    }
    wd.beat("tess_tri", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (layout, pipe) = build_tess_pipeline(&fix.ctx, spirv::TESC_TRI_SPV, spirv::TESE_TRI_SPV, 3, rp)?;

        // Large red triangle; TESE_TRI_SPV boosts Green channel by 27*u*v*w*disp at interior tessellated vertices!
        let verts = [
            PosColVtx { pos: [-0.9, -0.9, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.9, -0.9, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.0, 0.9, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            // outer=4, inner=4, disp=0.9 -> center interior vertex gets green ~0.9 (~230) while corners stay green=0!
            let pc: [f32; 4] = [4.0, 4.0, 0.9, 0.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::TESSELLATION_CONTROL | vk::ShaderStageFlags::TESSELLATION_EVALUATION, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            // Find peak green in the rasterized image (proving interior tessellated vertices were generated & displaced!)
            let mut max_g = 0u8;
            let mut red_pixels = 0usize;
            for i in 0..(w * h) as usize {
                let r = data[i * 4];
                let g = data[i * 4 + 1];
                if r > 200 {
                    red_pixels += 1;
                    if g > max_g {
                        max_g = g;
                    }
                }
            }
            if red_pixels < 500 || max_g < 140 {
                return Err(format!("tess tri patch failed: red_pixels={red_pixels} max_interior_green={max_g} (expected >=140)"));
            }
            Ok(fix.metrics_crc(crc32(&data), format!("TCS+TES triangle patch (lvl=4, peak_g={max_g})")))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_tess_quad_patch(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.tessellation_shader {
        return CaseOutcome::Skip("device lacks tessellationShader feature".into());
    }
    wd.beat("tess_quad", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (layout, pipe) = build_tess_pipeline(&fix.ctx, spirv::TESC_QUAD_SPV, spirv::TESE_QUAD_SPV, 4, rp)?;

        let verts = [
            PosColVtx { pos: [-0.8, -0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.8, -0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.8, 0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [-0.8, 0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            // outer=4, inner=4, disp=0.95 -> center vertex at (u=0.5,v=0.5) has sin(pi/2)*sin(pi/2)=1.0 -> green ~242!
            let pc: [f32; 4] = [4.0, 4.0, 0.95, 0.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::TESSELLATION_CONTROL | vk::ShaderStageFlags::TESSELLATION_EVALUATION, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 4, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let mut max_g = 0u8;
            for i in 0..(w * h) as usize {
                if data[i * 4 + 2] > 200 && data[i * 4 + 1] > max_g {
                    max_g = data[i * 4 + 1];
                }
            }
            if max_g < 180 {
                return Err(format!("tess quad patch peak interior green too low: {max_g} (expected >=180)"));
            }
            Ok(fix.metrics_crc(crc32(&data), format!("TCS+TES quad patch (lvl=4, peak_g={max_g})")))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_tess_dynamic_levels_pc(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.tessellation_shader {
        return CaseOutcome::Skip("device lacks tessellationShader feature".into());
    }
    wd.beat("tess_dyn_lvl", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (layout, pipe) = build_tess_pipeline(&fix.ctx, spirv::TESC_QUAD_SPV, spirv::TESE_QUAD_SPV, 4, rp)?;

        let verts = [
            PosColVtx { pos: [-0.8, -0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.8, -0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.8, 0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [-0.8, 0.8, 0.0, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            let run_level = |lvl: f32| -> Result<(u8, u32), String> {
                let pc: [f32; 4] = [lvl, lvl, 0.9, 0.0];
                fix.run_oneshot(|dev, cb| unsafe {
                    let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                    let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .clear_values(&clr);
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::TESSELLATION_CONTROL | vk::ShaderStageFlags::TESSELLATION_EVALUATION, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_draw(cb, 4, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                })?;
                let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
                let max_g = (0..(w * h) as usize).map(|i| data[i * 4 + 1]).max().unwrap_or(0);
                Ok((max_g, crc32(&data)))
            };
            // At level=1, only 4 corner vertices exist (u,v in {0,1} -> sin(u*pi)=0 -> green == 0 everywhere!)
            // At level=8, dense interior grid -> center green ~230!
            let (g1, c1) = run_level(1.0)?;
            let (g8, c8) = run_level(8.0)?;
            if g1 > 5 || g8 < 200 {
                return Err(format!("tess level 1 vs 8 failed: lvl1 max_g={g1} (exp <=5), lvl8 max_g={g8} (exp >=200)"));
            }
            Ok(fix.metrics_crc(c1 ^ c8, format!("tess dynamic levels: lvl1 max_g={g1} vs lvl8 max_g={g8}")))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn build_gs_pipeline(
    ctx: &VkContext,
    geom_spv: &[u32],
    rp: vk::RenderPass,
    viewport_count: u32,
    push_size: u32,
    depth_enable: bool,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let dev = &ctx.device;
    let vm = ctx.create_shader_module(spirv::VERT_TESS_PASS_SPV)?;
    let gm = ctx.create_shader_module(geom_spv)?;
    let fm = ctx.create_shader_module(spirv::FRAG_VTX_COLOR_SPV)?;

    let push_r = if push_size > 0 {
        vec![vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::GEOMETRY)
            .offset(0)
            .size(push_size)]
    } else {
        Vec::new()
    };
    let pl = unsafe {
        dev.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_r),
            None,
        )
    }
    .map_err(|e| format!("gs pl: {e}"))?;

    let entry = CString::new("main").expect("valid cstr");
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(&entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::GEOMETRY).module(gm).name(&entry),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(&entry),
    ];
    let (vbinds, vattrs) = pos_col_input_desc();
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vbinds)
        .vertex_attribute_descriptions(&vattrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::POINT_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(viewport_count)
        .scissor_count(viewport_count);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_enable)
        .depth_write_enable(depth_enable)
        .depth_compare_op(vk::CompareOp::LESS);
    let cb_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&cb_att);
    let dyn_s = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_s);

    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(pl)
        .render_pass(rp)
        .subpass(0)];

    let res = unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) };
    unsafe {
        dev.destroy_shader_module(fm, None);
        dev.destroy_shader_module(gm, None);
        dev.destroy_shader_module(vm, None);
    }
    match res {
        Ok(pipes) => Ok((pl, pipes[0])),
        Err((_, e)) => {
            unsafe { dev.destroy_pipeline_layout(pl, None) };
            Err(format!("gs pipeline: {e}"))
        }
    }
}

fn readback_image_2d_layers(
    fix: &VkFixture,
    img: &crate::backends::vulkan::fixture::OwnedImage,
    layers: u32,
) -> Result<Vec<u8>, String> {
    let total = (img.width as usize) * (img.height as usize) * 4 * (layers as usize);
    let (staging, _) = fix
        .ctx
        .create_readback_buffer(total as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    let res = fix.run_oneshot(|dev, cb| unsafe {
        let reg = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: layers,
            })
            .image_extent(vk::Extent3D { width: img.width, height: img.height, depth: 1 })];
        dev.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, staging.buffer, &reg);
        cmd_mem_barrier(dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ);
    });
    let out = match res {
        Ok(()) => fix.ctx.read_buffer(&staging, total),
        Err(e) => Err(e),
    };
    fix.ctx.destroy_buffer(staging);
    out
}

fn test_gs_layered_4_layers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.geometry_shader {
        return CaseOutcome::Skip("device lacks geometryShader feature".into());
    }
    wd.beat("gs_layered_4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.array_layers = 4;
        spec.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        let img = fix.create_image(&spec)?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp)
                    .attachments(&[img.view])
                    .width(w)
                    .height(h)
                    .layers(4),
                None,
            )
        }
        .map_err(|e| format!("fb 4 layers: {e}"))?;
        let (layout, pipe) = build_gs_pipeline(&fix.ctx, spirv::GEOM_LAYERED_4_SPV, rp, 1, 32, false)?;
        let vbo = fix.ctx.create_buffer(32, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            let pt = [PosColVtx { pos: [0.0, 0.0, 0.0, 1.0], col: [1.0; 4] }];
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&pt))?;
            let pc: [f32; 8] = [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::GEOMETRY, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 1, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = readback_image_2d_layers(fix, &img, 4)?;
            let expected: [[u8; 4]; 4] = [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ];
            let layer_bytes = (w * h * 4) as usize;
            for l in 0..4usize {
                let slice = &data[l * layer_bytes..(l + 1) * layer_bytes];
                let p = px_rgba(slice, w, 8, 8);
                for ch in 0..4 {
                    if !near_u8(p[ch], expected[l][ch], 2) {
                        return Err(format!("GS layered rendering layer {l} got {p:?}, exp {:?}", expected[l]));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), "GS gl_Layer=0..3 into 4-layer 2D_ARRAY (1 draw)"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(img);
        res
    })())
}

fn test_gs_layered_depth_4_layers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.geometry_shader {
        return CaseOutcome::Skip("device lacks geometryShader feature".into());
    }
    wd.beat("gs_layered_depth", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let mut cspec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        cspec.array_layers = 4;
        cspec.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        let col = fix.create_image(&cspec)?;
        let mut dspec = ImageSpec::depth_2d(vk::Format::D32_SFLOAT, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.array_layers = 4;
        dspec.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        let dep = fix.create_image(&dspec)?;

        let rp = fix.create_render_pass_color_depth(vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT, vk::AttachmentLoadOp::DONT_CARE)?;
        let fb = unsafe {
            dev.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp)
                    .attachments(&[col.view, dep.view])
                    .width(w)
                    .height(h)
                    .layers(4),
                None,
            )
        }
        .map_err(|e| format!("fb 4 layers depth: {e}"))?;
        let (layout, pipe) = build_gs_pipeline(&fix.ctx, spirv::GEOM_LAYERED_4_SPV, rp, 1, 32, true)?;
        let vbo = fix.ctx.create_buffer(32, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            let pt = [PosColVtx { pos: [0.0, 0.0, 0.0, 1.0], col: [1.0; 4] }];
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&pt))?;
            // Draw 1: per-layer Z = [0.2, 0.8, 0.2, 0.8], original colors (R, G, B, Y)
            // Draw 2: all layers Z = 0.5, white override -> layers 0 & 2 keep R/B, layers 1 & 3 become white!
            let pc1: [f32; 8] = [0.2, 0.8, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0];
            let pc2: [f32; 8] = [0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clrs);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::GEOMETRY, 0, bytemuck::cast_slice(&pc1));
                dev.cmd_draw(cb, 1, 1, 0, 0);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::GEOMETRY, 0, bytemuck::cast_slice(&pc2));
                dev.cmd_draw(cb, 1, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = readback_image_2d_layers(fix, &col, 4)?;
            let expected: [[u8; 4]; 4] = [
                [255, 0, 0, 255],     // layer 0: z=0.2 beat z=0.5 -> Red
                [255, 255, 255, 255], // layer 1: z=0.5 beat z=0.8 -> White
                [0, 0, 255, 255],     // layer 2: z=0.2 beat z=0.5 -> Blue
                [255, 255, 255, 255], // layer 3: z=0.5 beat z=0.8 -> White
            ];
            let layer_bytes = (w * h * 4) as usize;
            for l in 0..4usize {
                let slice = &data[l * layer_bytes..(l + 1) * layer_bytes];
                let p = px_rgba(slice, w, 8, 8);
                for ch in 0..3 {
                    if !near_u8(p[ch], expected[l][ch], 2) {
                        return Err(format!("GS layered depth layer {l} got {p:?}, exp {:?}", expected[l]));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), "GS layered color+depth 4-layer independent Z test"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_gs_multi_viewport_4(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.geometry_shader || !fix.ctx.info.multi_viewport || fix.ctx.info.limits.max_viewports < 4 {
        return CaseOutcome::Skip("requires geometryShader + multiViewport (>=4 viewports)".into());
    }
    wd.beat("gs_multivp_4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (layout, pipe) = build_gs_pipeline(&fix.ctx, spirv::GEOM_MULTIVIEWPORT_4_SPV, rp, 4, 0, false)?;
        let vbo = fix.ctx.create_buffer(32, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            let pt = [PosColVtx { pos: [0.0, 0.0, 0.0, 1.0], col: [1.0; 4] }];
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&pt))?;
            let vps = [
                vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
                vk::Viewport { x: 16.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
                vk::Viewport { x: 0.0, y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
                vk::Viewport { x: 16.0, y: 16.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 },
            ];
            let scs = [
                vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 16 } },
                vk::Rect2D { offset: vk::Offset2D { x: 16, y: 0 }, extent: vk::Extent2D { width: 16, height: 16 } },
                vk::Rect2D { offset: vk::Offset2D { x: 0, y: 16 }, extent: vk::Extent2D { width: 16, height: 16 } },
                vk::Rect2D { offset: vk::Offset2D { x: 16, y: 16 }, extent: vk::Extent2D { width: 16, height: 16 } },
            ];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                dev.cmd_set_viewport(cb, 0, &vps);
                dev.cmd_set_scissor(cb, 0, &scs);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_draw(cb, 1, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let checks = [
                (8u32, 8u32, [255u8, 0, 0]),
                (24, 8, [0, 255, 0]),
                (8, 24, [0, 0, 255]),
                (24, 24, [0, 255, 255]),
            ];
            for (qi, (x, y, exp)) in checks.into_iter().enumerate() {
                let p = px_rgba(&data, w, x, y);
                for ch in 0..3 {
                    if !near_u8(p[ch], exp[ch], 2) {
                        return Err(format!("GS multi-viewport {qi} got {p:?}, exp {exp:?}"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), "GS gl_ViewportIndex 4 viewports (1 draw)"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_gs_point_to_quad_expand(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.geometry_shader {
        return CaseOutcome::Skip("device lacks geometryShader feature".into());
    }
    wd.beat("gs_pt_to_quad", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (layout, pipe) = build_gs_pipeline(&fix.ctx, spirv::GEOM_POINT_TO_QUAD_SPV, rp, 1, 0, false)?;

        // 4 points (cx, cy, half_w, half_h) expanded by GS into 4 quadrant quads!
        let pts = [
            PosColVtx { pos: [-0.5, -0.5, 0.4, 0.4], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.5, -0.5, 0.4, 0.4], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-0.5, 0.5, 0.4, 0.4], col: [0.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.5, 0.5, 0.4, 0.4], col: [1.0, 0.0, 1.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&pts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&pts))?;
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_draw(cb, 4, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let checks = [
                (8u32, 8u32, [255u8, 0, 0]),
                (24, 8, [0, 255, 0]),
                (8, 24, [0, 0, 255]),
                (24, 24, [255, 0, 255]),
            ];
            for (qi, (x, y, exp)) in checks.into_iter().enumerate() {
                let p = px_rgba(&data, w, x, y);
                for ch in 0..3 {
                    if !near_u8(p[ch], exp[ch], 2) {
                        return Err(format!("GS point-to-quad {qi} got {p:?}, exp {exp:?}"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), "GS point->quad expansion (4 points -> 4 quads)"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

// ===========================================================================
// 3. Shadow-Map PCF, Reverse-Z, Subgroups, Indirect Count, Stats & Formats (19 tests)
// ===========================================================================

fn test_shadow_map_d32_pcf(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let req = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if !fix.format_supports(vk::Format::D32_SFLOAT, req) {
        return CaseOutcome::Skip("D32_SFLOAT lacks DEPTH_STENCIL_ATTACHMENT|SAMPLED_IMAGE".into());
    }
    wd.beat("shadow_d32_pcf", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let shadow_dep = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT, w, h,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let dummy_col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let final_rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;

        let rp_depth = fix.create_render_pass_color_depth(vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT, vk::AttachmentLoadOp::DONT_CARE)?;
        let fb_depth = fix.create_framebuffer(rp_depth, &[dummy_col.view, shadow_dep.view], w, h)?;
        let mut gcfg_d = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp_depth);
        gcfg_d.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let (layout_d, pipe_d) = build_graphics_pipeline(&fix.ctx, &gcfg_d)?;

        // PCF comparison sampler (compareEnable = TRUE, LESS)
        let sampler = unsafe {
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .compare_enable(true)
                    .compare_op(vk::CompareOp::LESS),
                None,
            )
        }
        .map_err(|e| format!("shadow sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None) }
            .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp_lit = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb_lit = fix.create_framebuffer(rp_lit, &[final_rt.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg_l = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SHADOW_PCF_SPV, rp_lit);
        gcfg_l.set_layouts = &set_layouts;
        gcfg_l.push_const_size = 16;
        let (layout_l, pipe_l) = build_graphics_pipeline(&fix.ctx, &gcfg_l)?;

        let res = (|| {
            let ii = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(shadow_dep.view)
                .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&ii)],
                    &[],
                );
            }
            // Pass 1: Occluder on left half at z = 0.25 (right half stays clear depth 1.0)
            let pc_occ: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            // Pass 2: Sample shadow map with ref_z = 0.5 -> left: 0.5 < 0.25 (FALSE=0.0 dark), right: 0.5 < 1.0 (TRUE=1.0 lit!)
            let pc_ref: [f32; 4] = [0.5, 0.0, 0.0, 0.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };
                let clrs_d = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                dev.cmd_begin_render_pass(cb, &vk::RenderPassBeginInfo::default().render_pass(rp_depth).framebuffer(fb_depth).render_area(area).clear_values(&clrs_d), vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_d);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout_d, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_occ));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_render_pass(cb);

                cmd_img_barrier(
                    dev, cb, shadow_dep.image, vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    0, 1, 0, 1,
                );

                let clr_l = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.5, 0.5, 0.5, 1.0] } }];
                dev.cmd_begin_render_pass(cb, &vk::RenderPassBeginInfo::default().render_pass(rp_lit).framebuffer(fb_lit).render_area(area).clear_values(&clr_l), vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_l);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout_l, 0, &[set], &[]);
                dev.cmd_push_constants(cb, layout_l, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_ref));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&final_rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let shadowed = px_rgba(&data, w, 6, 16);
            let lit = px_rgba(&data, w, 24, 16);
            if !near_u8(shadowed[0], 0, 2) {
                return Err(format!("shadow map PCF left expected dark (0), got {shadowed:?}"));
            }
            if !near_u8(lit[0], 255, 2) {
                return Err(format!("shadow map PCF right expected lit (255), got {lit:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "D32_SFLOAT depth-as-SRV PCF sampler2DShadow"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe_l, None);
            dev.destroy_pipeline_layout(layout_l, None);
            dev.destroy_framebuffer(fb_lit, None);
            dev.destroy_render_pass(rp_lit, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
            dev.destroy_pipeline(pipe_d, None);
            dev.destroy_pipeline_layout(layout_d, None);
            dev.destroy_framebuffer(fb_depth, None);
            dev.destroy_render_pass(rp_depth, None);
        }
        fix.free_desc_set(set);
        fix.destroy_image(final_rt);
        fix.destroy_image(dummy_col);
        fix.destroy_image(shadow_dep);
        res
    })())
}

fn test_reverse_z_depth_ge(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("reverse_z", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dep = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ))?;
        let rp = fix.create_render_pass_color_depth(vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT, vk::AttachmentLoadOp::DONT_CARE)?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        gcfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            // Clear depth = 0.0 (far plane in Reverse-Z!)
            // 1) Near red at z=0.8 on left half (0.8 >= 0.0 PASS)
            // 2) Far green at z=0.2 fullscreen (left: 0.2 >= 0.8 FAIL; right: 0.2 >= 0.0 PASS)
            // 3) Equal blue at z=0.8 on top-left quadrant (0.8 >= 0.8 PASS -> verifies OR_EQUAL!)
            let pc1: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.8, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc2: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            let pc3: [f32; 12] = [-1.0, -1.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clrs);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                for pc in [&pc1, &pc2, &pc3] {
                    dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(pc));
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                }
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let tl = px_rgba(&data, w, 6, 6);
            let bl = px_rgba(&data, w, 6, 24);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(tl[2], 255, 2) || !near_u8(bl[0], 255, 2) || !near_u8(r[1], 255, 2) {
                return Err(format!("Reverse-Z GE failed: tl(blue)={tl:?} bl(red)={bl:?} r(green)={r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "Reverse-Z D32_SFLOAT GREATER_OR_EQUAL clear=0.0"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn run_subgroup_mode(fix: &VkFixture, wd: &WatchdogHandle, mode: u32, label: &str) -> CaseOutcome {
    let req_ops = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT;
    if !fix.ctx.info.subgroup_stages.contains(vk::ShaderStageFlags::COMPUTE)
        || !fix.ctx.info.subgroup_ops.contains(req_ops)
    {
        return CaseOutcome::Skip("device lacks compute subgroup BASIC|ARITHMETIC|BALLOT".into());
    }
    wd.beat("subgroup", u64::from(mode));
    finish(fix, (|| {
        let count = 128usize;
        let bytes = (count * 4 * 4) as u64;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SUBGROUP_OPS_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, out_b.buffer, bytes)]);
            let pc: [u32; 4] = [mode, count as u32, 0, 0];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(64), 1, 1);
            })?;

            let got = fix.ctx.read_buffer_u32(&out_b, count * 4)?;
            let sg_size = got[0];
            if sg_size == 0 || sg_size > 128 || !sg_size.is_power_of_two() {
                return Err(format!("invalid gl_SubgroupSize={sg_size}"));
            }
            for i in 0..count {
                let sgs = got[i * 4];
                let sg_id = got[i * 4 + 1];
                let lane = got[i * 4 + 2];
                let val = got[i * 4 + 3];
                if sgs != sg_size || lane >= sg_size {
                    return Err(format!("subgroup metadata corrupt at [{i}]: size={sgs} lane={lane}"));
                }
                let exp = match mode {
                    0 => sg_size * (sg_size + 1) / 2,
                    1 => {
                        let even_cnt = sg_size / 2;
                        let mask_lo = if sg_size >= 16 {
                            0x5555u32
                        } else {
                            0x5555u32 & ((1u32 << sg_size) - 1)
                        };
                        (even_cnt << 16) | mask_lo
                    }
                    _ => {
                        let first_v = sg_id * 1000 + 77;
                        let mn = 10;
                        let mx = sg_size - 1 + 10;
                        first_v + mn * 10_000 + mx * 1_000_000
                    }
                };
                if val != exp {
                    return Err(format!(
                        "{label} mismatch at [{i}] (sg_size={sg_size} sg_id={sg_id} lane={lane}): got 0x{val:08X} exp 0x{exp:08X}"
                    ));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), format!("{label} (gl_SubgroupSize={sg_size})")))
        })();

        fix.free_desc_set(set);
        pipe.destroy(&fix.ctx.device);
        fix.ctx.destroy_buffer(out_b);
        res
    })())
}

fn test_subgroup_add(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_subgroup_mode(fix, wd, 0, "subgroupAdd(lane+1)")
}

fn test_subgroup_ballot(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_subgroup_mode(fix, wd, 1, "subgroupBallot + subgroupBallotBitCount")
}

fn test_subgroup_broadcast_first(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_subgroup_mode(fix, wd, 2, "subgroupBroadcastFirst + subgroupMin/Max")
}

fn test_draw_indexed_indirect_count(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.draw_indirect_count {
        return CaseOutcome::Skip("device lacks drawIndirectCount (Vulkan 1.2) feature".into());
    }
    wd.beat("draw_idx_ind_cnt", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.vertex_bindings = &vbinds;
        gcfg.vertex_attrs = &vattrs;
        gcfg.push_const_size = 0;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        // 4 quadrant quads (4 verts each = 16 verts, 6 indices each = 24 indices)
        let make_quad = |x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]| -> [PosColVtx; 4] {
            [
                PosColVtx { pos: [x0, y0, 0.0, 1.0], col },
                PosColVtx { pos: [x1, y0, 0.0, 1.0], col },
                PosColVtx { pos: [x1, y1, 0.0, 1.0], col },
                PosColVtx { pos: [x0, y1, 0.0, 1.0], col },
            ]
        };
        let mut verts = Vec::new();
        verts.extend_from_slice(&make_quad(-1.0, -1.0, 0.0, 0.0, [1.0, 0.0, 0.0, 1.0])); // Q0 TL red
        verts.extend_from_slice(&make_quad(0.0, -1.0, 1.0, 0.0, [0.0, 1.0, 0.0, 1.0]));  // Q1 TR green
        verts.extend_from_slice(&make_quad(-1.0, 0.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0]));  // Q2 BL blue (SKIPPED!)
        verts.extend_from_slice(&make_quad(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 0.0, 1.0]));   // Q3 BR yellow (SKIPPED!)
        let mut indices = Vec::new();
        for q in 0..4u32 {
            let base = q * 4;
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let cmds: [vk::DrawIndexedIndirectCommand; 4] = [
            vk::DrawIndexedIndirectCommand { index_count: 6, instance_count: 1, first_index: 0, vertex_offset: 0, first_instance: 0 },
            vk::DrawIndexedIndirectCommand { index_count: 6, instance_count: 1, first_index: 6, vertex_offset: 0, first_instance: 0 },
            vk::DrawIndexedIndirectCommand { index_count: 6, instance_count: 1, first_index: 12, vertex_offset: 0, first_instance: 0 },
            vk::DrawIndexedIndirectCommand { index_count: 6, instance_count: 1, first_index: 18, vertex_offset: 0, first_instance: 0 },
        ];

        let vbo = fix.ctx.create_buffer((verts.len() * 32) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let ibo = fix.ctx.create_buffer((indices.len() * 4) as u64, vk::BufferUsageFlags::INDEX_BUFFER, fix.host_coherent_flags())?;
        let ind_buf = fix.ctx.create_buffer(std::mem::size_of_val(&cmds) as u64, vk::BufferUsageFlags::INDIRECT_BUFFER, fix.host_coherent_flags())?;
        let cnt_buf = fix.ctx.create_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER, fix.host_coherent_flags())?;
        let set_cnt = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.ctx.write_buffer(&ibo, bytemuck::cast_slice(&indices))?;
            let cmds_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(cmds.as_ptr().cast::<u8>(), std::mem::size_of_val(&cmds))
            };
            fix.ctx.write_buffer(&ind_buf, cmds_bytes)?;
            fix.ctx.write_buffer_u32(&cnt_buf, &[0, 0, 0, 0])?;
            fix.update_desc_ssbos(set_cnt, &[(0, cnt_buf.buffer, 16)]);

            // Compute writes cnt_buf[0] = 0 ^ 2 = 2!
            let pc_cnt: [u32; 2] = [1, 2];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set_cnt], &[]);
                dev.cmd_push_constants(cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc_cnt));
                dev.cmd_dispatch(cb, 1, 1, 1);

                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::INDIRECT_COMMAND_READ,
                );

                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_bind_index_buffer(cb, ibo.buffer, 0, vk::IndexType::UINT32);
                dev.cmd_draw_indexed_indirect_count(
                    cb,
                    ind_buf.buffer,
                    0,
                    cnt_buf.buffer,
                    0,
                    4,
                    std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
                );
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let tl = px_rgba(&data, w, 8, 8);
            let tr = px_rgba(&data, w, 24, 8);
            let bl = px_rgba(&data, w, 8, 24);
            let br = px_rgba(&data, w, 24, 24);
            if !near_u8(tl[0], 255, 2) || !near_u8(tr[1], 255, 2) || !near_u8(bl[2], 0, 2) || !near_u8(br[0], 0, 2) {
                return Err(format!("DrawIndexedIndirectCount(gpu_cnt=2/4) bad: tl={tl:?} tr={tr:?} bl={bl:?} br={br:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdDrawIndexedIndirectCount GPU count=2/4"))
        })();

        fix.free_desc_set(set_cnt);
        fix.ctx.destroy_buffer(cnt_buf);
        fix.ctx.destroy_buffer(ind_buf);
        fix.ctx.destroy_buffer(ibo);
        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_query_pipeline_stats_gfx(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.pipeline_statistics_query {
        return CaseOutcome::Skip("device lacks pipelineStatisticsQuery feature".into());
    }
    wd.beat("query_pstats_gfx", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let stats_flags = vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES
            | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES
            | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS
            | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS;
        let qp = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::PIPELINE_STATISTICS)
                    .query_count(1)
                    .pipeline_statistics(stats_flags),
                None,
            )
        }
        .map_err(|e| format!("query pool: {e}"))?;

        let res = (|| {
            let pc: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_reset_query_pool(cb, qp, 0, 1);
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                dev.cmd_begin_query(cb, qp, 0, vk::QueryControlFlags::empty());
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_query(cb, qp, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let mut vals = [[0u64; 4]; 1];
            unsafe {
                dev.get_query_pool_results(
                    qp, 0, &mut vals, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| format!("get_query_pool_results: {e}"))?;
            let [ia_verts, ia_prims, vs_inv, fs_inv] = vals[0];
            if ia_verts != 6 || ia_prims != 2 || vs_inv < 6 || fs_inv < 1024 {
                return Err(format!(
                    "pipeline stats gfx mismatch: ia_verts={ia_verts} (exp 6), ia_prims={ia_prims} (exp 2), vs={vs_inv} (>=6), fs={fs_inv} (>=1024)"
                ));
            }
            Ok(fix.metrics(format!("pstats gfx: v={ia_verts} p={ia_prims} vs={vs_inv} fs={fs_inv}")))
        })();

        unsafe {
            dev.destroy_query_pool(qp, None);
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_query_pipeline_stats_compute(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.pipeline_statistics_query {
        return CaseOutcome::Skip("device lacks pipelineStatisticsQuery feature".into());
    }
    wd.beat("query_pstats_comp", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let buf = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let qp = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::PIPELINE_STATISTICS)
                    .query_count(1)
                    .pipeline_statistics(vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS),
                None,
            )
        }
        .map_err(|e| format!("query pool compute: {e}"))?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes)]);
            let pc: [u32; 2] = [count as u32, 0x1234];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_reset_query_pool(cb, qp, 0, 1);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_begin_query(cb, qp, 0, vk::QueryControlFlags::empty());
                dev.cmd_dispatch(cb, 8, 1, 1); // 8 * 256 = 2048 invocations
                dev.cmd_end_query(cb, qp, 0);
            })?;

            let mut vals = [0u64; 1];
            unsafe {
                dev.get_query_pool_results(
                    qp, 0, &mut vals, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| format!("get_query_pool_results: {e}"))?;
            if vals[0] != 2048 {
                return Err(format!("pipeline stats compute invocations expected 2048, got {}", vals[0]));
            }
            Ok(fix.metrics(format!("pstats compute: cs_invocations={}", vals[0])))
        })();

        unsafe { dev.destroy_query_pool(qp, None) };
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

/// Upload raw texels of `format` (16x16), sample into `R32G32B32A32_SFLOAT` RT so negative/high-precision
/// values are preserved accurately, and verify the sampled `[f32; 4]` value!
fn run_sampled_float_format_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    pixel_bytes: &[u8],
    expected: [f32; 4],
    tol: f32,
    label: &str,
) -> CaseOutcome {
    if !fix.format_supports(format, vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        return CaseOutcome::Skip(format!("{label} lacks SAMPLED_IMAGE support"));
    }
    wd.beat("fmt_sample_f32", format.as_raw() as u64);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let tex = fix.create_image(&ImageSpec::color_2d(
            format, w, h, vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R32G32B32A32_SFLOAT, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None) }
            .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(vk::Format::R32G32B32A32_SFLOAT, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let mut upload = Vec::with_capacity((w * h) as usize * pixel_bytes.len());
            for _ in 0..(w * h) {
                upload.extend_from_slice(pixel_bytes);
            }
            fix.upload_image_2d(&tex, &upload, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ)?;
            let ii = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(tex.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii)],
                    &[],
                );
            }
            let pc = [0.0f32; 12];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 16, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let off = ((8 * w + 8) as usize) * 16;
            let got: [f32; 4] = *bytemuck::from_bytes(&data[off..off + 16]);
            for ch in 0..4 {
                if (got[ch] - expected[ch]).abs() > tol {
                    return Err(format!("{label} got {got:?}, exp {expected:?} (tol {tol})"));
                }
            }
            Ok(fix.metrics_crc(crc32(&data), label))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        fix.destroy_image(rt);
        fix.destroy_image(tex);
        res
    })())
}

fn test_fmt_r8_snorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    // -64i8 -> -64/127 = -0.503937
    let v = (-64i8).to_le_bytes();
    run_sampled_float_format_test(
        fix, wd, vk::Format::R8_SNORM, &v, [-64.0 / 127.0, 0.0, 0.0, 1.0], 0.01, "R8_SNORM signed upload+sample",
    )
}

fn test_fmt_rgba8_snorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let px: [u8; 4] = [(-127i8) as u8, 64u8, (-32i8) as u8, 127u8];
    run_sampled_float_format_test(
        fix, wd, vk::Format::R8G8B8A8_SNORM, &px,
        [-1.0, 64.0 / 127.0, -32.0 / 127.0, 1.0], 0.01, "R8G8B8A8_SNORM signed RGBA",
    )
}

fn test_fmt_r16_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let val = 49151u16; // ~0.75
    run_sampled_float_format_test(
        fix, wd, vk::Format::R16_UNORM, &val.to_le_bytes(),
        [f32::from(val) / 65535.0, 0.0, 0.0, 1.0], 1e-4, "R16_UNORM 16-bit precision",
    )
}

fn test_fmt_rgba16_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let vals: [u16; 4] = [16384, 32768, 49152, 65535];
    run_sampled_float_format_test(
        fix, wd, vk::Format::R16G16B16A16_UNORM, bytemuck::cast_slice(&vals),
        [
            f32::from(vals[0]) / 65535.0,
            f32::from(vals[1]) / 65535.0,
            f32::from(vals[2]) / 65535.0,
            1.0,
        ],
        1e-4, "R16G16B16A16_UNORM 16-bit RGBA",
    )
}

#[allow(clippy::too_many_arguments)]
fn run_integer_rt_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    bpp: usize,
    frag_spv: &[u32],
    pc_words: [u32; 4],
    label: &str,
    check_px: impl FnOnce(&[u8]) -> Result<(), String>,
) -> CaseOutcome {
    let req = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
    if !fix.format_supports(format, req) {
        return CaseOutcome::Skip(format!("{label} lacks COLOR_ATTACHMENT|TRANSFER_SRC"));
    }
    wd.beat("fmt_int_rt", format.as_raw() as u64);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            format, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(format, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, frag_spv, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let pc: [u32; 12] = [0, 0, 0, 0, 0, 0, 0, 0, pc_words[0], pc_words[1], pc_words[2], pc_words[3]];
            fix.run_oneshot(|dev, cb| unsafe {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { uint32: [0; 4] } }];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clr);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, bpp, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let off = ((8 * w + 8) as usize) * bpp;
            check_px(&data[off..off + bpp])?;
            Ok(fix.metrics_crc(crc32(&data), label))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_fmt_r32_sint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let val = -987_654_321i32;
    run_integer_rt_test(
        fix, wd, vk::Format::R32_SINT, 4, spirv::FRAG_SINT_PC_SPV,
        [val as u32, 0, 0, 0], "R32_SINT signed render+readback",
        |px| {
            let got = i32::from_le_bytes([px[0], px[1], px[2], px[3]]);
            if got != val {
                return Err(format!("R32_SINT got {got}, exp {val}"));
            }
            Ok(())
        },
    )
}

fn test_fmt_rgba32_sint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let vals: [i32; 4] = [-123_456, 789_012, -42, i32::MAX];
    run_integer_rt_test(
        fix, wd, vk::Format::R32G32B32A32_SINT, 16, spirv::FRAG_SINT_PC_SPV,
        [vals[0] as u32, vals[1] as u32, vals[2] as u32, vals[3] as u32],
        "R32G32B32A32_SINT signed int4",
        |px| {
            let got: [i32; 4] = *bytemuck::from_bytes(px);
            if got != vals {
                return Err(format!("RGBA32_SINT got {got:?}, exp {vals:?}"));
            }
            Ok(())
        },
    )
}

fn test_fmt_r16_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let val = 54_321u16;
    run_integer_rt_test(
        fix, wd, vk::Format::R16_UINT, 2, spirv::FRAG_UINT_PC_SPV,
        [u32::from(val), 0, 0, 0], "R16_UINT render+readback",
        |px| {
            let got = u16::from_le_bytes([px[0], px[1]]);
            if got != val {
                return Err(format!("R16_UINT got {got}, exp {val}"));
            }
            Ok(())
        },
    )
}

fn test_fmt_rgba16_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let vals: [u16; 4] = [1234, 56789, 42, 65535];
    run_integer_rt_test(
        fix, wd, vk::Format::R16G16B16A16_UINT, 8, spirv::FRAG_UINT_PC_SPV,
        [u32::from(vals[0]), u32::from(vals[1]), u32::from(vals[2]), u32::from(vals[3])],
        "R16G16B16A16_UINT render+readback",
        |px| {
            let got: [u16; 4] = *bytemuck::from_bytes(px);
            if got != vals {
                return Err(format!("RGBA16_UINT got {got:?}, exp {vals:?}"));
            }
            Ok(())
        },
    )
}

fn test_fmt_cube_array_2x6(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.image_cube_array {
        return CaseOutcome::Skip("device lacks imageCubeArray feature".into());
    }
    wd.beat("fmt_cube_array", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let face_sz = 8u32;
        let mut cspec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, face_sz, face_sz,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        );
        cspec.array_layers = 12; // 2 cubemaps * 6 faces
        cspec.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        cspec.view_type = vk::ImageViewType::CUBE_ARRAY;
        let cube = fix.create_image(&cspec)?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;

        let face_colors: [[u8; 4]; 12] = [
            // Cubemap 0 (+X,-X,+Y,-Y,+Z,-Z)
            [255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255],
            [255, 255, 0, 255], [255, 0, 255, 255], [0, 255, 255, 255],
            // Cubemap 1 (+X,-X,+Y,-Y,+Z,-Z)
            [200, 100, 50, 255], [50, 200, 100, 255], [100, 50, 200, 255],
            [180, 180, 40, 255], [180, 40, 180, 255], [40, 180, 180, 255],
        ];
        let face_px = (face_sz * face_sz) as usize;
        let mut upload = Vec::with_capacity(12 * face_px * 4);
        for c in face_colors {
            for _ in 0..face_px {
                upload.extend_from_slice(&c);
            }
        }
        let staging = fix.ctx.create_buffer(upload.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, fix.host_coherent_flags())?;
        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe { dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None) }
            .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let fb = fix.create_framebuffer(rp, &[rt.view], 8, 8)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_CUBE_ARRAY_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        gcfg.push_const_size = 16;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&staging, &upload)?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, cube.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE, 0, 1, 0, 12);
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 12,
                    })
                    .image_extent(vk::Extent3D { width: face_sz, height: face_sz, depth: 1 })];
                dev.cmd_copy_buffer_to_image(cb, staging.buffer, cube.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &reg);
                cmd_img_barrier(dev, cb, cube.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ, 0, 1, 0, 12);
            })?;

            let ii = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(cube.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&ii)],
                    &[],
                );
            }

            let dirs: [[f32; 3]; 6] = [
                [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
            ];
            let mut acc_crc = 0u32;
            for cube_idx in 0..2usize {
                for (face_idx, dir) in dirs.iter().enumerate() {
                    let pc: [f32; 4] = [dir[0], dir[1], dir[2], cube_idx as f32];
                    fix.run_oneshot(|dev, cb| unsafe {
                        let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } }];
                        let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                            .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } })
                            .clear_values(&clr);
                        dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                        cmd_set_full_vp_scissor(dev, cb, 8, 8);
                        dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                        dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));
                        dev.cmd_draw(cb, 3, 1, 0, 0);
                        dev.cmd_end_render_pass(cb);
                    })?;
                    let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
                    acc_crc ^= crc32(&data);
                    let p = px_rgba(&data, 8, 4, 4);
                    let exp = face_colors[cube_idx * 6 + face_idx];
                    for ch in 0..3 {
                        if !near_u8(p[ch], exp[ch], 2) {
                            return Err(format!("CUBE_ARRAY cube {cube_idx} face {face_idx} got {p:?}, exp {exp:?}"));
                        }
                    }
                }
            }
            Ok(fix.metrics_crc(acc_crc, "CUBE_ARRAY 2 cubemaps (12 faces) verified"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(staging);
        fix.destroy_image(rt);
        fix.destroy_image(cube);
        res
    })())
}

fn test_fmt_d32_sfloat_s8_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.format_supports(vk::Format::D32_SFLOAT_S8_UINT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        return CaseOutcome::Skip("D32_SFLOAT_S8_UINT not supported".into());
    }
    wd.beat("fmt_d32s8", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(vk::Format::D32_SFLOAT_S8_UINT, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let ds = fix.create_image(&dspec)?;
        let rp = fix.create_render_pass_color_depth(vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT_S8_UINT, vk::AttachmentLoadOp::CLEAR)?;
        let fb = fix.create_framebuffer(rp, &[col.view, ds.view], w, h)?;

        let st_write = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xFF)
            .write_mask(0xFF)
            .reference(0xA5);
        let st_eq = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(0xFF)
            .write_mask(0x00)
            .reference(0xA5);

        let mut cfg1 = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg1.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS)
            .stencil_test_enable(true)
            .front(st_write)
            .back(st_write);
        let (l1, p1) = build_graphics_pipeline(&fix.ctx, &cfg1)?;

        let mut cfg2 = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg2.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::LESS)
            .stencil_test_enable(true)
            .front(st_eq)
            .back(st_eq);
        let (l2, p2) = build_graphics_pipeline(&fix.ctx, &cfg2)?;

        let res = (|| {
            // Pass 1: Left half red at z=0.5, writes stencil=0xA5
            // Pass 2: Fullscreen green at z=0.3 (nearer) with stencil==0xA5 -> only left becomes green!
            // Pass 3: Fullscreen blue at z=0.8 (farther) with stencil==0xA5 -> fails depth everywhere!
            let pc1: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc2: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            let pc3: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default().render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .clear_values(&clrs);
                dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p1);
                dev.cmd_push_constants(cb, l1, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc1));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p2);
                dev.cmd_push_constants(cb, l2, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc2));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_push_constants(cb, l2, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc3));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_render_pass(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[1], 255, 2) || !near_u8(r[0], 0, 2) || !near_u8(r[1], 0, 2) {
                return Err(format!("D32_SFLOAT_S8_UINT bad: left(green)={l:?} right(black)={r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "D32_SFLOAT_S8_UINT combined depth+stencil"))
        })();

        unsafe {
            dev.destroy_pipeline(p2, None);
            dev.destroy_pipeline_layout(l2, None);
            dev.destroy_pipeline(p1, None);
            dev.destroy_pipeline_layout(l1, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(ds);
        fix.destroy_image(col);
        res
    })())
}

fn test_compute_shader_math_fp32_int32(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("shader_math", 0);
    finish(fix, (|| {
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let in_f = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_f = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_u = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SHADER_MATH_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
            ],
            8,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            let src_f: Vec<f32> = (0..count).map(|i| (i as f32 - 512.0) * 0.03125).collect();
            fix.ctx.write_buffer(&in_f, bytemuck::cast_slice(&src_f))?;
            fix.update_desc_ssbos(set, &[(0, in_f.buffer, bytes), (1, out_f.buffer, bytes), (2, out_u.buffer, bytes)]);
            let seed = 0x5EED_CAFEu32;
            let pc: [u32; 2] = [count as u32, seed];

            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(64), 1, 1);
            })?;

            let raw_f = fix.ctx.read_buffer(&out_f, bytes as usize)?;
            let got_f: &[f32] = bytemuck::cast_slice(&raw_f);
            let got_u = fix.ctx.read_buffer_u32(&out_u, count)?;

            for i in 0..count {
                let x = src_f[i];
                let exp_f = x.sin().mul_add(x.cos(), (x.abs() + 1.0).log2().exp2());
                if (got_f[i] - exp_f).abs() > 1e-3 {
                    return Err(format!("shader_math fp32 mismatch at [{i}]: got {} exp {exp_f}", got_f[i]));
                }
                let v = (i as u32).wrapping_mul(2_654_435_761).bitxor(seed);
                let ext = (v >> 4) & 0xFFF;
                let ins = (v & !(0xFFu32 << 8)) | (0xA5u32 << 8);
                let bc = v.count_ones();
                let lsb = (v | 1).trailing_zeros();
                let msb = 31 - (v | 1).leading_zeros();
                let prod = i64::from((i as i32) - 512) * i64::from(0x10003i32);
                let msb_p = ((prod >> 32) as i32) as u32;
                let lsb_p = (prod as i32) as u32;
                let exp_u = ext ^ ins ^ (bc << 16) ^ (lsb << 8) ^ msb ^ msb_p ^ lsb_p;
                if got_u[i] != exp_u {
                    return Err(format!("shader_math int32 bitfield mismatch at [{i}]: got 0x{:08X} exp 0x{exp_u:08X}", got_u[i]));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got_u), "shader math fma/sin/cos/exp2/log2/bitfield/imulExtended (1024)"))
        })();

        fix.free_desc_set(set);
        pipe.destroy(&fix.ctx.device);
        fix.ctx.destroy_buffer(out_u);
        fix.ctx.destroy_buffer(out_f);
        fix.ctx.destroy_buffer(in_f);
        res
    })())
}

trait BitXorHelper {
    fn bitxor(self, rhs: Self) -> Self;
}
impl BitXorHelper for u32 {
    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        self ^ rhs
    }
}
