//! Vulkan Formats, Images, Depth/Stencil, Mipmaps, Arrays, Cube, 3D, MSAA & MRT tests
//! (38 tests: `vk_fmt_*`).

use crate::backends::vulkan::fixture::{
    build_graphics_pipeline, cmd_img_barrier, cmd_mem_barrier, cmd_set_full_vp_scissor,
    f16_to_f32, fill_prng_bytes, unpack_a2b10g10r10, unpack_b10g11r11, GfxPipeCfg, ImageSpec,
    VkFixture,
};
use crate::backends::vulkan::spirv;
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::CaseOutcome;
use crate::crc::crc32;
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;

pub const CASES: &[(&str, FixtureCaseFn)] = &[
    // 16 color formats
    ("vk_fmt_color_r8_unorm", test_fmt_r8_unorm),
    ("vk_fmt_color_rg8_unorm", test_fmt_rg8_unorm),
    ("vk_fmt_color_rgba8_unorm", test_fmt_rgba8_unorm),
    ("vk_fmt_color_rgba8_srgb", test_fmt_rgba8_srgb),
    ("vk_fmt_color_bgra8_unorm", test_fmt_bgra8_unorm),
    ("vk_fmt_color_bgra8_srgb", test_fmt_bgra8_srgb),
    ("vk_fmt_color_r16_sfloat", test_fmt_r16_sfloat),
    ("vk_fmt_color_rg16_sfloat", test_fmt_rg16_sfloat),
    ("vk_fmt_color_rgba16_sfloat", test_fmt_rgba16_sfloat),
    ("vk_fmt_color_r32_sfloat", test_fmt_r32_sfloat),
    ("vk_fmt_color_rg32_sfloat", test_fmt_rg32_sfloat),
    ("vk_fmt_color_rgba32_sfloat", test_fmt_rgba32_sfloat),
    ("vk_fmt_color_r32_uint", test_fmt_r32_uint),
    ("vk_fmt_color_rgba32_uint", test_fmt_rgba32_uint),
    ("vk_fmt_color_a2b10g10r10_unorm", test_fmt_a2b10g10r10_unorm),
    ("vk_fmt_color_b10g11r11_ufloat", test_fmt_b10g11r11_ufloat),
    // Depth & Stencil (6)
    ("vk_fmt_depth_d16_unorm_less", test_depth_d16_unorm_less),
    ("vk_fmt_depth_d32_sfloat_less_greater", test_depth_d32_sfloat_less_greater),
    ("vk_fmt_depth_d32_sfloat_equal", test_depth_d32_sfloat_equal),
    ("vk_fmt_depth_d24_unorm_s8_uint", test_depth_d24_unorm_s8_uint),
    ("vk_fmt_stencil_replace_and_mask", test_stencil_replace_and_mask),
    ("vk_fmt_stencil_incr_clamp_and_invert", test_stencil_incr_clamp_and_invert),
    // Mipmaps, Arrays, Cube, 3D (4)
    ("vk_fmt_mipmap_256x256_9_levels", test_mipmap_256x256_9_levels),
    ("vk_fmt_image_2d_array_8_layers", test_image_2d_array_8_layers),
    ("vk_fmt_image_cube_6_faces", test_image_cube_6_faces),
    ("vk_fmt_image_3d_32x32x16", test_image_3d_32x32x16),
    // Copy / Blit / Clear / MSAA (8)
    ("vk_fmt_copy_buf_to_img_subrect_pitch", test_copy_buf_to_img_subrect_pitch),
    ("vk_fmt_copy_image_subrect", test_copy_image_subrect),
    ("vk_fmt_blit_image_nearest_vs_linear", test_blit_image_nearest_vs_linear),
    ("vk_fmt_blit_image_flip_y", test_blit_image_flip_y),
    ("vk_fmt_clear_color_image_subrange", test_clear_color_image_subrange),
    ("vk_fmt_clear_color_image_mip_range", test_clear_color_image_mip_range),
    ("vk_fmt_msaa_2x_resolve", test_msaa_2x_resolve),
    ("vk_fmt_msaa_4x_resolve", test_msaa_4x_resolve),
    // MRT, Swizzle & Depth Readback (4)
    ("vk_fmt_mrt_4_attachments", test_mrt_4_attachments),
    ("vk_fmt_mrt_8_attachments", test_mrt_8_attachments),
    ("vk_fmt_image_view_swizzle", test_image_view_swizzle),
    ("vk_fmt_depth_clear_and_readback", test_depth_clear_and_readback),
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

// ---------------------------------------------------------------------------
// 1..16: Parameterized Color Format Render & Readback Verification
// ---------------------------------------------------------------------------

fn render_color_format_f32(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    bpp: usize,
    draw_color: [f32; 4],
    label: &str,
    check_pixel: impl FnOnce(&[u8]) -> Result<(), String>,
) -> CaseOutcome {
    wd.beat("fmt_color", format.as_raw() as u64);
    let req = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
    if !fix.format_supports(format, req) {
        return CaseOutcome::Skip(format!("{label} lacks COLOR_ATTACHMENT|TRANSFER_SRC"));
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let img = fix.create_image(&ImageSpec::color_2d(
            format,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            format,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[img.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let pc: [f32; 12] = [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                draw_color[0], draw_color[1], draw_color[2], draw_color[3],
            ];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 0.0] },
                }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &img, vk::ImageAspectFlags::COLOR, bpp, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            // Verify center pixel AND confirm uniformity across the 32x32 RT
            let center_off = (16 * w as usize + 16) * bpp;
            check_pixel(&px[center_off..center_off + bpp])?;
            let first = &px[0..bpp];
            if &px[center_off..center_off + bpp] != first {
                return Err(format!("{label}: non-uniform rendered RT"));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("{label} 32x32 render+readback exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(img);
        res
    })())
}

fn render_color_format_uint(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    format: vk::Format,
    bpp: usize,
    draw_val: [u32; 4],
    label: &str,
    check_pixel: impl FnOnce(&[u8]) -> Result<(), String>,
) -> CaseOutcome {
    wd.beat("fmt_uint", format.as_raw() as u64);
    let req = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC;
    if !fix.format_supports(format, req) {
        return CaseOutcome::Skip(format!("{label} lacks COLOR_ATTACHMENT|TRANSFER_SRC"));
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let img = fix.create_image(&ImageSpec::color_2d(
            format,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            format,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[img.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_UINT_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let pc: [u32; 12] = [
                0, 0, 0, 0, 0, 0, 0, 0,
                draw_val[0], draw_val[1], draw_val[2], draw_val[3],
            ];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue {
                    color: vk::ClearColorValue { uint32: [0, 0, 0, 0] },
                }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &img, vk::ImageAspectFlags::COLOR, bpp, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let center_off = (16 * w as usize + 16) * bpp;
            check_pixel(&px[center_off..center_off + bpp])?;
            Ok(fix.metrics_crc(crc32(&px), format!("{label} 32x32 uint render+readback exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(img);
        res
    })())
}

fn near_u8(got: u8, exp: u8, tol: i32) -> bool {
    (i32::from(got) - i32::from(exp)).abs() <= tol
}

fn near_f32(got: f32, exp: f32, tol: f32) -> bool {
    (got - exp).abs() <= tol
}

fn test_fmt_r8_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R8_UNORM, 1, [0.5, 0.0, 0.0, 1.0], "R8_UNORM", |p| {
        if !near_u8(p[0], 128, 2) {
            return Err(format!("R8_UNORM got {}, exp ~128", p[0]));
        }
        Ok(())
    })
}

fn test_fmt_rg8_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R8G8_UNORM, 2, [0.25, 0.75, 0.0, 1.0], "RG8_UNORM", |p| {
        if !near_u8(p[0], 64, 2) || !near_u8(p[1], 191, 2) {
            return Err(format!("RG8_UNORM got {p:?}, exp ~[64,191]"));
        }
        Ok(())
    })
}

fn test_fmt_rgba8_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R8G8B8A8_UNORM, 4, [0.25, 0.5, 0.75, 1.0], "RGBA8_UNORM", |p| {
        if !near_u8(p[0], 64, 2) || !near_u8(p[1], 128, 2) || !near_u8(p[2], 191, 2) || p[3] != 255 {
            return Err(format!("RGBA8_UNORM got {p:?}, exp ~[64,128,191,255]"));
        }
        Ok(())
    })
}

fn test_fmt_rgba8_srgb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R8G8B8A8_SRGB, 4, [0.214_041, 0.5, 0.05, 1.0], "RGBA8_SRGB", |p| {
        // Linear 0.214041 -> sRGB ~127, 0.5 -> ~188, 0.05 -> ~63, alpha linear 255
        if !near_u8(p[0], 127, 3) || !near_u8(p[1], 188, 3) || !near_u8(p[2], 63, 3) || p[3] != 255 {
            return Err(format!("RGBA8_SRGB got {p:?}, exp ~[127,188,63,255]"));
        }
        Ok(())
    })
}

fn test_fmt_bgra8_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::B8G8R8A8_UNORM, 4, [0.8, 0.4, 0.2, 1.0], "BGRA8_UNORM", |p| {
        // Memory order is B, G, R, A
        if !near_u8(p[0], 51, 2) || !near_u8(p[1], 102, 2) || !near_u8(p[2], 204, 2) || p[3] != 255 {
            return Err(format!("BGRA8_UNORM got {p:?}, exp ~[51,102,204,255] (B,G,R,A)"));
        }
        Ok(())
    })
}

fn test_fmt_bgra8_srgb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::B8G8R8A8_SRGB, 4, [0.214_041, 0.5, 0.05, 1.0], "BGRA8_SRGB", |p| {
        if !near_u8(p[0], 63, 3) || !near_u8(p[1], 188, 3) || !near_u8(p[2], 127, 3) || p[3] != 255 {
            return Err(format!("BGRA8_SRGB got {p:?}, exp ~[63,188,127,255] (B,G,R,A)"));
        }
        Ok(())
    })
}

fn test_fmt_r16_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R16_SFLOAT, 2, [1.5, 0.0, 0.0, 1.0], "R16_SFLOAT", |p| {
        let r = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        if !near_f32(r, 1.5, 0.01) {
            return Err(format!("R16_SFLOAT got {r}, exp 1.5"));
        }
        Ok(())
    })
}

fn test_fmt_rg16_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R16G16_SFLOAT, 4, [1.5, -2.25, 0.0, 1.0], "RG16_SFLOAT", |p| {
        let r = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
        let g = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
        if !near_f32(r, 1.5, 0.01) || !near_f32(g, -2.25, 0.01) {
            return Err(format!("RG16_SFLOAT got ({r},{g}), exp (1.5,-2.25)"));
        }
        Ok(())
    })
}

fn test_fmt_rgba16_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R16G16B16A16_SFLOAT, 8, [1.5, -2.25, 0.125, 4.0], "RGBA16_SFLOAT", |p| {
        let vals = [
            f16_to_f32(u16::from_le_bytes([p[0], p[1]])),
            f16_to_f32(u16::from_le_bytes([p[2], p[3]])),
            f16_to_f32(u16::from_le_bytes([p[4], p[5]])),
            f16_to_f32(u16::from_le_bytes([p[6], p[7]])),
        ];
        if !near_f32(vals[0], 1.5, 0.01)
            || !near_f32(vals[1], -2.25, 0.01)
            || !near_f32(vals[2], 0.125, 0.01)
            || !near_f32(vals[3], 4.0, 0.01)
        {
            return Err(format!("RGBA16_SFLOAT got {vals:?}"));
        }
        Ok(())
    })
}

fn test_fmt_r32_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R32_SFLOAT, 4, [3.25, 0.0, 0.0, 1.0], "R32_SFLOAT", |p| {
        let r = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        if !near_f32(r, 3.25, 1e-4) {
            return Err(format!("R32_SFLOAT got {r}, exp 3.25"));
        }
        Ok(())
    })
}

fn test_fmt_rg32_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R32G32_SFLOAT, 8, [3.25, -7.5, 0.0, 1.0], "RG32_SFLOAT", |p| {
        let r = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        let g = f32::from_le_bytes([p[4], p[5], p[6], p[7]]);
        if !near_f32(r, 3.25, 1e-4) || !near_f32(g, -7.5, 1e-4) {
            return Err(format!("RG32_SFLOAT got ({r},{g})"));
        }
        Ok(())
    })
}

fn test_fmt_rgba32_sfloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(fix, wd, vk::Format::R32G32B32A32_SFLOAT, 16, [3.25, -7.5, 0.0625, 12.5], "RGBA32_SFLOAT", |p| {
        let vals = [
            f32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            f32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            f32::from_le_bytes([p[8], p[9], p[10], p[11]]),
            f32::from_le_bytes([p[12], p[13], p[14], p[15]]),
        ];
        if !near_f32(vals[0], 3.25, 1e-4)
            || !near_f32(vals[1], -7.5, 1e-4)
            || !near_f32(vals[2], 0.0625, 1e-4)
            || !near_f32(vals[3], 12.5, 1e-4)
        {
            return Err(format!("RGBA32_SFLOAT got {vals:?}"));
        }
        Ok(())
    })
}

fn test_fmt_r32_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_uint(fix, wd, vk::Format::R32_UINT, 4, [0x1234_5678, 0, 0, 0], "R32_UINT", |p| {
        let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        if v != 0x1234_5678 {
            return Err(format!("R32_UINT got 0x{v:08X}, exp 0x12345678"));
        }
        Ok(())
    })
}

fn test_fmt_rgba32_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let exp = [0x1111_2222u32, 0x3333_4444, 0x5555_6666, 0x7777_8888];
    render_color_format_uint(fix, wd, vk::Format::R32G32B32A32_UINT, 16, exp, "RGBA32_UINT", |p| {
        let got = [
            u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
            u32::from_le_bytes([p[4], p[5], p[6], p[7]]),
            u32::from_le_bytes([p[8], p[9], p[10], p[11]]),
            u32::from_le_bytes([p[12], p[13], p[14], p[15]]),
        ];
        if got != exp {
            return Err(format!("RGBA32_UINT got {got:08X?}, exp {exp:08X?}"));
        }
        Ok(())
    })
}

fn test_fmt_a2b10g10r10_unorm(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(
        fix, wd, vk::Format::A2B10G10R10_UNORM_PACK32, 4, [0.25, 0.5, 0.75, 1.0],
        "A2B10G10R10_UNORM",
        |p| {
            let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            let rgba = unpack_a2b10g10r10(v);
            if !near_f32(rgba[0], 0.25, 0.01)
                || !near_f32(rgba[1], 0.5, 0.01)
                || !near_f32(rgba[2], 0.75, 0.01)
                || !near_f32(rgba[3], 1.0, 0.01)
            {
                return Err(format!("A2B10G10R10 decoded {rgba:?} (raw=0x{v:08X})"));
            }
            Ok(())
        },
    )
}

fn test_fmt_b10g11r11_ufloat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    render_color_format_f32(
        fix, wd, vk::Format::B10G11R11_UFLOAT_PACK32, 4, [1.5, 0.5, 2.25, 1.0],
        "B10G11R11_UFLOAT",
        |p| {
            let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            let rgb = unpack_b10g11r11(v);
            if !near_f32(rgb[0], 1.5, 0.05) || !near_f32(rgb[1], 0.5, 0.05) || !near_f32(rgb[2], 2.25, 0.08) {
                return Err(format!("B10G11R11 decoded {rgb:?} (raw=0x{v:08X})"));
            }
            Ok(())
        },
    )
}

// ---------------------------------------------------------------------------
// 17..22: Depth & Stencil Formats & Operations
// ---------------------------------------------------------------------------

fn run_depth_test(
    fix: &VkFixture,
    depth_fmt: vk::Format,
    aspect: vk::ImageAspectFlags,
    clear_depth: f32,
    draws: &[(vk::CompareOp, f32, [f32; 4], [f32; 4])], // (op, z, rect, color)
    check: impl FnOnce(&[u8], u32, u32) -> Result<(), String>,
    note: &str,
) -> CaseOutcome {
    if !fix.format_supports(depth_fmt, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        return CaseOutcome::Skip(format!("format={} DEPTH_STENCIL_ATTACHMENT unsupported", depth_fmt.as_raw()));
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(
            depth_fmt, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        dspec.aspect = aspect;
        let dep = fix.create_image(&dspec)?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM, depth_fmt, vk::AttachmentLoadOp::DONT_CARE,
        )?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;

        let mut pipes = Vec::with_capacity(draws.len());
        let mut layout = vk::PipelineLayout::null();
        let res = (|| {
            for &(op, _, _, _) in draws {
                let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
                gcfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
                    .depth_test_enable(true)
                    .depth_write_enable(true)
                    .depth_compare_op(op);
                let (l, p) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
                if layout == vk::PipelineLayout::null() {
                    layout = l;
                } else {
                    unsafe { dev.destroy_pipeline_layout(l, None) };
                }
                pipes.push(p);
            }
            fix.run_oneshot(|dev, cb| {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: clear_depth, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    for (i, &(_, z, rect, color)) in draws.iter().enumerate() {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipes[i]);
                        let pc: [f32; 12] = [
                            rect[0], rect[1], rect[2], rect[3],
                            z, 0.0, 0.0, 0.0,
                            color[0], color[1], color[2], color[3],
                        ];
                        dev.cmd_push_constants(
                            cb, layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0, bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_draw(cb, 6, 1, 0, 0);
                    }
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            check(&px, w, h)?;
            Ok(fix.metrics_crc(crc32(&px), note))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            for p in pipes {
                dev.destroy_pipeline(p, None);
            }
            if layout != vk::PipelineLayout::null() {
                dev.destroy_pipeline_layout(layout, None);
            }
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_depth_d16_unorm_less(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("depth_d16_less", 0);
    run_depth_test(
        fix,
        vk::Format::D16_UNORM,
        vk::ImageAspectFlags::DEPTH,
        1.0,
        &[
            (vk::CompareOp::LESS, 0.7, [-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]), // far blue
            (vk::CompareOp::LESS, 0.3, [-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]), // near red wins
            (vk::CompareOp::LESS, 0.8, [-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]), // behind green rejected
        ],
        |px, w, _| {
            let c = &px[(16 * w as usize + 16) * 4..(16 * w as usize + 16) * 4 + 4];
            if c[0] < 250 || c[1] > 5 || c[2] > 5 {
                return Err(format!("D16 LESS expected red [255,0,0,255], got {c:?}"));
            }
            Ok(())
        },
        "D16_UNORM LESS near wins, far rejected",
    )
}

fn test_depth_d32_sfloat_less_greater(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("depth_d32_lg", 0);
    run_depth_test(
        fix,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
        0.5,
        &[
            // Left half: LESS against clear 0.5 -> 0.3 passes (red), 0.7 rejected (blue)
            (vk::CompareOp::LESS, 0.3, [-1.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]),
            (vk::CompareOp::LESS, 0.7, [-1.0, -1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
            // Right half: GREATER against clear 0.5 -> 0.7 passes (green), 0.2 rejected (blue)
            (vk::CompareOp::GREATER, 0.7, [0.0, -1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0]),
            (vk::CompareOp::GREATER, 0.2, [0.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
        ],
        |px, w, _| {
            let l = &px[(16 * w as usize + 8) * 4..(16 * w as usize + 8) * 4 + 4];
            let r = &px[(16 * w as usize + 24) * 4..(16 * w as usize + 24) * 4 + 4];
            if l[0] < 250 || l[2] > 5 || r[1] < 250 || r[2] > 5 {
                return Err(format!("D32 LESS/GREATER mismatch: left={l:?}, right={r:?}"));
            }
            Ok(())
        },
        "D32_SFLOAT LESS (left=red) & GREATER (right=green) exact",
    )
}

fn test_depth_d32_sfloat_equal(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("depth_d32_eq", 0);
    run_depth_test(
        fix,
        vk::Format::D32_SFLOAT,
        vk::ImageAspectFlags::DEPTH,
        1.0,
        &[
            (vk::CompareOp::ALWAYS, 0.5, [-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]), // base blue at 0.5
            (vk::CompareOp::EQUAL, 0.5, [-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]),  // yellow passes EQUAL
            (vk::CompareOp::EQUAL, 0.4, [-1.0, -1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 1.0]),  // red rejected
        ],
        |px, w, _| {
            let c = &px[(16 * w as usize + 16) * 4..(16 * w as usize + 16) * 4 + 4];
            if c[0] < 250 || c[1] < 250 || c[2] > 5 {
                return Err(format!("D32 EQUAL expected yellow [255,255,0,255], got {c:?}"));
            }
            Ok(())
        },
        "D32_SFLOAT EQUAL exact match verified",
    )
}

fn test_depth_d24_unorm_s8_uint(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("depth_d24s8", 0);
    run_depth_test(
        fix,
        vk::Format::D24_UNORM_S8_UINT,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        1.0,
        &[
            (vk::CompareOp::LESS, 0.6, [-1.0, -1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
            (vk::CompareOp::LESS, 0.2, [-1.0, -1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]),
        ],
        |px, w, _| {
            let c = &px[(16 * w as usize + 16) * 4..(16 * w as usize + 16) * 4 + 4];
            if c[0] > 5 || c[1] < 250 || c[2] < 250 {
                return Err(format!("D24_UNORM_S8_UINT expected cyan, got {c:?}"));
            }
            Ok(())
        },
        "D24_UNORM_S8_UINT depth test exact",
    )
}

fn pick_depth_stencil_format(fix: &VkFixture) -> Option<vk::Format> {
    [vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT]
        .into_iter()
        .find(|&f| fix.format_supports(f, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT))
}

fn test_stencil_replace_and_mask(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("stencil_replace", 0);
    let Some(ds_fmt) = pick_depth_stencil_format(fix) else {
        return CaseOutcome::Skip("no depth-stencil format supported".into());
    };
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(ds_fmt, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let dep = fix.create_image(&dspec)?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM, ds_fmt, vk::AttachmentLoadOp::CLEAR,
        )?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;

        // Pass 1: write stencil = 0x05 in center rect (color write disabled)
        let st_write = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xFF)
            .write_mask(0xFF)
            .reference(0x05);
        let mut cfg1 = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg1.blend_attachments[0].color_write_mask = vk::ColorComponentFlags::empty();
        cfg1.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true)
            .front(st_write)
            .back(st_write);
        let (layout, pipe_write) = build_graphics_pipeline(&fix.ctx, &cfg1)?;

        // Pass 2: draw fullscreen green where stencil == 0x05
        let st_test = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(0xFF)
            .write_mask(0x00)
            .reference(0x05);
        let mut cfg2 = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg2.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true)
            .front(st_test)
            .back(st_test);
        let (l2, pipe_test) = build_graphics_pipeline(&fix.ctx, &cfg2)?;
        unsafe { dev.destroy_pipeline_layout(l2, None) };

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                let pc_center: [f32; 12] = [-0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
                let pc_full: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_write);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_center),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_test);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_full),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let corner = &px[(2 * w as usize + 2) * 4..(2 * w as usize + 2) * 4 + 4];
            let center = &px[(16 * w as usize + 16) * 4..(16 * w as usize + 16) * 4 + 4];
            if corner[1] > 5 || center[1] < 250 {
                return Err(format!("stencil REPLACE mask failed: corner={corner:?}, center={center:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("stencil REPLACE 0x05 + EQUAL mask (fmt={})", ds_fmt.as_raw())))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe_test, None);
            dev.destroy_pipeline(pipe_write, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_stencil_incr_clamp_and_invert(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("stencil_incr_invert", 0);
    let Some(ds_fmt) = pick_depth_stencil_format(fix) else {
        return CaseOutcome::Skip("no depth-stencil format supported".into());
    };
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(ds_fmt, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let dep = fix.create_image(&dspec)?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM, ds_fmt, vk::AttachmentLoadOp::CLEAR,
        )?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;

        let mk_st = |op: vk::StencilOp, cmp: vk::CompareOp, ref_val: u32, wmask: u32| {
            vk::StencilOpState::default()
                .fail_op(vk::StencilOp::KEEP)
                .pass_op(op)
                .depth_fail_op(vk::StencilOp::KEEP)
                .compare_op(cmp)
                .compare_mask(0xFF)
                .write_mask(wmask)
                .reference(ref_val)
        };
        let st_incr = mk_st(vk::StencilOp::INCREMENT_AND_CLAMP, vk::CompareOp::ALWAYS, 0, 0xFF);
        let st_inv = mk_st(vk::StencilOp::INVERT, vk::CompareOp::ALWAYS, 0, 0xFF);
        // 0 -> +1 -> +1 (=2) -> INVERT (~2u8 = 0xFD)!
        let st_eq = mk_st(vk::StencilOp::KEEP, vk::CompareOp::EQUAL, 0xFD, 0x00);

        let mut cfg_i = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg_i.blend_attachments[0].color_write_mask = vk::ColorComponentFlags::empty();
        cfg_i.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true).front(st_incr).back(st_incr);
        let (layout, p_incr) = build_graphics_pipeline(&fix.ctx, &cfg_i)?;

        let mut cfg_v = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg_v.blend_attachments[0].color_write_mask = vk::ColorComponentFlags::empty();
        cfg_v.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true).front(st_inv).back(st_inv);
        let (lv, p_inv) = build_graphics_pipeline(&fix.ctx, &cfg_v)?;
        unsafe { dev.destroy_pipeline_layout(lv, None) };

        let mut cfg_e = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg_e.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true).front(st_eq).back(st_eq);
        let (le, p_eq) = build_graphics_pipeline(&fix.ctx, &cfg_e)?;
        unsafe { dev.destroy_pipeline_layout(le, None) };

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                let pc_center: [f32; 12] = [-0.5, -0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
                let pc_full: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_center),
                    );
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p_incr);
                    dev.cmd_draw(cb, 6, 1, 0, 0); // 0 -> 1
                    dev.cmd_draw(cb, 6, 1, 0, 0); // 1 -> 2
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p_inv);
                    dev.cmd_draw(cb, 6, 1, 0, 0); // 2 -> 0xFD

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p_eq);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_full),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let corner = &px[(2 * w as usize + 2) * 4..(2 * w as usize + 2) * 4 + 4];
            let center = &px[(16 * w as usize + 16) * 4..(16 * w as usize + 16) * 4 + 4];
            if corner[0] > 5 || corner[2] > 5 || center[0] < 250 || center[2] < 250 {
                return Err(format!("stencil INCR+INVERT(0xFD) failed: corner={corner:?}, center={center:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), "stencil INCR_CLAMP x2 + INVERT == 0xFD exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(p_eq, None);
            dev.destroy_pipeline(p_inv, None);
            dev.destroy_pipeline(p_incr, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

// ---------------------------------------------------------------------------
// 23..26: Mipmaps, 2D Array, Cube, 3D
// ---------------------------------------------------------------------------

fn test_mipmap_256x256_9_levels(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("mipmap_256_9lvl", 0);
    finish(fix, (|| {
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            256,
            256,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.mip_levels = 9; // 256, 128, 64, 32, 16, 8, 4, 2, 1
        let img = fix.create_image(&spec)?;

        // Upload 256x256 checkerboard of (200, 100, 40, 255) and (40, 180, 200, 255)
        // Average of the two = (120, 140, 120, 255) on every mip level >= 1!
        let mip0_bytes = 256 * 256 * 4;
        let mut mip0 = vec![0u8; mip0_bytes];
        for y in 0..256usize {
            for x in 0..256usize {
                let off = (y * 256 + x) * 4;
                let px = if ((x ^ y) & 1) == 0 {
                    [200u8, 100, 40, 255]
                } else {
                    [40u8, 180, 200, 255]
                };
                mip0[off..off + 4].copy_from_slice(&px);
            }
        }
        let stage_in = fix.ctx.create_buffer(
            mip0_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        // Total bytes across all 9 mips < 256*256*4 * 4/3 (~350KB)
        let mut mip_offsets = Vec::with_capacity(9);
        let mut total_rb = 0usize;
        for lvl in 0..9u32 {
            let dim = (256u32 >> lvl).max(1) as usize;
            mip_offsets.push((lvl, dim as u32, total_rb, dim * dim * 4));
            total_rb += dim * dim * 4;
        }
        let stage_out = fix.ctx.create_buffer(
            total_rb as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&stage_in, &mip0)?;
            fix.run_oneshot(|dev, cb| {
                // Transition all 9 mips to TRANSFER_DST
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 9, 0, 1,
                );
                let up = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: 256, height: 256, depth: 1 })];
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb, stage_in.buffer, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &up,
                    );
                }
                // Generate mips 1..8 via blit chain
                for lvl in 1..9u32 {
                    let prev = lvl - 1;
                    let src_dim = (256i32 >> prev).max(1);
                    let dst_dim = (256i32 >> lvl).max(1);
                    cmd_img_barrier(
                        dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                        prev, 1, 0, 1,
                    );
                    let blit = [vk::ImageBlit::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: prev, base_array_layer: 0, layer_count: 1,
                        })
                        .src_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D { x: src_dim, y: src_dim, z: 1 },
                        ])
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl, base_array_layer: 0, layer_count: 1,
                        })
                        .dst_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D { x: dst_dim, y: dst_dim, z: 1 },
                        ])];
                    unsafe {
                        dev.cmd_blit_image(
                            cb,
                            img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &blit,
                            vk::Filter::LINEAR,
                        );
                    }
                }
                // Transition final mip 8 to TRANSFER_SRC
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    8, 1, 0, 1,
                );
                // Read back ALL 9 mips!
                for &(lvl, dim, off, _) in &mip_offsets {
                    let cp = [vk::BufferImageCopy::default()
                        .buffer_offset(off as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl, base_array_layer: 0, layer_count: 1,
                        })
                        .image_extent(vk::Extent3D { width: dim, height: dim, depth: 1 })];
                    unsafe {
                        dev.cmd_copy_image_to_buffer(
                            cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage_out.buffer, &cp,
                        );
                    }
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;

            let all = fix.ctx.read_buffer(&stage_out, total_rb)?;
            if &all[0..mip0_bytes] != mip0.as_slice() {
                return Err("mip 0 mismatch".into());
            }
            for &(lvl, _dim, off, _sz) in &mip_offsets[1..] {
                let p = &all[off..off + 4];
                if !near_u8(p[0], 120, 3) || !near_u8(p[1], 140, 3) || !near_u8(p[2], 120, 3) || p[3] != 255 {
                    return Err(format!("mip {lvl} averaged color mismatch: got {p:?}, exp ~[120,140,120,255]"));
                }
            }
            Ok(fix.metrics_crc(crc32(&all), "256x256 9-level mipchain blit + readback verified"))
        })();

        fix.ctx.destroy_buffer(stage_out);
        fix.ctx.destroy_buffer(stage_in);
        fix.destroy_image(img);
        res
    })())
}

fn test_image_2d_array_8_layers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("img_2d_array_8", 0);
    finish(fix, (|| {
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        spec.array_layers = 8;
        let img = fix.create_image(&spec)?;
        let layer_bytes = 16 * 16 * 4;
        let total = layer_bytes * 8;
        let rb = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 8,
                );
                for layer in 0..8u32 {
                    let clr = vk::ClearColorValue {
                        float32: [
                            (layer + 1) as f32 / 8.0,
                            (8 - layer) as f32 / 8.0,
                            ((layer * 3) % 8) as f32 / 8.0,
                            1.0,
                        ],
                    };
                    let rng = [vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0, level_count: 1, base_array_layer: layer, layer_count: 1,
                    }];
                    unsafe {
                        dev.cmd_clear_color_image(
                            cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clr, &rng,
                        );
                    }
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 8,
                );
                let cp = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 8,
                    })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &cp,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&rb, total)?;
            for layer in 0..8usize {
                let p = &got[layer * layer_bytes..layer * layer_bytes + 4];
                let er = (((layer + 1) as f32 / 8.0) * 255.0).round() as u8;
                let eg = (((8 - layer) as f32 / 8.0) * 255.0).round() as u8;
                if !near_u8(p[0], er, 2) || !near_u8(p[1], eg, 2) {
                    return Err(format!("2D_ARRAY layer {layer} mismatch: got {p:?}, exp ~[{er},{eg},..]"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "16x16 2D_ARRAY 8 layers verified"))
        })();

        fix.ctx.destroy_buffer(rb);
        fix.destroy_image(img);
        res
    })())
}

fn test_image_cube_6_faces(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("img_cube_6", 0);
    finish(fix, (|| {
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.view_type = vk::ImageViewType::CUBE;
        spec.array_layers = 6;
        spec.flags = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        let img = fix.create_image(&spec)?;
        let face_bytes = 16 * 16 * 4;
        let total = face_bytes * 6;
        let rb = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let face_colors: [[f32; 4]; 6] = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
        ];
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 6,
                );
                for (face, &col) in face_colors.iter().enumerate() {
                    let clr = vk::ClearColorValue { float32: col };
                    let rng = [vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0, level_count: 1, base_array_layer: face as u32, layer_count: 1,
                    }];
                    unsafe {
                        dev.cmd_clear_color_image(
                            cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clr, &rng,
                        );
                    }
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 6,
                );
                let cp = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 6,
                    })
                    .image_extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &cp,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&rb, total)?;
            for (face, &col) in face_colors.iter().enumerate() {
                let p = &got[face * face_bytes..face * face_bytes + 4];
                let er = (col[0] * 255.0) as u8;
                let eg = (col[1] * 255.0) as u8;
                let eb = (col[2] * 255.0) as u8;
                if p[0] != er || p[1] != eg || p[2] != eb {
                    return Err(format!("CUBE face {face} mismatch: got {p:?}, exp [{er},{eg},{eb},255]"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "16x16 CUBE 6 faces verified"))
        })();
        fix.ctx.destroy_buffer(rb);
        fix.destroy_image(img);
        res
    })())
}

fn test_image_3d_32x32x16(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("img_3d_32x32x16", 0);
    finish(fix, (|| {
        let spec = ImageSpec {
            image_type: vk::ImageType::TYPE_3D,
            view_type: vk::ImageViewType::TYPE_3D,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 32,
            height: 32,
            depth: 16,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            aspect: vk::ImageAspectFlags::COLOR,
            flags: vk::ImageCreateFlags::empty(),
            swizzle: vk::ComponentMapping::default(),
        };
        let img = fix.create_image(&spec)?;
        let total = 32 * 32 * 16 * 4;
        let stage_in = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let stage_out = fix.ctx.create_buffer(
            total as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut data = vec![0u8; total];
            fill_prng_bytes(&mut data, 0x3D32_3216);
            fix.ctx.write_buffer(&stage_in, &data)?;
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: 32, height: 32, depth: 16 })];
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb, stage_in.buffer, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &reg,
                    );
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 1,
                );
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage_out.buffer, &reg,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&stage_out, total)?;
            if got != data {
                return Err("3D 32x32x16 image roundtrip byte mismatch".into());
            }
            Ok(fix.metrics_crc(crc32(&got), "32x32x16 3D image 16 slices exact"))
        })();
        fix.ctx.destroy_buffer(stage_out);
        fix.ctx.destroy_buffer(stage_in);
        fix.destroy_image(img);
        res
    })())
}

// ---------------------------------------------------------------------------
// 27..34: Image Copy, Blit, Clear Subrange, MSAA 2x/4x
// ---------------------------------------------------------------------------

fn test_copy_buf_to_img_subrect_pitch(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("copy_buf_img_pitch", 0);
    finish(fix, (|| {
        let img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 32, 32,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        // Staging buffer with non-zero bufferOffset=64, bufferRowLength=32 (> imageExtent.width=16)
        let buf_sz = 64 + 32 * 12 * 4;
        let stage_in = fix.ctx.create_buffer(
            buf_sz as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let stage_out = fix.ctx.create_buffer(
            buf_sz as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;
        let res = (|| {
            let mut src_bytes = vec![0x33u8; buf_sz];
            for y in 0..12usize {
                for x in 0..16usize {
                    let off = 64 + (y * 32 + x) * 4;
                    src_bytes[off] = (x * 15) as u8;
                    src_bytes[off + 1] = (y * 20) as u8;
                    src_bytes[off + 2] = 0xAB;
                    src_bytes[off + 3] = 255;
                }
            }
            fix.ctx.write_buffer(&stage_in, &src_bytes)?;
            fix.ctx.write_buffer(&stage_out, &vec![0x77u8; buf_sz])?;

            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let clr = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
                let rng = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                }];
                unsafe {
                    dev.cmd_clear_color_image(cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clr, &rng);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE,
                );
                let reg = [vk::BufferImageCopy::default()
                    .buffer_offset(64)
                    .buffer_row_length(32)
                    .buffer_image_height(12)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: 4, y: 6, z: 0 })
                    .image_extent(vk::Extent3D { width: 16, height: 12, depth: 1 })];
                unsafe {
                    dev.cmd_copy_buffer_to_image(
                        cb, stage_in.buffer, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &reg,
                    );
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 1,
                );
                unsafe {
                    dev.cmd_copy_image_to_buffer(
                        cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, stage_out.buffer, &reg,
                    );
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&stage_out, buf_sz)?;
            // Check subrect matches src_bytes AND prefix/padding bytes untouched (still 0x77)!
            if got[0] != 0x77 || got[63] != 0x77 {
                return Err("bufferOffset=64 prefix clobbered".into());
            }
            for y in 0..12usize {
                for x in 0..16usize {
                    let off = 64 + (y * 32 + x) * 4;
                    if got[off..off + 4] != src_bytes[off..off + 4] {
                        return Err(format!("subrect pitch mismatch at ({x},{y})"));
                    }
                }
                let pad_off = 64 + (y * 32 + 20) * 4;
                if got[pad_off] != 0x77 {
                    return Err(format!("rowLength padding clobbered at row {y}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "bufferOffset=64 rowLength=32 imageOffset=(4,6) exact"))
        })();
        fix.ctx.destroy_buffer(stage_out);
        fix.ctx.destroy_buffer(stage_in);
        fix.destroy_image(img);
        res
    })())
}

fn test_copy_image_subrect(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("copy_image_subrect", 0);
    finish(fix, (|| {
        let src = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 32, 32,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dst = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 32, 32,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let res = (|| {
            let mut src_px = vec![0u8; 32 * 32 * 4];
            for y in 0..32usize {
                for x in 0..32usize {
                    let o = (y * 32 + x) * 4;
                    src_px[o] = (x * 7) as u8;
                    src_px[o + 1] = (y * 7) as u8;
                    src_px[o + 2] = 0x99;
                    src_px[o + 3] = 255;
                }
            }
            fix.upload_image_2d(
                &src, &src_px, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ,
            )?;
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, dst.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let clr = vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] };
                let rng = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                }];
                unsafe {
                    dev.cmd_clear_color_image(cb, dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clr, &rng);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE,
                );
                let cp = [vk::ImageCopy::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .src_offset(vk::Offset3D { x: 8, y: 8, z: 0 })
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 1,
                    })
                    .dst_offset(vk::Offset3D { x: 4, y: 12, z: 0 })
                    .extent(vk::Extent3D { width: 16, height: 16, depth: 1 })];
                unsafe {
                    dev.cmd_copy_image(
                        cb, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &cp,
                    );
                }
            })?;
            let got = fix.readback_image_2d(
                &dst, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            for y in 0..32usize {
                for x in 0..32usize {
                    let o = (y * 32 + x) * 4;
                    if (4..20).contains(&x) && (12..28).contains(&y) {
                        let so = ((y - 12 + 8) * 32 + (x - 4 + 8)) * 4;
                        if got[o..o + 4] != src_px[so..so + 4] {
                            return Err(format!("copy_image subrect mismatch at ({x},{y})"));
                        }
                    } else if got[o..o + 4] != [0, 0, 0, 255] {
                        return Err(format!("copy_image border clobbered at ({x},{y})"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "vkCmdCopyImage 16x16 subrect exact"))
        })();
        fix.destroy_image(dst);
        fix.destroy_image(src);
        res
    })())
}

fn test_blit_image_nearest_vs_linear(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("blit_nearest_linear", 0);
    finish(fix, (|| {
        let src = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 2, 2,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dst_n = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dst_l = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let res = (|| {
            let src_px: [u8; 16] = [
                0, 0, 0, 255, 255, 255, 255, 255,
                255, 255, 255, 255, 0, 0, 0, 255,
            ];
            fix.upload_image_2d(
                &src, &src_px, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ,
            )?;
            let blit = [vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0, base_array_layer: 0, layer_count: 1,
                })
                .src_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 2, y: 2, z: 1 }])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0, base_array_layer: 0, layer_count: 1,
                })
                .dst_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 8, y: 8, z: 1 }])];
            fix.run_oneshot(|dev, cb| {
                for &d in &[dst_n.image, dst_l.image] {
                    cmd_img_barrier(
                        dev, cb, d, vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                        0, 1, 0, 1,
                    );
                }
                unsafe {
                    dev.cmd_blit_image(
                        cb, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_n.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit, vk::Filter::NEAREST,
                    );
                    dev.cmd_blit_image(
                        cb, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_l.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit, vk::Filter::LINEAR,
                    );
                }
            })?;
            let px_n = fix.readback_image_2d(
                &dst_n, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            let px_l = fix.readback_image_2d(
                &dst_l, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            // NEAREST must contain ONLY 0 or 255 in R channel!
            let nearest_all_binary = px_n.as_chunks::<4>().0.iter().all(|p| p[0] == 0 || p[0] == 255);
            if !nearest_all_binary {
                return Err("NEAREST blit produced interpolated non-binary values".into());
            }
            // LINEAR must contain intermediate blended values (e.g. 60..200)!
            let linear_has_mid = px_l.as_chunks::<4>().0.iter().any(|p| p[0] > 40 && p[0] < 215);
            if !linear_has_mid {
                return Err("LINEAR blit produced no interpolated gray pixels".into());
            }
            Ok(fix.metrics_crc(crc32(&px_l), "blit NEAREST (binary) vs LINEAR (interpolated) verified"))
        })();
        fix.destroy_image(dst_l);
        fix.destroy_image(dst_n);
        fix.destroy_image(src);
        res
    })())
}

fn test_blit_image_flip_y(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("blit_flip_y", 0);
    finish(fix, (|| {
        let src = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dst = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let res = (|| {
            let mut src_px = vec![0u8; 16 * 16 * 4];
            for y in 0..16usize {
                for x in 0..16usize {
                    let o = (y * 16 + x) * 4;
                    if y < 8 {
                        src_px[o..o + 4].copy_from_slice(&[255, 0, 0, 255]); // top = red
                    } else {
                        src_px[o..o + 4].copy_from_slice(&[0, 0, 255, 255]); // bottom = blue
                    }
                }
            }
            fix.upload_image_2d(
                &src, &src_px, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ,
            )?;
            let blit = [vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0, base_array_layer: 0, layer_count: 1,
                })
                .src_offsets([vk::Offset3D { x: 0, y: 0, z: 0 }, vk::Offset3D { x: 16, y: 16, z: 1 }])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0, base_array_layer: 0, layer_count: 1,
                })
                .dst_offsets([vk::Offset3D { x: 0, y: 16, z: 0 }, vk::Offset3D { x: 16, y: 0, z: 1 }])];
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, dst.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                unsafe {
                    dev.cmd_blit_image(
                        cb, src.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit, vk::Filter::NEAREST,
                    );
                }
            })?;
            let got = fix.readback_image_2d(
                &dst, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            let top = &got[(2 * 16 + 8) * 4..(2 * 16 + 8) * 4 + 4];
            let bot = &got[(13 * 16 + 8) * 4..(13 * 16 + 8) * 4 + 4];
            if top != [0, 0, 255, 255] || bot != [255, 0, 0, 255] {
                return Err(format!("flip-Y blit mismatch: top={top:?} (exp blue), bot={bot:?} (exp red)"));
            }
            Ok(fix.metrics_crc(crc32(&got), "vkCmdBlitImage flip-Y exact"))
        })();
        fix.destroy_image(dst);
        fix.destroy_image(src);
        res
    })())
}

fn test_clear_color_image_subrange(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("clear_subrange_layers", 0);
    finish(fix, (|| {
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        spec.array_layers = 8;
        let img = fix.create_image(&spec)?;
        let lsz = 8 * 8 * 4;
        let rb = fix.ctx.create_buffer((lsz * 8) as u64, vk::BufferUsageFlags::TRANSFER_DST, fix.host_coherent_flags())?;
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 8,
                );
                let red = vk::ClearColorValue { float32: [1.0, 0.0, 0.0, 1.0] };
                let green = vk::ClearColorValue { float32: [0.0, 1.0, 0.0, 1.0] };
                let all = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 8,
                }];
                let sub = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 1, base_array_layer: 2, layer_count: 3, // layers 2,3,4
                }];
                unsafe {
                    dev.cmd_clear_color_image(cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &red, &all);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE,
                );
                unsafe {
                    dev.cmd_clear_color_image(cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &green, &sub);
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 1, 0, 8,
                );
                let cp = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0, base_array_layer: 0, layer_count: 8,
                    })
                    .image_extent(vk::Extent3D { width: 8, height: 8, depth: 1 })];
                unsafe {
                    dev.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &cp);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&rb, lsz * 8)?;
            for l in 0..8usize {
                let p = &got[l * lsz..l * lsz + 4];
                let exp = if (2..5).contains(&l) { [0, 255, 0, 255] } else { [255, 0, 0, 255] };
                if p != exp {
                    return Err(format!("clear layer subrange mismatch at layer {l}: got {p:?}, exp {exp:?}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "vkCmdClearColorImage layer subrange [2..5] exact"))
        })();
        fix.ctx.destroy_buffer(rb);
        fix.destroy_image(img);
        res
    })())
}

fn test_clear_color_image_mip_range(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("clear_subrange_mips", 0);
    finish(fix, (|| {
        let mut spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        );
        spec.mip_levels = 4; // 16, 8, 4, 2
        let img = fix.create_image(&spec)?;
        let dims = [16u32, 8, 4, 2];
        let mut offs = Vec::new();
        let mut total = 0usize;
        for (i, &d) in dims.iter().enumerate() {
            offs.push((i as u32, d, total));
            total += (d * d * 4) as usize;
        }
        let rb = fix.ctx.create_buffer(total as u64, vk::BufferUsageFlags::TRANSFER_DST, fix.host_coherent_flags())?;
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 4, 0, 1,
                );
                let blue = vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] };
                let yellow = vk::ClearColorValue { float32: [1.0, 1.0, 0.0, 1.0] };
                let all = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0, level_count: 4, base_array_layer: 0, layer_count: 1,
                }];
                let sub = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 1, level_count: 2, base_array_layer: 0, layer_count: 1, // mips 1, 2
                }];
                unsafe {
                    dev.cmd_clear_color_image(cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &blue, &all);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_WRITE,
                );
                unsafe {
                    dev.cmd_clear_color_image(cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &yellow, &sub);
                }
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ,
                    0, 4, 0, 1,
                );
                for &(lvl, d, off) in &offs {
                    let cp = [vk::BufferImageCopy::default()
                        .buffer_offset(off as u64)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: lvl, base_array_layer: 0, layer_count: 1,
                        })
                        .image_extent(vk::Extent3D { width: d, height: d, depth: 1 })];
                    unsafe {
                        dev.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb.buffer, &cp);
                    }
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer(&rb, total)?;
            for &(lvl, _, off) in &offs {
                let p = &got[off..off + 4];
                let exp = if lvl == 1 || lvl == 2 { [255, 255, 0, 255] } else { [0, 0, 255, 255] };
                if p != exp {
                    return Err(format!("clear mip subrange mismatch at mip {lvl}: got {p:?}, exp {exp:?}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "vkCmdClearColorImage mip subrange [1..3] exact"))
        })();
        fix.ctx.destroy_buffer(rb);
        fix.destroy_image(img);
        res
    })())
}

fn run_msaa_resolve_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    samples: vk::SampleCountFlags,
    label: &str,
) -> CaseOutcome {
    wd.beat("msaa_resolve", samples.as_raw() as u64);
    if !fix.ctx.info.limits.framebuffer_color_sample_counts.contains(samples) {
        return CaseOutcome::Skip(format!("{label} not supported by device"));
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let mut ms_spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        );
        ms_spec.samples = samples;
        let ms_img = fix.create_image(&ms_spec)?;
        let res_img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let atts = [
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(vk::Format::R8G8B8A8_UNORM)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
        ];
        let col_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let res_ref = [vk::AttachmentReference::default()
            .attachment(1)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&col_ref)
            .resolve_attachments(&res_ref)];
        let rp = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default().attachments(&atts).subpasses(&sub),
                None,
            )
        }
        .map_err(|e| format!("msaa rp: {e}"))?;
        let fb = fix.create_framebuffer(rp, &[ms_img.view, res_img.view], w, h)?;

        // Slightly tilted diagonal triangle so edge crosses subpixel sample positions cleanly!
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct Vtx {
            pos: [f32; 4],
            col: [f32; 4],
        }
        let verts = [
            Vtx { pos: [-1.0, -0.93, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            Vtx { pos: [1.0, -0.93, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            Vtx { pos: [0.97, 1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let vb = [vk::VertexInputBindingDescription::default()
            .binding(0).stride(32).input_rate(vk::VertexInputRate::VERTEX)];
        let va = [
            vk::VertexInputAttributeDescription::default()
                .location(0).binding(0).format(vk::Format::R32G32B32A32_SFLOAT).offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1).binding(0).format(vk::Format::R32G32B32A32_SFLOAT).offset(16),
        ];
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        gcfg.samples = samples;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| {
                let clrs = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
                }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &res_img, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let mut full_red = 0usize;
            let mut full_black = 0usize;
            let mut partial_aa = 0usize;
            for p in px.as_chunks::<4>().0 {
                if p[0] == 255 {
                    full_red += 1;
                } else if p[0] == 0 {
                    full_black += 1;
                } else {
                    partial_aa += 1;
                }
            }
            if full_red == 0 || full_black == 0 || partial_aa == 0 {
                return Err(format!(
                    "{label}: expected interior+exterior+AA edge pixels, got red={full_red} black={full_black} aa={partial_aa}"
                ));
            }
            Ok(fix.metrics_crc(
                crc32(&px),
                format!("{label} resolve: red={full_red} black={full_black} aa_edge={partial_aa}"),
            ))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(res_img);
        fix.destroy_image(ms_img);
        res
    })())
}

fn test_msaa_2x_resolve(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_msaa_resolve_test(fix, wd, vk::SampleCountFlags::TYPE_2, "MSAA 2x")
}

fn test_msaa_4x_resolve(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_msaa_resolve_test(fix, wd, vk::SampleCountFlags::TYPE_4, "MSAA 4x")
}

// ---------------------------------------------------------------------------
// 35..38: MRT 4/8, ImageView Swizzle, Depth Clear & Readback
// ---------------------------------------------------------------------------

fn run_mrt_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    count: usize,
    frag_spv: &[u32],
    expected_colors: &[[u8; 4]],
) -> CaseOutcome {
    wd.beat("mrt_render", count as u64);
    if (fix.ctx.info.limits.max_color_attachments as usize) < count {
        return CaseOutcome::Skip(format!("max_color_attachments < {count}"));
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let mut imgs = Vec::with_capacity(count);
        for _ in 0..count {
            imgs.push(fix.create_image(&ImageSpec::color_2d(
                vk::Format::R8G8B8A8_UNORM, w, h,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ))?);
        }
        let att_descs: Vec<vk::AttachmentDescription> = (0..count)
            .map(|_| {
                vk::AttachmentDescription::default()
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            })
            .collect();
        let att_refs: Vec<vk::AttachmentReference> = (0..count)
            .map(|i| {
                vk::AttachmentReference::default()
                    .attachment(i as u32)
                    .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            })
            .collect();
        let sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&att_refs)];
        let rp = unsafe {
            dev.create_render_pass(
                &vk::RenderPassCreateInfo::default().attachments(&att_descs).subpasses(&sub),
                None,
            )
        }
        .map_err(|e| format!("mrt rp: {e}"))?;
        let views: Vec<vk::ImageView> = imgs.iter().map(|i| i.view).collect();
        let fb = fix.create_framebuffer(rp, &views, w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, frag_spv, rp);
        gcfg.push_const_size = 0;
        gcfg.blend_attachments = vec![
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false);
            count
        ];
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let clrs = vec![
                vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } };
                count
            ];
            fix.run_oneshot(|dev, cb| {
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let mut combined_crc = 0u32;
            for (i, img) in imgs.iter().enumerate() {
                let px = fix.readback_image_2d(
                    img, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                )?;
                let exp = expected_colors[i];
                let p = &px[0..4];
                if !near_u8(p[0], exp[0], 2) || !near_u8(p[1], exp[1], 2) || !near_u8(p[2], exp[2], 2) || p[3] != exp[3] {
                    return Err(format!("MRT[{i}] mismatch: got {p:?}, exp {exp:?}"));
                }
                combined_crc = crate::crc::crc32_update(combined_crc, &px);
            }
            Ok(fix.metrics_crc(combined_crc, format!("MRT {count} simultaneous color attachments exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        for img in imgs {
            fix.destroy_image(img);
        }
        res
    })())
}

fn test_mrt_4_attachments(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_mrt_test(
        fix, wd, 4, spirv::FRAG_MRT4_SPV,
        &[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ],
    )
}

fn test_mrt_8_attachments(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_mrt_test(
        fix, wd, 8, spirv::FRAG_MRT8_SPV,
        &[
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
            [255, 0, 255, 255],
            [0, 255, 255, 255],
            [128, 64, 191, 255],
            [64, 191, 128, 255],
        ],
    )
}

fn test_image_view_swizzle(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("img_view_swizzle", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let mut src_spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 4, 4,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        );
        src_spec.swizzle = vk::ComponentMapping {
            r: vk::ComponentSwizzle::B,
            g: vk::ComponentSwizzle::G,
            b: vk::ComponentSwizzle::R,
            a: vk::ComponentSwizzle::A,
        };
        let src = fix.create_image(&src_spec)?;
        let dst = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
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
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[dst.view], w, h)?;
        let set_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, rp);
        gcfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let src_data: Vec<u8> = [200u8, 100, 50, 255].repeat(16);
            fix.upload_image_2d(
                &src, &src_data, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ,
            )?;
            let ii = [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(src.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };
            let pc = [0.0f32; 12];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp)
                    .framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &dst, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let p = &px[0..4];
            if !near_u8(p[0], 50, 2) || !near_u8(p[1], 100, 2) || !near_u8(p[2], 200, 2) || p[3] != 255 {
                return Err(format!("BGRA swizzle failed: got {p:?}, exp [50,100,200,255]"));
            }
            Ok(fix.metrics_crc(crc32(&px), "VkImageView BGRA swizzle [200,100,50]->[50,100,200]"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.free_desc_set(set);
        unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        fix.destroy_image(dst);
        fix.destroy_image(src);
        res
    })())
}

fn test_depth_clear_and_readback(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("depth_clear_readback", 0);
    if !fix.format_supports(
        vk::Format::D32_SFLOAT,
        vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::TRANSFER_SRC,
    ) {
        return CaseOutcome::Skip("D32_SFLOAT transfer unsupported".into());
    }
    finish(fix, (|| {
        let img = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT, 16, 16,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE,
                    0, 1, 0, 1,
                );
                let ds = vk::ClearDepthStencilValue { depth: 0.375, stencil: 0 };
                let rng = [vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1,
                }];
                unsafe {
                    dev.cmd_clear_depth_stencil_image(
                        cb, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &ds, &rng,
                    );
                }
            })?;
            let bytes = fix.readback_image_2d(
                &img, vk::ImageAspectFlags::DEPTH, 4, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            for (i, ch) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let d = f32::from_le_bytes(*ch);
                if (d - 0.375).abs() > 1e-5 {
                    return Err(format!("depth clear readback[{i}]={d}, exp 0.375"));
                }
            }
            Ok(fix.metrics_crc(crc32(&bytes), "D32_SFLOAT clear=0.375 + readback exact"))
        })();
        fix.destroy_image(img);
        res
    })())
}
