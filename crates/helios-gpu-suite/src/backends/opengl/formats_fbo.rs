//! OpenGL 4.6 texture/FBO formats, MRT, mipmaps, 3D/array/cubemap, MSAA, blit,
//! copy, and memory/buffer size matrix tests (`gl_fmt_*`, `gl_mem_*` — 44 tests).

#![cfg(any(windows, target_os = "linux"))]

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, verify_f32_approx, verify_rgba8_solid, verify_u32_slice_eq};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::ffi::c_void;
use std::ptr;

pub type FixtureTestFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;

pub const TESTS: &[(&str, FixtureTestFn)] = &[
    // 15 internal formats
    ("gl_fmt_r8", test_fmt_r8),
    ("gl_fmt_rg8", test_fmt_rg8),
    ("gl_fmt_rgba8", test_fmt_rgba8),
    ("gl_fmt_srgb8_alpha8", test_fmt_srgb8_alpha8),
    ("gl_fmt_r16f", test_fmt_r16f),
    ("gl_fmt_rg16f", test_fmt_rg16f),
    ("gl_fmt_rgba16f", test_fmt_rgba16f),
    ("gl_fmt_r32f", test_fmt_r32f),
    ("gl_fmt_rgba32f", test_fmt_rgba32f),
    ("gl_fmt_r32ui", test_fmt_r32ui),
    ("gl_fmt_rgba32ui", test_fmt_rgba32ui),
    ("gl_fmt_rgb10_a2", test_fmt_rgb10_a2),
    ("gl_fmt_r11f_g11f_b10f", test_fmt_r11f_g11f_b10f),
    ("gl_fmt_depth24_stencil8", test_fmt_depth24_stencil8),
    ("gl_fmt_depth_component32f", test_fmt_depth_component32f),
    // MRT
    ("gl_fmt_mrt_2_attachments", test_fmt_mrt_2),
    ("gl_fmt_mrt_4_attachments", test_fmt_mrt_4),
    ("gl_fmt_mrt_8_attachments", test_fmt_mrt_8),
    // Mipmap, 2D Array, Cubemap, 3D
    ("gl_fmt_mipmap_9_levels", test_fmt_mipmap_9_levels),
    ("gl_fmt_tex_2d_array_6_layers", test_fmt_tex_2d_array_6_layers),
    ("gl_fmt_tex_cubemap_6_faces", test_fmt_tex_cubemap_6_faces),
    ("gl_fmt_tex_3d_16x16x16", test_fmt_tex_3d_16x16x16),
    ("gl_fmt_tex_3d_trilinear_interp", test_fmt_tex_3d_trilinear_interp),
    // MSAA
    ("gl_fmt_msaa_2x_resolve", test_fmt_msaa_2x_resolve),
    ("gl_fmt_msaa_4x_resolve", test_fmt_msaa_4x_resolve),
    ("gl_fmt_msaa_4x_depth", test_fmt_msaa_4x_depth),
    // Copy & Blit & ClearTex
    ("gl_fmt_copy_image_sub_data_full", test_fmt_copy_image_sub_data_full),
    ("gl_fmt_copy_image_sub_data_subrect", test_fmt_copy_image_sub_data_subrect),
    ("gl_fmt_blit_flip_y", test_fmt_blit_flip_y),
    ("gl_fmt_blit_nearest_vs_linear", test_fmt_blit_nearest_vs_linear),
    ("gl_fmt_blit_subrect", test_fmt_blit_subrect),
    ("gl_fmt_clear_tex_image", test_fmt_clear_tex_image),
    // Buffer size matrix + clear buffer + pixel store
    ("gl_mem_buf_16b", test_mem_buf_16b),
    ("gl_mem_buf_256b", test_mem_buf_256b),
    ("gl_mem_buf_4kb", test_mem_buf_4kb),
    ("gl_mem_buf_64kb", test_mem_buf_64kb),
    ("gl_mem_buf_1mb", test_mem_buf_1mb),
    ("gl_mem_buf_8mb", test_mem_buf_8mb),
    ("gl_mem_buf_32mb", test_mem_buf_32mb),
    ("gl_mem_clear_buffer_data", test_mem_clear_buffer_data),
    ("gl_mem_clear_buffer_sub_data", test_mem_clear_buffer_sub_data),
    ("gl_mem_buffer_subdata_16_offsets", test_mem_buffer_subdata_16_offsets),
    ("gl_mem_tex_upload_unpack_row_length", test_mem_tex_upload_unpack_row_length),
    ("gl_mem_fbo_readback_pack_alignment", test_mem_fbo_readback_pack_alignment),
];

// ---------------------------------------------------------------------------
// 15 Internal Format Render/Clear + Readback Tests
// ---------------------------------------------------------------------------

fn test_fmt_r8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r8", 0);
        let (fbo, tex) = fx.create_fbo_format(32, 32, GL_R8, GL_RED, GL_UNSIGNED_BYTE)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(128.0 / 255.0, 0.0, 0.0, 1.0, 0.0);
        let mut buf = vec![0u8; 32 * 32];
        unsafe {
            (fx.wgl().gl_finish)();
            (fx.wgl().gl_read_pixels)(0, 0, 32, 32, GL_RED, GL_UNSIGNED_BYTE, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        for (i, &v) in buf.iter().enumerate() {
            if v.abs_diff(128) > 1 {
                return Err(format!("R8 mismatch at {i}: got {v}, expected 128"));
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&buf)), notes: "GL_R8=128".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_r8", res)
}

fn test_fmt_rg8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rg8", 0);
        let (fbo, tex) = fx.create_fbo_format(32, 32, GL_RG8, GL_RG, GL_UNSIGNED_BYTE)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(64.0 / 255.0, 192.0 / 255.0, 0.0, 1.0, 0.0);
        let mut buf = vec![0u8; 32 * 32 * 2];
        unsafe {
            (fx.wgl().gl_finish)();
            (fx.wgl().gl_read_pixels)(0, 0, 32, 32, GL_RG, GL_UNSIGNED_BYTE, buf.as_mut_ptr() as *mut c_void);
        }
        fx.delete_fbo_tex(fbo, tex);
        for (i, px) in buf.as_chunks::<2>().0.iter().enumerate() {
            if px[0].abs_diff(64) > 1 || px[1].abs_diff(192) > 1 {
                return Err(format!("RG8 mismatch at {i}: got {px:?}, expected [64,192]"));
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&buf)), notes: "GL_RG8=[64,192]".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rg8", res)
}

fn test_fmt_rgba8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba8", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(51.0 / 255.0, 102.0 / 255.0, 153.0 / 255.0, 204.0 / 255.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [51, 102, 153, 204], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_RGBA8=[51,102,153,204]".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rgba8", res)
}

fn test_fmt_srgb8_alpha8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_srgb8_alpha8", 0);
        let (fbo_srgb, tex_srgb) = fx.create_fbo_format(32, 32, GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE)?;
        let (fbo_lin, tex_lin) = match fx.create_fbo_format(32, 32, GL_RGBA16F, GL_RGBA, GL_FLOAT) {
            Ok(v) => v,
            Err(e) => {
                fx.delete_fbo_tex(fbo_srgb, tex_srgb);
                return Err(e);
            }
        };
        // Render linear 0.214 into sRGB FBO with GL_FRAMEBUFFER_SRGB -> encodes to ~0.50 (127/128)
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_srgb);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_enable)(GL_FRAMEBUFFER_SRGB);
        }
        fx.draw_solid_quad(0.214041, 0.050876, 0.522522, 0.75, 0.0);
        unsafe { (fx.wgl().gl_disable)(GL_FRAMEBUFFER_SRGB); }
        let encoded = fx.read_fbo_rgba8(fbo_srgb, 32, 32);

        // Sample sRGB texture (auto-decodes to linear) into RGBA16F FBO
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_lin);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_textured_quad(tex_srgb);
        let decoded = fx.read_fbo_f32(fbo_lin, 32, 32, GL_RGBA, 4);

        fx.delete_fbo_tex(fbo_srgb, tex_srgb);
        fx.delete_fbo_tex(fbo_lin, tex_lin);

        // sRGB(0.214041) ≈ 0.50 -> 127..128; sRGB(0.050876) ≈ 0.25 -> 64; sRGB(0.522522) ≈ 0.75 -> 191; alpha linear 0.75 -> 191
        let enc_crc = verify_rgba8_solid(&encoded, 32, 32, 32 * 4, [127, 64, 191, 191], 3)?;
        let expected_lin: Vec<f32> = [0.214041f32, 0.050876, 0.522522, 0.75].repeat(32 * 32);
        verify_f32_approx(&decoded, &expected_lin, 0.015)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(enc_crc),
            notes: format!("sRGB encode={:?} decode=({:.3},{:.3},{:.3})", &encoded[0..4], decoded[0], decoded[1], decoded[2]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_srgb8_alpha8", res)
}

struct FloatFmtSpec<'a> {
    label: &'a str,
    internal_fmt: GLint,
    format: GLenum,
    comps: usize,
    draw_rgba: [f32; 4],
    expected_comps: &'a [f32],
    eps: f32,
}

fn test_fmt_float_helper(
    fx: &GlFixture,
    wd: &WatchdogHandle,
    spec: FloatFmtSpec<'_>,
) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat(spec.label, 0);
        let (fbo, tex) = fx.create_fbo_format(32, 32, spec.internal_fmt, spec.format, GL_FLOAT)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(spec.draw_rgba[0], spec.draw_rgba[1], spec.draw_rgba[2], spec.draw_rgba[3], 0.0);
        let out = fx.read_fbo_f32(fbo, 32, 32, spec.format, spec.comps);
        fx.delete_fbo_tex(fbo, tex);
        let expected: Vec<f32> = spec.expected_comps.repeat(32 * 32);
        let crc = verify_f32_approx(&out, &expected, spec.eps)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("{} sample={:?}", spec.label, &out[..spec.comps]),
            ..Default::default()
        })
    })();
    finish_case(fx, spec.label, res)
}

fn test_fmt_r16f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_r16f",
        internal_fmt: GL_R16F,
        format: GL_RED,
        comps: 1,
        draw_rgba: [3.25, 0.0, 0.0, 1.0],
        expected_comps: &[3.25],
        eps: 0.01,
    })
}

fn test_fmt_rg16f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_rg16f",
        internal_fmt: GL_RG16F,
        format: GL_RG,
        comps: 2,
        draw_rgba: [-1.5, 4.75, 0.0, 1.0],
        expected_comps: &[-1.5, 4.75],
        eps: 0.01,
    })
}

fn test_fmt_rgba16f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_rgba16f",
        internal_fmt: GL_RGBA16F,
        format: GL_RGBA,
        comps: 4,
        draw_rgba: [2.5, -0.75, 10.0, 0.5],
        expected_comps: &[2.5, -0.75, 10.0, 0.5],
        eps: 0.02,
    })
}

fn test_fmt_r32f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_r32f",
        internal_fmt: GL_R32F,
        format: GL_RED,
        comps: 1,
        draw_rgba: [123.45678, 0.0, 0.0, 1.0],
        expected_comps: &[123.45678],
        eps: 1e-4,
    })
}

fn test_fmt_rgba32f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_rgba32f",
        internal_fmt: GL_RGBA32F,
        format: GL_RGBA,
        comps: 4,
        draw_rgba: [1.25, -42.5, 999.125, 0.0625],
        expected_comps: &[1.25, -42.5, 999.125, 0.0625],
        eps: 1e-4,
    })
}

fn test_fmt_r32ui(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_r32ui", 0);
        const FS_UI: &str = r#"#version 330 core
out uint FragVal;
void main() { FragVal = 0x12345678u; }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_UI)?;
        let (fbo, tex) = match fx.create_fbo_format(32, 32, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT) {
            Ok(v) => v,
            Err(e) => { unsafe { (gl.delete_program)(prog); } return Err(e); }
        };
        let loc_z = fx.uniform_loc(prog, "uZ");
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            let zero = [0u32; 4];
            (gl.clear_bufferuiv)(GL_COLOR, 0, zero.as_ptr());
            (gl.use_program)(prog);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let out = fx.read_fbo_u32(fbo, 32, 32, GL_RED_INTEGER, 1);
        fx.delete_fbo_tex(fbo, tex);
        let expected = vec![0x1234_5678u32; 32 * 32];
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_R32UI=0x12345678".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_r32ui", res)
}

fn test_fmt_rgba32ui(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgba32ui", 0);
        const FS_UI: &str = r#"#version 330 core
out uvec4 FragVal;
void main() { FragVal = uvec4(11u, 222u, 3333u, 44444u); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_UI)?;
        let (fbo, tex) = match fx.create_fbo_format(32, 32, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT) {
            Ok(v) => v,
            Err(e) => { unsafe { (gl.delete_program)(prog); } return Err(e); }
        };
        let loc_z = fx.uniform_loc(prog, "uZ");
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            let zero = [0u32; 4];
            (gl.clear_bufferuiv)(GL_COLOR, 0, zero.as_ptr());
            (gl.use_program)(prog);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let out = fx.read_fbo_u32(fbo, 32, 32, GL_RGBA_INTEGER, 4);
        fx.delete_fbo_tex(fbo, tex);
        let expected: Vec<u32> = [11u32, 222, 3333, 44444].repeat(32 * 32);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_RGBA32UI=(11,222,3333,44444)".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rgba32ui", res)
}

fn test_fmt_rgb10_a2(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_rgb10_a2", 0);
        let (fbo, tex) = fx.create_fbo_format(32, 32, GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(0.25, 0.5, 0.75, 1.0, 0.0);
        let out = fx.read_fbo_f32(fbo, 32, 32, GL_RGBA, 4);
        fx.delete_fbo_tex(fbo, tex);
        let expected: Vec<f32> = [0.25f32, 0.5, 0.75, 1.0].repeat(32 * 32);
        let crc = verify_f32_approx(&out, &expected, 0.005)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: format!("GL_RGB10_A2={:?}", &out[0..4]), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_rgb10_a2", res)
}

fn test_fmt_r11f_g11f_b10f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_fmt_float_helper(fx, wd, FloatFmtSpec {
        label: "gl_fmt_r11f_g11f_b10f",
        internal_fmt: GL_R11F_G11F_B10F,
        format: GL_RGB,
        comps: 3,
        draw_rgba: [1.5, 2.25, 4.0, 1.0],
        expected_comps: &[1.5, 2.25, 4.0],
        eps: 0.05,
    })
}

fn test_fmt_depth24_stencil8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_d24s8", 0);
        let (fbo, color_tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut ds_rbo: GLuint = 0;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut ds_rbo);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, ds_rbo);
            (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8 as GLenum, 64, 64);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, ds_rbo);
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            unsafe { (gl.delete_renderbuffers)(1, &ds_rbo); }
            fx.delete_fbo_tex(fbo, color_tex);
            return Err(format!("D24S8 FBO incomplete: 0x{status:04X}"));
        }
        unsafe {
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear_stencil)(0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

            // Left half: write depth z=-0.4 (win 0.3) and stencil=5, color RED
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);
            (fx.wgl().gl_enable)(GL_STENCIL_TEST);
            (fx.wgl().gl_stencil_func)(GL_ALWAYS, 5, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_REPLACE);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(0, 0, 32, 64);
        }
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, -0.4);

        unsafe {
            // Fullscreen draw at z=+0.2 (win 0.6) with stencil==5 -> fails depth on left, fails stencil on right!
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 5, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
        }
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.2);

        // Fullscreen draw at z=-0.8 (win 0.1) with stencil==5 -> passes depth AND stencil ONLY on left!
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.8);

        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        unsafe { (gl.delete_renderbuffers)(1, &ds_rbo); }
        fx.delete_fbo_tex(fbo, color_tex);
        check_pixel_rgba8("left(16,32)", sample_rgba8(&px, 64, 16, 32), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("right(48,32)", sample_rgba8(&px, 64, 48, 32), [0, 0, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "D24S8 depth+stencil gating verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_depth24_stencil8", res)
}

fn test_fmt_depth_component32f(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_d32f", 0);
        let (fbo, color_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut depth_tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut depth_tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, depth_tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_NONE as GLint);
            (fx.wgl().gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH_COMPONENT32F,
                32,
                32,
                0,
                GL_DEPTH_COMPONENT,
                GL_FLOAT,
                ptr::null(),
            );
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth_tex, 0);
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            fx.delete_textures(&[depth_tex]);
            fx.delete_fbo_tex(fbo, color_tex);
            return Err(format!("D32F FBO incomplete: 0x{status:04X}"));
        }
        unsafe {
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);
        }
        // Near quad z=0.2 (win depth = 0.6), then far quad z=0.8 (win depth = 0.9, rejected)
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.2);
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.8);
        let color_px = fx.read_fbo_rgba8(fbo, 32, 32);

        // Detach depth_tex and sample it into an R32F FBO to verify exact 0.6 depth
        let (fbo_r, tex_r) = fx.create_fbo_format(32, 32, GL_R32F, GL_RED, GL_FLOAT)?;
        unsafe {
            (fx.wgl().gl_disable)(GL_DEPTH_TEST);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_r);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_textured_quad(depth_tex);
        let depth_vals = fx.read_fbo_f32(fbo_r, 32, 32, GL_RED, 1);

        fx.delete_fbo_tex(fbo, color_tex);
        fx.delete_fbo_tex(fbo_r, tex_r);
        fx.delete_textures(&[depth_tex]);

        verify_rgba8_solid(&color_px, 32, 32, 32 * 4, [255, 0, 0, 255], 1)?;
        let expected_d = vec![0.6f32; 32 * 32];
        let crc = verify_f32_approx(&depth_vals, &expected_d, 1e-3)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("D32F depth={:.4} (expected 0.6)", depth_vals[0]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_depth_component32f", res)
}

// ---------------------------------------------------------------------------
// MRT 2, 4, 8 attachments
// ---------------------------------------------------------------------------
fn test_fmt_mrt_n(fx: &GlFixture, wd: &WatchdogHandle, count: usize) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let max_att = fx.get_int(GL_MAX_COLOR_ATTACHMENTS) as usize;
    let max_db = fx.get_int(GL_MAX_DRAW_BUFFERS) as usize;
    if max_att < count || max_db < count {
        return CaseOutcome::Skip(format!("MRT {count} unsupported (max_att={max_att}, max_db={max_db})"));
    }
    let stage = format!("gl_fmt_mrt_{count}_attachments");
    let res = (|| {
        wd.beat(&stage, 0);
        let colors: [[u8; 4]; 8] = [
            [240, 20, 20, 255],
            [20, 240, 20, 255],
            [20, 20, 240, 255],
            [240, 240, 20, 255],
            [240, 20, 240, 255],
            [20, 240, 240, 255],
            [200, 120, 40, 255],
            [120, 40, 200, 255],
        ];
        let mut fs = String::from("#version 330 core\n");
        for i in 0..count {
            fs.push_str(&format!("layout(location = {i}) out vec4 oC{i};\n"));
        }
        fs.push_str("void main() {\n");
        for (i, c) in colors.iter().take(count).enumerate() {
            fs.push_str(&format!(
                "    oC{i} = vec4({:.6}, {:.6}, {:.6}, 1.0);\n",
                c[0] as f32 / 255.0,
                c[1] as f32 / 255.0,
                c[2] as f32 / 255.0
            ));
        }
        fs.push_str("}\n");

        let prog = gl.build_program(QUAD_VS_330, &fs)?;
        let mut fbo: GLuint = 0;
        let mut texs = vec![0u32; count];
        let mut attachments = vec![0u32; count];
        unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_gen_textures)(count as GLsizei, texs.as_mut_ptr());
            for i in 0..count {
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, texs[i]);
                (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                (fx.wgl().gl_tex_image_2d)(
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
                let att = GL_COLOR_ATTACHMENT0 + i as GLenum;
                attachments[i] = att;
                (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, att, GL_TEXTURE_2D, texs[i], 0);
            }
            (gl.draw_buffers)(count as GLsizei, attachments.as_ptr());
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.delete_framebuffers)(1, &fbo);
                (gl.delete_program)(prog);
            }
            fx.delete_textures(&texs);
            return Err(format!("MRT {count} FBO incomplete: 0x{status:04X}"));
        }
        let loc_z = fx.uniform_loc(prog, "uZ");
        unsafe {
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let mut combined_crc = 0u32;
        let mut err_opt: Option<String> = None;
        for i in 0..count {
            let px = fx.read_fbo_attachment_rgba8(fbo, attachments[i], 32, 32);
            match verify_rgba8_solid(&px, 32, 32, 32 * 4, colors[i], 1) {
                Ok(c) => combined_crc ^= c,
                Err(e) => {
                    err_opt = Some(format!("MRT attachment {i}: {e}"));
                    break;
                }
            }
        }
        unsafe { (gl.delete_framebuffers)(1, &fbo); }
        fx.delete_textures(&texs);
        if let Some(e) = err_opt {
            return Err(e);
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(combined_crc),
            notes: format!("MRT {count} attachments all verified"),
            ..Default::default()
        })
    })();
    finish_case(fx, &stage, res)
}

fn test_fmt_mrt_2(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_fmt_mrt_n(fx, wd, 2) }
fn test_fmt_mrt_4(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_fmt_mrt_n(fx, wd, 4) }
fn test_fmt_mrt_8(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_fmt_mrt_n(fx, wd, 8) }

// ---------------------------------------------------------------------------
// Mipmaps, 2D Array, Cubemap, 3D Textures
// ---------------------------------------------------------------------------

fn test_fmt_mipmap_9_levels(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_mipmap_9", 0);
        const FS_LOD: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
uniform float uLod;
out vec4 FragColor;
void main() { FragColor = textureLod(uTex, vUv, uLod); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_LOD)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        // 256x256 with 4 quadrants: avg = (200+0+0+200)/4=100, (0+160+0+200)/4=90, (0+0+120+200)/4=80
        let mut img = vec![0u8; 256 * 256 * 4];
        for y in 0..256usize {
            for x in 0..256usize {
                let c = match (x < 128, y < 128) {
                    (true, true) => [200u8, 0, 0, 255],
                    (false, true) => [0, 160, 0, 255],
                    (true, false) => [0, 0, 120, 255],
                    (false, false) => [200, 200, 200, 255],
                };
                let idx = (y * 256 + x) * 4;
                img[idx..idx + 4].copy_from_slice(&c);
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                256,
                256,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                img.as_ptr() as *const c_void,
            );
            (gl.generate_mipmap)(GL_TEXTURE_2D);
        }
        let loc_tex = fx.uniform_loc(prog, "uTex");
        let loc_lod = fx.uniform_loc(prog, "uLod");
        let loc_z = fx.uniform_loc(prog, "uZ");

        let sample_lod = |lod: f32| -> Vec<u8> {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
                (gl.uniform1i)(loc_tex, 0);
                (gl.uniform1f)(loc_lod, lod);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            fx.read_fbo_rgba8(fbo, 16, 16)
        };

        let lod0 = sample_lod(0.0);
        let lod4 = sample_lod(4.0);
        let lod8 = sample_lod(8.0);
        unsafe { (gl.delete_program)(prog); }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);

        // At lod0 & lod4 quadrants remain distinct; at lod8 (1x1) all 4 average to [100, 90, 80, 255]
        check_pixel_rgba8("lod0_q0", sample_rgba8(&lod0, 16, 2, 2), [200, 0, 0, 255], 1)?;
        check_pixel_rgba8("lod4_q3", sample_rgba8(&lod4, 16, 12, 12), [200, 200, 200, 255], 2)?;
        let crc = verify_rgba8_solid(&lod8, 16, 16, 16 * 4, [100, 90, 80, 255], 3)?;
        Ok(TestMetrics {
            frames: 3,
            crc32: Some(crc),
            notes: format!("9-level mipmap 256->1 avg={:?}", &lod8[0..4]),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_mipmap_9_levels", res)
}

fn test_fmt_tex_2d_array_6_layers(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_tex2d_array", 0);
        const FS_ARR: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler2DArray uTex;
uniform float uLayer;
out vec4 FragColor;
void main() { FragColor = texture(uTex, vec3(vUv, uLayer)); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_ARR)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        let layer_colors: [[u8; 4]; 6] = [
            [220, 30, 30, 255],
            [30, 220, 30, 255],
            [30, 30, 220, 255],
            [220, 220, 30, 255],
            [220, 30, 220, 255],
            [30, 220, 220, 255],
        ];
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D_ARRAY, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (gl.tex_image_3d)(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8,
                16,
                16,
                6,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            for (layer, col) in layer_colors.iter().enumerate() {
                let slice = col.repeat(16 * 16);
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
                    slice.as_ptr() as *const c_void,
                );
            }
        }
        let loc_tex = fx.uniform_loc(prog, "uTex");
        let loc_layer = fx.uniform_loc(prog, "uLayer");
        let loc_z = fx.uniform_loc(prog, "uZ");
        let mut crc_acc = 0u32;
        let mut err_opt: Option<String> = None;
        for (layer, &col) in layer_colors.iter().enumerate() {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D_ARRAY, tex);
                (gl.uniform1i)(loc_tex, 0);
                (gl.uniform1f)(loc_layer, layer as f32);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 16, 16);
            match verify_rgba8_solid(&px, 16, 16, 16 * 4, col, 1) {
                Ok(c) => crc_acc ^= c,
                Err(e) => { err_opt = Some(format!("layer {layer}: {e}")); break; }
            }
        }
        unsafe {
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D_ARRAY, 0);
            (gl.delete_program)(prog);
        }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics { frames: 6, crc32: Some(crc_acc), notes: "GL_TEXTURE_2D_ARRAY 6 layers verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_tex_2d_array_6_layers", res)
}

fn test_fmt_tex_cubemap_6_faces(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_cubemap", 0);
        const FS_CUBE: &str = r#"#version 330 core
uniform samplerCube uCube;
uniform vec3 uDir;
out vec4 FragColor;
void main() { FragColor = texture(uCube, uDir); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_CUBE)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        let faces: [([f32; 3], [u8; 4]); 6] = [
            ([1.0, 0.0, 0.0], [210, 40, 40, 255]),
            ([-1.0, 0.0, 0.0], [40, 210, 40, 255]),
            ([0.0, 1.0, 0.0], [40, 40, 210, 255]),
            ([0.0, -1.0, 0.0], [210, 210, 40, 255]),
            ([0.0, 0.0, 1.0], [210, 40, 210, 255]),
            ([0.0, 0.0, -1.0], [40, 210, 210, 255]),
        ];
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_CUBE_MAP, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
            for (i, (_, col)) in faces.iter().enumerate() {
                let data = col.repeat(16 * 16);
                (fx.wgl().gl_tex_image_2d)(
                    GL_TEXTURE_CUBE_MAP_POSITIVE_X + i as GLenum,
                    0,
                    GL_RGBA8,
                    16,
                    16,
                    0,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    data.as_ptr() as *const c_void,
                );
            }
        }
        let loc_cube = fx.uniform_loc(prog, "uCube");
        let loc_dir = fx.uniform_loc(prog, "uDir");
        let loc_z = fx.uniform_loc(prog, "uZ");
        let mut crc_acc = 0u32;
        let mut err_opt: Option<String> = None;
        for (i, &(dir, col)) in faces.iter().enumerate() {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_CUBE_MAP, tex);
                (gl.uniform1i)(loc_cube, 0);
                (gl.uniform3f)(loc_dir, dir[0], dir[1], dir[2]);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 16, 16);
            match verify_rgba8_solid(&px, 16, 16, 16 * 4, col, 1) {
                Ok(c) => crc_acc ^= c,
                Err(e) => { err_opt = Some(format!("face {i}: {e}")); break; }
            }
        }
        unsafe {
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_CUBE_MAP, 0);
            (gl.delete_program)(prog);
        }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics { frames: 6, crc32: Some(crc_acc), notes: "GL_TEXTURE_CUBE_MAP 6 faces verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_tex_cubemap_6_faces", res)
}

fn test_fmt_tex_3d_16x16x16(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_tex3d", 0);
        const FS_3D: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler3D uTex;
uniform float uZCoord;
out vec4 FragColor;
void main() { FragColor = texture(uTex, vec3(vUv, uZCoord)); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_3D)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        let mut vol = vec![0u8; 16 * 16 * 16 * 4];
        for z in 0..16usize {
            let col = [(z * 15) as u8, (255 - z * 15) as u8, 128u8, 255u8];
            for xy in 0..(16 * 16) {
                let off = (z * 256 + xy) * 4;
                vol[off..off + 4].copy_from_slice(&col);
            }
        }
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_3D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
            (gl.tex_image_3d)(
                GL_TEXTURE_3D,
                0,
                GL_RGBA8,
                16,
                16,
                16,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                vol.as_ptr() as *const c_void,
            );
        }
        let loc_tex = fx.uniform_loc(prog, "uTex");
        let loc_zc = fx.uniform_loc(prog, "uZCoord");
        let loc_z = fx.uniform_loc(prog, "uZ");
        let mut crc_acc = 0u32;
        let mut err_opt: Option<String> = None;
        for &slice in &[0usize, 5, 10, 15] {
            let zc = (slice as f32 + 0.5) / 16.0;
            let expected = [(slice * 15) as u8, (255 - slice * 15) as u8, 128, 255];
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_3D, tex);
                (gl.uniform1i)(loc_tex, 0);
                (gl.uniform1f)(loc_zc, zc);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 16, 16);
            match verify_rgba8_solid(&px, 16, 16, 16 * 4, expected, 1) {
                Ok(c) => crc_acc ^= c,
                Err(e) => { err_opt = Some(format!("slice {slice}: {e}")); break; }
            }
        }
        unsafe {
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_3D, 0);
            (gl.delete_program)(prog);
        }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics { frames: 4, crc32: Some(crc_acc), notes: "GL_TEXTURE_3D 16x16x16 slices verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_tex_3d_16x16x16", res)
}

fn test_fmt_tex_3d_trilinear_interp(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("fmt_tex3d_lin", 0);
        const FS_3D: &str = r#"#version 330 core
uniform sampler3D uTex;
out vec4 FragColor;
void main() { FragColor = texture(uTex, vec3(0.5, 0.5, 0.5)); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_3D)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
        // 2x2x2 volume: z=0 is [40, 80, 120, 255], z=1 is [200, 160, 40, 255]; midpoint z=0.5 => [120, 120, 80, 255]
        let mut vol = Vec::with_capacity(2 * 2 * 2 * 4);
        for _ in 0..4 { vol.extend_from_slice(&[40u8, 80, 120, 255]); }
        for _ in 0..4 { vol.extend_from_slice(&[200u8, 160, 40, 255]); }
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_3D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
            (gl.tex_image_3d)(GL_TEXTURE_3D, 0, GL_RGBA8, 2, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, vol.as_ptr() as *const c_void);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(prog);
            (gl.active_texture)(GL_TEXTURE0);
            (gl.uniform1i)(fx.uniform_loc(prog, "uTex"), 0);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_3D, 0);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [120, 120, 80, 255], 2)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_TEXTURE_3D GL_LINEAR midpoint=[120,120,80]".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_tex_3d_trilinear_interp", res)
}

// ---------------------------------------------------------------------------
// MSAA 2x / 4x Resolve + MSAA Depth
// ---------------------------------------------------------------------------
fn test_msaa_resolve_impl(fx: &GlFixture, wd: &WatchdogHandle, samples: GLsizei, stage: &str) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let max_samples = fx.get_int(GL_MAX_SAMPLES);
    if max_samples < samples {
        return CaseOutcome::Skip(format!("MSAA {samples}x unsupported (GL_MAX_SAMPLES={max_samples})"));
    }
    let res = (|| {
        wd.beat(stage, 0);
        let mut ms_fbo: GLuint = 0;
        let mut ms_rbo: GLuint = 0;
        let (res_fbo, res_tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.gen_renderbuffers)(1, &mut ms_rbo);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, ms_rbo);
            (gl.renderbuffer_storage_multisample)(GL_RENDERBUFFER, samples, GL_RGBA8 as GLenum, 64, 64);
            (gl.gen_framebuffers)(1, &mut ms_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ms_fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms_rbo);
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.delete_framebuffers)(1, &ms_fbo);
                (gl.delete_renderbuffers)(1, &ms_rbo);
            }
            fx.delete_fbo_tex(res_fbo, res_tex);
            return Err(format!("MSAA {samples}x FBO incomplete: 0x{status:04X}"));
        }
        // Draw a diagonal triangle covering bottom-left half with slight slope so edge pixels are anti-aliased
        let tri: [f32; 12] = [
            -1.0, -1.0, 0.0, 0.0,
             0.85, -1.0, 1.0, 0.0,
            -1.0,  0.95, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &tri, GL_STATIC_DRAW);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ms_fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 1.0, 1.0, 1.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 3);

            // Resolve MSAA -> single-sample FBO
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, ms_fbo);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, res_fbo);
            (gl.blit_framebuffer)(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_framebuffers)(1, &ms_fbo);
            (gl.delete_renderbuffers)(1, &ms_rbo);
        }
        fx.delete_buffers(&[vbo]);
        let px = fx.read_fbo_rgba8(res_fbo, 64, 64);
        fx.delete_fbo_tex(res_fbo, res_tex);

        check_pixel_rgba8("inside(4,4)", sample_rgba8(&px, 64, 4, 4), [255, 255, 255, 255], 1)?;
        check_pixel_rgba8("outside(60,60)", sample_rgba8(&px, 64, 60, 60), [0, 0, 0, 255], 1)?;
        let aa_count = px.as_chunks::<4>().0.iter().filter(|p| p[0] > 5 && p[0] < 250).count();
        if aa_count == 0 {
            return Err(format!("MSAA {samples}x produced zero anti-aliased edge pixels"));
        }
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: format!("MSAA {samples}x resolve verified ({aa_count} AA edge pixels)"),
            ..Default::default()
        })
    })();
    finish_case(fx, stage, res)
}

fn test_fmt_msaa_2x_resolve(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_msaa_resolve_impl(fx, wd, 2, "gl_fmt_msaa_2x_resolve")
}

fn test_fmt_msaa_4x_resolve(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    test_msaa_resolve_impl(fx, wd, 4, "gl_fmt_msaa_4x_resolve")
}

fn test_fmt_msaa_4x_depth(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    if fx.get_int(GL_MAX_SAMPLES) < 4 {
        return CaseOutcome::Skip("MSAA 4x unsupported".to_string());
    }
    let res = (|| {
        wd.beat("fmt_msaa_4x_depth", 0);
        let (res_fbo, res_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut ms_fbo: GLuint = 0;
        let mut rbos = [0u32; 2];
        unsafe {
            (gl.gen_renderbuffers)(2, rbos.as_mut_ptr());
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbos[0]);
            (gl.renderbuffer_storage_multisample)(GL_RENDERBUFFER, 4, GL_RGBA8 as GLenum, 32, 32);
            (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbos[1]);
            (gl.renderbuffer_storage_multisample)(GL_RENDERBUFFER, 4, GL_DEPTH24_STENCIL8 as GLenum, 32, 32);
            (gl.gen_framebuffers)(1, &mut ms_fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, ms_fbo);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbos[0]);
            (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbos[1]);
        }
        let status = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
        if status != GL_FRAMEBUFFER_COMPLETE {
            unsafe {
                (gl.delete_framebuffers)(1, &ms_fbo);
                (gl.delete_renderbuffers)(2, rbos.as_ptr());
            }
            fx.delete_fbo_tex(res_fbo, res_tex);
            return Err(format!("MSAA4x+depth FBO incomplete: 0x{status:04X}"));
        }
        unsafe {
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.5);
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.5);
        unsafe {
            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, ms_fbo);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, res_fbo);
            (gl.blit_framebuffer)(0, 0, 32, 32, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);
            (gl.delete_framebuffers)(1, &ms_fbo);
            (gl.delete_renderbuffers)(2, rbos.as_ptr());
        }
        let px = fx.read_fbo_rgba8(res_fbo, 32, 32);
        fx.delete_fbo_tex(res_fbo, res_tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 255, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "MSAA 4x depth occlusion verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_msaa_4x_depth", res)
}

// ---------------------------------------------------------------------------
// CopyImageSubData, BlitFramebuffer, ClearTexImage
// ---------------------------------------------------------------------------
fn test_fmt_copy_image_sub_data_full(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(copy_img) = gl.copy_image_sub_data else {
        return CaseOutcome::Skip("glCopyImageSubData unavailable".to_string());
    };
    let res = (|| {
        wd.beat("copy_img_full", 0);
        let (fbo_src, tex_src) = fx.create_fbo_rgba8(64, 64)?;
        let (fbo_dst, tex_dst) = fx.create_fbo_rgba8(64, 64)?;
        let mut pattern = vec![0u8; 64 * 64 * 4];
        for y in 0..64usize {
            for x in 0..64usize {
                let off = (y * 64 + x) * 4;
                pattern[off] = (x * 4) as u8;
                pattern[off + 1] = (y * 4) as u8;
                pattern[off + 2] = ((x ^ y) * 3) as u8;
                pattern[off + 3] = 255;
            }
        }
        unsafe {
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex_src);
            (fx.wgl().gl_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, pattern.as_ptr() as *const c_void);
            copy_img(tex_src, GL_TEXTURE_2D, 0, 0, 0, 0, tex_dst, GL_TEXTURE_2D, 0, 0, 0, 0, 64, 64, 1);
        }
        let out = fx.read_fbo_rgba8(fbo_dst, 64, 64);
        fx.delete_fbo_tex(fbo_src, tex_src);
        fx.delete_fbo_tex(fbo_dst, tex_dst);
        if out != pattern {
            return Err("glCopyImageSubData full copy mismatch".to_string());
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&out)), notes: "glCopyImageSubData 64x64 exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_copy_image_sub_data_full", res)
}

fn test_fmt_copy_image_sub_data_subrect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(copy_img) = gl.copy_image_sub_data else {
        return CaseOutcome::Skip("glCopyImageSubData unavailable".to_string());
    };
    let res = (|| {
        wd.beat("copy_img_subrect", 0);
        let (fbo_src, tex_src) = fx.create_fbo_rgba8(64, 64)?;
        let (fbo_dst, tex_dst) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_src);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
        }
        fx.draw_solid_quad(220.0 / 255.0, 80.0 / 255.0, 40.0 / 255.0, 1.0, 0.0);
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_dst);
        }
        fx.draw_solid_quad(20.0 / 255.0, 40.0 / 255.0, 200.0 / 255.0, 1.0, 0.0);
        unsafe {
            copy_img(tex_src, GL_TEXTURE_2D, 0, 8, 8, 0, tex_dst, GL_TEXTURE_2D, 0, 16, 16, 0, 32, 32, 1);
        }
        let out = fx.read_fbo_rgba8(fbo_dst, 64, 64);
        fx.delete_fbo_tex(fbo_src, tex_src);
        fx.delete_fbo_tex(fbo_dst, tex_dst);
        check_pixel_rgba8("border(4,4)", sample_rgba8(&out, 64, 4, 4), [20, 40, 200, 255], 1)?;
        check_pixel_rgba8("copied(32,32)", sample_rgba8(&out, 64, 32, 32), [220, 80, 40, 255], 1)?;
        check_pixel_rgba8("border(60,60)", sample_rgba8(&out, 64, 60, 60), [20, 40, 200, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&out)), notes: "glCopyImageSubData 32x32 sub-region exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_copy_image_sub_data_subrect", res)
}

fn test_fmt_blit_flip_y(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blit_flip_y", 0);
        let (fbo_src, tex_src) = fx.create_fbo_rgba8(64, 64)?;
        let (fbo_dst, tex_dst) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_src);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(0, 0, 64, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 1.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_scissor)(0, 32, 64, 32);
            (fx.wgl().gl_clear_color)(1.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);

            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo_src);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, fbo_dst);
            (gl.blit_framebuffer)(0, 0, 64, 64, 0, 64, 64, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);
        }
        let out = fx.read_fbo_rgba8(fbo_dst, 64, 64);
        fx.delete_fbo_tex(fbo_src, tex_src);
        fx.delete_fbo_tex(fbo_dst, tex_dst);
        // Originally bottom=blue, top=red -> after flip-Y bottom=red, top=blue
        check_pixel_rgba8("bottom(32,8)", sample_rgba8(&out, 64, 32, 8), [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("top(32,56)", sample_rgba8(&out, 64, 32, 56), [0, 0, 255, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&out)), notes: "glBlitFramebuffer flip-Y verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_blit_flip_y", res)
}

fn test_fmt_blit_nearest_vs_linear(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blit_filter", 0);
        let (fbo_src, tex_src) = fx.create_fbo_rgba8(2, 2)?;
        let (fbo_n, tex_n) = fx.create_fbo_rgba8(32, 32)?;
        let (fbo_l, tex_l) = fx.create_fbo_rgba8(32, 32)?;
        let src_2x2: [u8; 16] = [
            0, 0, 0, 255,       255, 0, 0, 255,
            0, 255, 0, 255,     255, 255, 0, 255,
        ];
        unsafe {
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex_src);
            (fx.wgl().gl_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, src_2x2.as_ptr() as *const c_void);

            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo_src);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, fbo_n);
            (gl.blit_framebuffer)(0, 0, 2, 2, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);

            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, fbo_l);
            (gl.blit_framebuffer)(0, 0, 2, 2, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_LINEAR as GLenum);
        }
        let px_n = fx.read_fbo_rgba8(fbo_n, 32, 32);
        let px_l = fx.read_fbo_rgba8(fbo_l, 32, 32);
        fx.delete_fbo_tex(fbo_src, tex_src);
        fx.delete_fbo_tex(fbo_n, tex_n);
        fx.delete_fbo_tex(fbo_l, tex_l);

        let near_mid = px_n.as_chunks::<4>().0.iter().filter(|p| p[0] > 10 && p[0] < 245).count();
        let lin_mid = px_l.as_chunks::<4>().0.iter().filter(|p| p[0] > 10 && p[0] < 245).count();
        if near_mid != 0 {
            return Err(format!("GL_NEAREST blit had {near_mid} interpolated pixels"));
        }
        if lin_mid == 0 {
            return Err("GL_LINEAR blit produced zero interpolated pixels".to_string());
        }
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(crc32(&px_l)),
            notes: format!("nearest_mid={near_mid}, linear_mid={lin_mid}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fmt_blit_nearest_vs_linear", res)
}

fn test_fmt_blit_subrect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blit_subrect", 0);
        let (fbo_src, tex_src) = fx.create_fbo_rgba8(32, 32)?;
        let (fbo_dst, tex_dst) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_src);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 1.0, 0.5, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_dst);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.2, 0.2, 0.2, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);

            (gl.bind_framebuffer)(GL_READ_FRAMEBUFFER, fbo_src);
            (gl.bind_framebuffer)(GL_DRAW_FRAMEBUFFER, fbo_dst);
            (gl.blit_framebuffer)(8, 8, 24, 24, 16, 16, 48, 48, GL_COLOR_BUFFER_BIT, GL_NEAREST as GLenum);
        }
        let out = fx.read_fbo_rgba8(fbo_dst, 64, 64);
        fx.delete_fbo_tex(fbo_src, tex_src);
        fx.delete_fbo_tex(fbo_dst, tex_dst);
        check_pixel_rgba8("outside(4,4)", sample_rgba8(&out, 64, 4, 4), [51, 51, 51, 255], 1)?;
        check_pixel_rgba8("inside(32,32)", sample_rgba8(&out, 64, 32, 32), [0, 255, 128, 255], 2)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&out)), notes: "glBlitFramebuffer sub-rect verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_blit_subrect", res)
}

fn test_fmt_clear_tex_image(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 4) { Ok(g) => g, Err(s) => return s };
    let Some(clear_tex) = gl.clear_tex_image else {
        return CaseOutcome::Skip("glClearTexImage unavailable".to_string());
    };
    let res = (|| {
        wd.beat("clear_tex_img", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let clear_val: [u8; 4] = [77, 155, 233, 255];
        unsafe {
            clear_tex(tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, clear_val.as_ptr() as *const c_void);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, clear_val, 0)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glClearTexImage exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_fmt_clear_tex_image", res)
}

// ---------------------------------------------------------------------------
// Memory / Buffer Size Matrix & ClearBuffer & PixelStore
// ---------------------------------------------------------------------------
fn test_mem_buf_size(fx: &GlFixture, wd: &WatchdogHandle, bytes: usize, label: &str) -> CaseOutcome {
    let _gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat(label, 0);
        let count = bytes / 4;
        let mut pattern = Vec::with_capacity(count);
        for i in 0..count as u32 {
            pattern.push(i.wrapping_mul(0x27D4_EB2D) ^ (bytes as u32));
        }
        let buf = fx.upload_buffer(GL_ARRAY_BUFFER, &pattern, GL_STATIC_DRAW);
        unsafe { (fx.wgl().gl_finish)(); }
        wd.beat(label, 1);
        let out: Vec<u32> = fx.readback_buffer(GL_ARRAY_BUFFER, buf, count);
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&out, &pattern)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            vram_mb: Some(bytes as f64 / (1024.0 * 1024.0)),
            notes: format!("{bytes}B upload+readback exact"),
            ..Default::default()
        })
    })();
    finish_case(fx, label, res)
}

fn test_mem_buf_16b(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 16, "gl_mem_buf_16b") }
fn test_mem_buf_256b(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 256, "gl_mem_buf_256b") }
fn test_mem_buf_4kb(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 4 * 1024, "gl_mem_buf_4kb") }
fn test_mem_buf_64kb(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 64 * 1024, "gl_mem_buf_64kb") }
fn test_mem_buf_1mb(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 1024 * 1024, "gl_mem_buf_1mb") }
fn test_mem_buf_8mb(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 8 * 1024 * 1024, "gl_mem_buf_8mb") }
fn test_mem_buf_32mb(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome { test_mem_buf_size(fx, wd, 32 * 1024 * 1024, "gl_mem_buf_32mb") }

fn test_mem_clear_buffer_data(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(clear_buf) = gl.clear_buffer_data else {
        return CaseOutcome::Skip("glClearBufferData unavailable".to_string());
    };
    let res = (|| {
        wd.beat("clear_buf_data", 0);
        const N: usize = 16_384;
        let buf = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        let fill: u32 = 0xCAFE_BABE;
        unsafe {
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, buf);
            clear_buf(
                GL_SHADER_STORAGE_BUFFER,
                GL_R32UI as GLenum,
                GL_RED_INTEGER,
                GL_UNSIGNED_INT,
                &fill as *const u32 as *const c_void,
            );
            (fx.wgl().gl_finish)();
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, buf, N);
        fx.delete_buffers(&[buf]);
        let expected = vec![fill; N];
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glClearBufferData 64KiB=0xCAFEBABE".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_mem_clear_buffer_data", res)
}

fn test_mem_clear_buffer_sub_data(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(clear_sub) = gl.clear_buffer_sub_data else {
        return CaseOutcome::Skip("glClearBufferSubData unavailable".to_string());
    };
    let res = (|| {
        wd.beat("clear_buf_sub", 0);
        const N: usize = 16_384;
        let mut expected = vec![0x1122_3344u32; N];
        let buf = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &expected, GL_DYNAMIC_COPY);
        let fill: u32 = 0xDEAD_BEEF;
        for v in &mut expected[4096..8192] {
            *v = fill;
        }
        unsafe {
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, buf);
            clear_sub(
                GL_SHADER_STORAGE_BUFFER,
                GL_R32UI as GLenum,
                (4096 * 4) as GLintptr,
                (4096 * 4) as GLsizeiptr,
                GL_RED_INTEGER,
                GL_UNSIGNED_INT,
                &fill as *const u32 as *const c_void,
            );
            (fx.wgl().gl_finish)();
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, buf, N);
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glClearBufferSubData middle 16KiB exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_mem_clear_buffer_sub_data", res)
}

fn test_mem_buffer_subdata_16_offsets(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        const CHUNKS: usize = 16;
        const CHUNK_U32: usize = 64;
        let total_u32 = CHUNKS * CHUNK_U32;
        let buf = fx.create_empty_buffer(GL_ARRAY_BUFFER, total_u32 * 4, GL_DYNAMIC_DRAW);
        let mut expected = vec![0u32; total_u32];
        for c in 0..CHUNKS {
            wd.beat("buf_subdata_16", c as u64);
            let mut chunk = [0u32; CHUNK_U32];
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = ((c as u32 + 1) << 16) | (i as u32 * 7 + 3);
            }
            let off = c * CHUNK_U32;
            expected[off..off + CHUNK_U32].copy_from_slice(&chunk);
            unsafe {
                (gl.bind_buffer)(GL_ARRAY_BUFFER, buf);
                (gl.buffer_sub_data)(
                    GL_ARRAY_BUFFER,
                    (off * 4) as GLintptr,
                    (CHUNK_U32 * 4) as GLsizeiptr,
                    chunk.as_ptr() as *const c_void,
                );
            }
        }
        unsafe { (fx.wgl().gl_finish)(); }
        let out: Vec<u32> = fx.readback_buffer(GL_ARRAY_BUFFER, buf, total_u32);
        fx.delete_buffers(&[buf]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 16, crc32: Some(crc), notes: "16 BufferSubData offset updates exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_mem_buffer_subdata_16_offsets", res)
}

fn test_mem_tex_upload_unpack_row_length(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("unpack_row_length", 0);
        // Source 64x64 image where [16..48, 16..48] is green [30,210,70,255] and rest is red
        let mut src = vec![0u8; 64 * 64 * 4];
        for y in 0..64usize {
            for x in 0..64usize {
                let c = if (16..48).contains(&x) && (16..48).contains(&y) {
                    [30u8, 210, 70, 255]
                } else {
                    [200, 10, 10, 255]
                };
                let off = (y * 64 + x) * 4;
                src[off..off + 4].copy_from_slice(&c);
            }
        }
        let mut tex: GLuint = 0;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_ROW_LENGTH, 64);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_SKIP_PIXELS, 16);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_SKIP_ROWS, 16);
            (fx.wgl().gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, src.as_ptr() as *const c_void);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_ROW_LENGTH, 0);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_SKIP_PIXELS, 0);
            (fx.wgl().gl_pixel_storei)(GL_UNPACK_SKIP_ROWS, 0);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_textured_quad(tex);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [30, 210, 70, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_UNPACK_ROW_LENGTH+SKIP sub-upload exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_mem_tex_upload_unpack_row_length", res)
}

fn test_mem_fbo_readback_pack_alignment(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("pack_alignment", 0);
        // Odd width 17x13 R8: alignment=1 stride=17, alignment=4 stride=20
        let (fbo, tex) = fx.create_fbo_format(17, 13, GL_R8, GL_RED, GL_UNSIGNED_BYTE)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 17, 13);
        }
        fx.draw_solid_quad(173.0 / 255.0, 0.0, 0.0, 1.0, 0.0);
        let mut tight = vec![0u8; 17 * 13];
        let mut padded = vec![0xAAu8; 20 * 13];
        unsafe {
            (fx.wgl().gl_finish)();
            (fx.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
            (fx.wgl().gl_read_pixels)(0, 0, 17, 13, GL_RED, GL_UNSIGNED_BYTE, tight.as_mut_ptr() as *mut c_void);
            (fx.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 4);
            (fx.wgl().gl_read_pixels)(0, 0, 17, 13, GL_RED, GL_UNSIGNED_BYTE, padded.as_mut_ptr() as *mut c_void);
            (fx.wgl().gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
        }
        fx.delete_fbo_tex(fbo, tex);
        for &b in &tight {
            if b.abs_diff(173) > 1 {
                return Err(format!("PACK_ALIGNMENT=1 got {b}, expected 173"));
            }
        }
        for y in 0..13usize {
            let row = &padded[y * 20..y * 20 + 17];
            for &b in row {
                if b.abs_diff(173) > 1 {
                    return Err(format!("PACK_ALIGNMENT=4 row {y} got {b}, expected 173"));
                }
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&tight)), notes: "PACK_ALIGNMENT=1 vs 4 on 17x13 R8".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_mem_fbo_readback_pack_alignment", res)
}
