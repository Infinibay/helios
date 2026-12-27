//! OpenGL / WGL context info, FBO readback, resource churn stress, and WSI
//! SwapBuffers / resize / context lifecycle tests (`gl_context_info`,
//! `gl_fbo_shader_readback`, `gl_swap_buffers_present`, `gl_resize_stress`,
//! `gl_wsi_*`, `gl_stress_*` — 16 tests).

#![cfg(any(windows, target_os = "linux"))]

use super::fixture::*;
use super::RendererKind;
use crate::backends::CaseOutcome;
use crate::crc::{inspect_packed_frame, verify_frame_change, verify_non_blank, verify_rgba8_solid};
use crate::report::{compute_frame_stats, SuiteConfig, TestMetrics};
use crate::watchdog::WatchdogHandle;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

pub type FixtureTestFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;
pub type StandaloneTestFn = fn(&SuiteConfig, &WatchdogHandle) -> CaseOutcome;

/// Fixture-based info + stress tests (executed while shared `GlFixture` is current).
pub const FIXTURE_TESTS: &[(&str, FixtureTestFn)] = &[
    ("gl_context_info", test_gl_context_info),
    ("gl_fbo_shader_readback", test_gl_fbo_shader_readback),
    ("gl_stress_vbo_churn_300", test_stress_vbo_churn_300),
    ("gl_stress_fbo_tex_churn_300", test_stress_fbo_tex_churn_300),
    ("gl_stress_program_churn_100", test_stress_program_churn_100),
    ("gl_stress_mixed_resource_churn_300", test_stress_mixed_resource_churn_300),
    ("gl_stress_200_draw_burst_fbo", test_stress_200_draw_burst_fbo),
    ("gl_stress_compute_burst_100", test_stress_compute_burst_100),
    ("gl_stress_state_thrash_100", test_stress_state_thrash_100),
];

/// Standalone WSI tests (executed AFTER dropping shared `GlFixture` so each owns its
/// own fresh `TestWindow` and WGL context cleanly).
pub const STANDALONE_TESTS: &[(&str, StandaloneTestFn)] = &[
    ("gl_swap_buffers_present", test_gl_swap_buffers_present),
    ("gl_resize_stress", test_gl_resize_stress),
    ("gl_wsi_resize_oscillate_12x", test_wsi_resize_oscillate_12x),
    ("gl_wsi_context_churn_5x", test_wsi_context_churn_5x),
    ("gl_wsi_swap_interval_toggle", test_wsi_swap_interval_toggle),
    ("gl_wsi_backbuffer_readback", test_wsi_backbuffer_readback),
    ("gl_stress_swapbuffers_sustained", test_stress_swapbuffers_sustained),
];

// ---------------------------------------------------------------------------
// Fixture-based Info & Stress Tests (9)
// ---------------------------------------------------------------------------

fn test_gl_context_info(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("gl_context_info", 0);
    let ctx = &fx.ctx;
    let kind = fx.renderer_kind();
    let max_tex = fx.get_int(GL_MAX_TEXTURE_SIZE);
    let max_mrt = if ctx.version.at_least(3, 0) {
        fx.get_int(GL_MAX_COLOR_ATTACHMENTS)
    } else {
        1
    };
    let max_cs = if ctx.version.at_least(4, 3) {
        fx.get_int(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS)
    } else {
        0
    };
    let _ = fx.wgl().drain_gl_errors();

    let summary = format!(
        "GL {}.{} ({}) | renderer={} | vendor={} | glsl={} | max_tex={} mrt={} cs_inv={} | dll={} (mesa_wgl={})",
        ctx.version.major,
        ctx.version.minor,
        ctx.profile,
        ctx.renderer,
        ctx.vendor,
        if ctx.glsl_version.is_empty() { "n/a" } else { &ctx.glsl_version },
        max_tex,
        max_mrt,
        max_cs,
        ctx.wgl.dll_path,
        ctx.wgl.is_mesa_standalone,
    );
    let metrics = TestMetrics { notes: summary, ..Default::default() };

    match kind {
        RendererKind::GdiGeneric => CaseOutcome::Fail {
            error: format!(
                "Microsoft GDI Generic software fallback active (GL {}); Zink opengl32.dll is NOT active (loaded: {})",
                ctx.version_str, ctx.wgl.dll_path
            ),
            metrics,
        },
        RendererKind::MesaSoftware => CaseOutcome::Fail {
            error: format!(
                "Mesa software rasterizer '{}' active instead of Zink/Helios (check GALLIUM_DRIVER=zink and vulkan-1.dll)",
                ctx.renderer
            ),
            metrics,
        },
        RendererKind::HardwareOrZink => {
            if !ctx.version.at_least(3, 3) {
                CaseOutcome::Fail {
                    error: format!("OpenGL version {}.{} < 3.3 on renderer '{}'", ctx.version.major, ctx.version.minor, ctx.renderer),
                    metrics,
                }
            } else {
                CaseOutcome::Pass(metrics)
            }
        }
    }
}

fn test_gl_fbo_shader_readback(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let fbo_w: u32 = 512;
        let fbo_h: u32 = 512;
        let (fbo, tex) = fx.create_fbo_rgba8(fbo_w, fbo_h)?;
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &TRI_VERTICES, GL_STATIC_DRAW);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (2 * size_of::<f32>()) as *const c_void);
        }

        let phase_loc = fx.uniform_loc(fx.prog_tri, "uPhase");
        let render_frame = |frame_idx: u64, phase: f32, bg: [f32; 3]| -> Vec<u8> {
            wd.beat("fbo_shader_readback", frame_idx);
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, fbo_w as GLsizei, fbo_h as GLsizei);
                (fx.wgl().gl_clear_color)(bg[0], bg[1], bg[2], 1.0);
                (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
                (gl.use_program)(fx.prog_tri);
                if phase_loc >= 0 {
                    (gl.uniform1f)(phase_loc, phase);
                }
                (gl.bind_vertex_array)(vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 3);
            }
            fx.read_fbo_rgba8(fbo, fbo_w, fbo_h)
        };

        let buf0 = render_frame(0, 0.15, [0.08, 0.12, 0.22]);
        let buf1 = render_frame(1, 1.35, [0.22, 0.09, 0.14]);
        unsafe {
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        fx.delete_buffers(&[vbo]);
        fx.delete_fbo_tex(fbo, tex);

        let c0 = inspect_packed_frame(&buf0, fbo_w, fbo_h);
        let c1 = inspect_packed_frame(&buf1, fbo_w, fbo_h);
        verify_frame_change(&c0, &c1, true)?;
        Ok(TestMetrics {
            frames: 2,
            crc32: Some(c1.crc32),
            unique_frames: 2,
            notes: format!("FBO 512x512 crc0=0x{:08X} crc1=0x{:08X}", c0.crc32, c1.crc32),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_fbo_shader_readback", res)
}

fn test_stress_vbo_churn_300(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        let quad: [f32; 24] = [
            -1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 0.0, 1.0,
        ];
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 16, 16);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
        }
        let loc_col = fx.uniform_loc(fx.prog_solid, "uColor");
        for i in 0..300u32 {
            wd.beat("vbo_churn_300", i as u64);
            let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &quad, GL_STREAM_DRAW);
            unsafe {
                (gl.bind_vertex_array)(vao);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
                (gl.enable_vertex_attrib_array)(0);
                (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
                (gl.enable_vertex_attrib_array)(1);
                (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);
                (gl.uniform4f)(loc_col, ((i % 200) + 30) as f32 / 255.0, 140.0 / 255.0, 90.0 / 255.0, 1.0);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
                (gl.bind_buffer)(GL_ARRAY_BUFFER, 0);
                (gl.delete_buffers)(1, &vbo);
            }
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        unsafe {
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        fx.delete_fbo_tex(fbo, tex);
        // i=299 -> (299%200)+30 = 129
        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [129, 140, 90, 255], 1)?;
        Ok(TestMetrics { frames: 300, crc32: Some(crc), notes: "300x VBO create+draw+delete zero errors".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_vbo_churn_300", res)
}

fn test_stress_fbo_tex_churn_300(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let mut last_px = Vec::new();
        for i in 0..300u32 {
            wd.beat("fbo_tex_churn_300", i as u64);
            let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
            }
            fx.draw_solid_quad(60.0 / 255.0, ((i % 180) + 40) as f32 / 255.0, 210.0 / 255.0, 1.0, 0.0);
            if i == 299 {
                last_px = fx.read_fbo_rgba8(fbo, 16, 16);
            }
            fx.delete_fbo_tex(fbo, tex);
        }
        // i=299 -> (299%180)+40 = 159
        let crc = verify_rgba8_solid(&last_px, 16, 16, 16 * 4, [60, 159, 210, 255], 1)?;
        Ok(TestMetrics { frames: 300, crc32: Some(crc), notes: "300x FBO+Texture create+draw+delete".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_fbo_tex_churn_300", res)
}

fn test_stress_program_churn_100(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 16, 16);
        }
        for i in 0..100u32 {
            wd.beat("program_churn_100", i as u64);
            let fs = format!(
                "#version 330 core\nout vec4 FragColor;\nvoid main() {{ FragColor = vec4({:.6}, 0.5, 0.25, 1.0); }}\n",
                ((i * 2 + 20) as f32) / 255.0
            );
            let prog = match gl.build_program(QUAD_VS_330, &fs) {
                Ok(p) => p,
                Err(e) => { fx.delete_fbo_tex(fbo, tex); return Err(format!("iter {i}: {e}")); }
            };
            unsafe {
                (gl.use_program)(prog);
                (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
                (gl.use_program)(0);
                (gl.delete_program)(prog);
            }
        }
        let px = fx.read_fbo_rgba8(fbo, 16, 16);
        fx.delete_fbo_tex(fbo, tex);
        // i=99 -> 99*2+20 = 218
        let crc = verify_rgba8_solid(&px, 16, 16, 16 * 4, [218, 128, 64, 255], 2)?;
        Ok(TestMetrics { frames: 100, crc32: Some(crc), notes: "100x compile+link+draw+delete program churn".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_program_churn_100", res)
}

fn test_stress_mixed_resource_churn_300(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let mut last_px = Vec::new();
        for i in 0..300u32 {
            wd.beat("mixed_churn_300", i as u64);
            let (fbo, fbo_tex) = fx.create_fbo_rgba8(16, 16)?;
            let mut src_tex: GLuint = 0;
            let mut samp: GLuint = 0;
            let col = [((i * 3) % 240) as u8, ((i * 5 + 30) % 240) as u8, 180u8, 255u8];
            let data = col.repeat(16 * 16);
            unsafe {
                (fx.wgl().gl_gen_textures)(1, &mut src_tex);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
                (fx.wgl().gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, data.as_ptr() as *const c_void);
                (gl.gen_samplers)(1, &mut samp);
                (gl.sampler_parameteri)(samp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                (gl.sampler_parameteri)(samp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                (gl.bind_sampler)(0, samp);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
            }
            fx.draw_textured_quad(src_tex);
            let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
            if i == 299 {
                last_px = fx.read_fbo_rgba8(fbo, 16, 16);
            }
            unsafe {
                if !sync.is_null() { (gl.delete_sync)(sync); }
                (gl.bind_sampler)(0, 0);
                (gl.delete_samplers)(1, &samp);
            }
            fx.delete_textures(&[src_tex]);
            fx.delete_fbo_tex(fbo, fbo_tex);
        }
        // i=299 -> (897%240)=177, (1525%240)=85
        let crc = verify_rgba8_solid(&last_px, 16, 16, 16 * 4, [177, 85, 180, 255], 1)?;
        Ok(TestMetrics { frames: 300, crc32: Some(crc), notes: "300x FBO+Tex+Sampler+Sync churn".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_mixed_resource_churn_300", res)
}

fn test_stress_200_draw_burst_fbo(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(128, 128)?;
        let run_burst = |pass_idx: u64| -> Vec<u8> {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 128, 128);
                (fx.wgl().gl_clear_color)(0.05, 0.05, 0.05, 1.0);
                (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
                (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            }
            for d in 0..200u32 {
                if d % 25 == 0 {
                    wd.beat("draw_burst_200", pass_idx * 200 + d as u64);
                }
                let x = ((d * 17) % 120) as GLint;
                let y = ((d * 29) % 120) as GLint;
                unsafe { (fx.wgl().gl_scissor)(x, y, 8, 8); }
                fx.draw_solid_quad(
                    ((d * 11 + 40) % 250) as f32 / 255.0,
                    ((d * 19 + 60) % 250) as f32 / 255.0,
                    ((d * 31 + 80) % 250) as f32 / 255.0,
                    1.0,
                    0.0,
                );
            }
            unsafe { (fx.wgl().gl_disable)(GL_SCISSOR_TEST); }
            fx.read_fbo_rgba8(fbo, 128, 128)
        };
        let px_a = run_burst(0);
        let px_b = run_burst(1);
        fx.delete_fbo_tex(fbo, tex);
        let fa = inspect_packed_frame(&px_a, 128, 128);
        let fb = inspect_packed_frame(&px_b, 128, 128);
        verify_non_blank(&fa)?;
        if fa.crc32 != fb.crc32 {
            return Err(format!("200-draw burst non-deterministic: 0x{:08X} != 0x{:08X}", fa.crc32, fb.crc32));
        }
        Ok(TestMetrics { frames: 200, crc32: Some(fa.crc32), notes: "200-draw burst deterministic CRC32".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_200_draw_burst_fbo", res)
}

fn test_stress_compute_burst_100(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] + 3u; }
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 2048;
        let init: Vec<u32> = (0..N as u32).collect();
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &init, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
        }
        for i in 0..100u32 {
            wd.beat("compute_burst_100", i as u64);
            unsafe {
                dispatch((N / 64) as GLuint, 1, 1);
                barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
        }
        unsafe {
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let expected: Vec<u32> = (0..N as u32).map(|i| i + 300).collect();
        let crc = crate::crc::verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 100, crc32: Some(crc), notes: "100 chained compute dispatches exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_compute_burst_100", res)
}

fn test_stress_state_thrash_100(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        for i in 0..100u32 {
            wd.beat("state_thrash_100", i as u64);
            unsafe {
                if i % 2 == 0 { (fx.wgl().gl_enable)(GL_BLEND); } else { (fx.wgl().gl_disable)(GL_BLEND); }
                if i % 3 == 0 { (fx.wgl().gl_enable)(GL_CULL_FACE); } else { (fx.wgl().gl_disable)(GL_CULL_FACE); }
                if i % 5 == 0 {
                    (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
                    (fx.wgl().gl_scissor)(0, 0, 32, 32);
                } else {
                    (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
                }
                (fx.wgl().gl_polygon_mode)(GL_FRONT_AND_BACK, if i % 7 == 0 { GL_LINE } else { GL_FILL });
            }
            fx.draw_solid_quad(0.2, 0.5, 0.8, 1.0, 0.0);
        }
        // Final known clean state pass
        fx.reset_state();
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(120.0 / 255.0, 180.0 / 255.0, 240.0 / 255.0, 1.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [120, 180, 240, 255], 1)?;
        Ok(TestMetrics { frames: 100, crc32: Some(crc), notes: "100x pipeline state thrash clean".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_stress_state_thrash_100", res)
}

// ---------------------------------------------------------------------------
// Standalone WSI & Present Tests (7)
// ---------------------------------------------------------------------------
struct SimpleTriRenderer {
    gl: GlProcs,
    prog: GLuint,
    vao: GLuint,
    vbo: GLuint,
    phase_loc: GLint,
}

impl SimpleTriRenderer {
    fn new(ctx: &GlContext) -> Result<Self, String> {
        let gl = GlProcs::load(ctx.wgl)?;
        let prog = gl.build_program(TRI_VS_330, TRI_FS_330)?;
        let mut vao: GLuint = 0;
        let mut vbo: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.gen_buffers)(1, &mut vbo);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.buffer_data)(
                GL_ARRAY_BUFFER,
                size_of::<[f32; 15]>() as GLsizeiptr,
                TRI_VERTICES.as_ptr() as *const c_void,
                GL_STATIC_DRAW,
            );
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (2 * size_of::<f32>()) as *const c_void);
        }
        let phase_loc = unsafe { (gl.get_uniform_location)(prog, c"uPhase".as_ptr()) };
        Ok(Self { gl, prog, vao, vbo, phase_loc })
    }

    fn draw(&self, wgl: &WglLib, w: u32, h: u32, phase: f32) {
        let r = 0.12 + 0.25 * phase.sin().abs();
        let g = 0.12 + 0.25 * (phase + 2.09).sin().abs();
        let b = 0.16 + 0.25 * (phase + 4.18).sin().abs();
        unsafe {
            (self.gl.bind_framebuffer)(GL_FRAMEBUFFER, 0);
            (wgl.gl_viewport)(0, 0, w as GLsizei, h as GLsizei);
            (wgl.gl_clear_color)(r, g, b, 1.0);
            (wgl.gl_clear)(GL_COLOR_BUFFER_BIT);
            (self.gl.use_program)(self.prog);
            if self.phase_loc >= 0 {
                (self.gl.uniform1f)(self.phase_loc, phase);
            }
            (self.gl.bind_vertex_array)(self.vao);
            (wgl.gl_draw_arrays)(GL_TRIANGLES, 0, 3);
        }
    }

    fn destroy(self) {
        unsafe {
            (self.gl.bind_vertex_array)(0);
            (self.gl.use_program)(0);
            (self.gl.delete_buffers)(1, &self.vbo);
            (self.gl.delete_vertex_arrays)(1, &self.vao);
            (self.gl.delete_program)(self.prog);
        }
    }
}

fn test_gl_swap_buffers_present(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let mut ctx = match GlContext::create("Helios GL SwapBuffers Present", 640, 360, false, wd) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.is_windowed() {
        return CaseOutcome::Skip("OpenGL windowed SwapBuffers test requires X11 DISPLAY on Linux".to_string());
    }
    let _ = ctx.set_swap_interval(0);
    let tri = if ctx.version.at_least(3, 3) {
        SimpleTriRenderer::new(&ctx).ok()
    } else {
        None
    };

    let mut frame_times = Vec::with_capacity(30);
    let mut present_err = None;
    for f in 0..30u32 {
        if !ctx.win.pump_messages() {
            break;
        }
        let t0 = Instant::now();
        let phase = f as f32 * 0.12;
        wd.beat("swap_present", f as u64);
        if let Some(ref r) = tri {
            r.draw(ctx.wgl, ctx.win.width(), ctx.win.height(), phase);
        } else {
            draw_gl11_frame(ctx.wgl, ctx.win.width(), ctx.win.height(), phase);
        }
        if let Err(e) = ctx.swap_buffers() {
            present_err = Some(format!("frame {f}: {e}"));
            break;
        }
        frame_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    unsafe { (ctx.wgl.gl_finish)(); }
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri {
        r.destroy();
    }

    let (fps, p50, p99) = compute_frame_stats(&frame_times);
    let metrics = TestMetrics {
        frames: frame_times.len() as u64,
        fps,
        p50_ms: p50,
        p99_ms: p99,
        unique_frames: frame_times.len() as u32,
        notes: format!("640x360 SwapBuffers x{} | {}", frame_times.len(), ctx.renderer),
        ..Default::default()
    };
    if let Some(e) = present_err {
        return CaseOutcome::Fail { error: e, metrics };
    }
    if let Some(code) = gl_err {
        return CaseOutcome::Fail { error: format!("GL error 0x{code:04X}"), metrics };
    }
    CaseOutcome::Pass(metrics)
}

fn test_gl_resize_stress(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    const MATRIX: [(u32, u32); 6] = [
        (320, 240),
        (640, 360),
        (800, 600),
        (1280, 720),
        (1024, 768),
        (640, 480),
    ];
    let mut ctx = match GlContext::create("Helios GL Resize Stress", MATRIX[0].0, MATRIX[0].1, false, wd) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.is_windowed() {
        return CaseOutcome::Skip("OpenGL windowed resize stress requires X11 DISPLAY on Linux".to_string());
    }
    let _ = ctx.set_swap_interval(0);
    let tri = if ctx.version.at_least(3, 3) {
        match SimpleTriRenderer::new(&ctx) {
            Ok(r) => Some(r),
            Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
        }
    } else {
        None
    };

    let mut frames_done = 0u64;
    let mut crc_acc = 0u32;
    let mut err_opt: Option<String> = None;
    for (idx, &(w, h)) in MATRIX.iter().enumerate() {
        wd.beat("resize_matrix", idx as u64);
        if idx > 0 {
            if let Err(e) = ctx.win.resize(w, h) {
                err_opt = Some(format!("resize to {w}x{h} failed: {e}"));
                break;
            }
        }
        ctx.win.pump_messages();
        for f in 0..4u32 {
            let phase = (idx as f32) * 0.7 + (f as f32) * 0.15;
            if let Some(ref r) = tri {
                r.draw(ctx.wgl, w, h, phase);
            } else {
                draw_gl11_frame(ctx.wgl, w, h, phase);
            }
            if f == 3 {
                // Readback a 64x64 patch from the backbuffer before SwapBuffers to confirm live rendering
                let rw = w.min(64);
                let rh = h.min(64);
                let mut patch = vec![0u8; (rw * rh * 4) as usize];
                unsafe {
                    (ctx.wgl.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
                    if let Some(rb) = ctx.wgl.gl_read_buffer {
                        rb(GL_BACK);
                    }
                    (ctx.wgl.gl_finish)();
                    (ctx.wgl.gl_read_pixels)(
                        ((w - rw) / 2) as GLint,
                        ((h - rh) / 2) as GLint,
                        rw as GLsizei,
                        rh as GLsizei,
                        GL_RGBA,
                        GL_UNSIGNED_BYTE,
                        patch.as_mut_ptr() as *mut c_void,
                    );
                }
                let check = inspect_packed_frame(&patch, rw, rh);
                if !check.non_zero {
                    err_opt = Some(format!("blank backbuffer patch at {w}x{h}"));
                    break;
                }
                crc_acc ^= check.crc32;
            }
            if let Err(e) = ctx.swap_buffers() {
                err_opt = Some(format!("SwapBuffers at {w}x{h} frame {f}: {e}"));
                break;
            }
            frames_done += 1;
        }
        if err_opt.is_some() {
            break;
        }
    }
    unsafe { (ctx.wgl.gl_finish)(); }
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri {
        r.destroy();
    }
    let metrics = TestMetrics {
        frames: frames_done,
        crc32: Some(crc_acc),
        notes: format!("6-res matrix (320x240..1280x720) x4 frames ({frames_done} total)"),
        ..Default::default()
    };
    if let Some(e) = err_opt {
        return CaseOutcome::Fail { error: e, metrics };
    }
    if let Some(code) = gl_err {
        return CaseOutcome::Fail { error: format!("GL error during resize stress: 0x{code:04X}"), metrics };
    }
    CaseOutcome::Pass(metrics)
}

fn test_wsi_resize_oscillate_12x(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let mut ctx = match GlContext::create("Helios GL Resize Oscillate", 320, 240, false, wd) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.is_windowed() {
        return CaseOutcome::Skip("OpenGL windowed resize oscillate requires X11 DISPLAY on Linux".to_string());
    }
    let _ = ctx.set_swap_interval(0);
    let tri = if ctx.version.at_least(3, 3) { SimpleTriRenderer::new(&ctx).ok() } else { None };
    let mut err_opt = None;
    for step in 0..12u32 {
        wd.beat("resize_osc", step as u64);
        let (w, h) = if step % 2 == 0 { (320, 240) } else { (1024, 576) };
        if let Err(e) = ctx.win.resize(w, h) {
            err_opt = Some(format!("step {step} resize {w}x{h}: {e}"));
            break;
        }
        ctx.win.pump_messages();
        if let Some(ref r) = tri {
            r.draw(ctx.wgl, w, h, step as f32 * 0.4);
        } else {
            draw_gl11_frame(ctx.wgl, w, h, step as f32 * 0.4);
        }
        if let Err(e) = ctx.swap_buffers() {
            err_opt = Some(format!("step {step} swap: {e}"));
            break;
        }
    }
    unsafe { (ctx.wgl.gl_finish)(); }
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri { r.destroy(); }
    let metrics = TestMetrics { frames: 12, notes: "12x rapid 320x240 <-> 1024x576 resize".into(), ..Default::default() };
    if let Some(e) = err_opt { return CaseOutcome::Fail { error: e, metrics }; }
    if let Some(c) = gl_err { return CaseOutcome::Fail { error: format!("GL error 0x{c:04X}"), metrics }; }
    CaseOutcome::Pass(metrics)
}

fn test_wsi_context_churn_5x(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let mut first_renderer: Option<String> = None;
    let mut crc_acc = 0u32;
    for i in 0..5u32 {
        wd.beat("wgl_ctx_churn_5x", i as u64);
        let fx = match GlFixture::create(wd) {
            Ok(f) => f,
            Err(e) => return CaseOutcome::Fail { error: format!("cycle {i}: {e}"), metrics: TestMetrics::default() },
        };
        if let Some(ref prev) = first_renderer {
            if *prev != fx.ctx.renderer {
                return CaseOutcome::Fail {
                    error: format!("cycle {i}: renderer changed '{}' -> '{}'", prev, fx.ctx.renderer),
                    metrics: TestMetrics::default(),
                };
            }
        } else {
            first_renderer = Some(fx.ctx.renderer.clone());
        }
        if fx.ctx.version.at_least(3, 3) {
            let (fbo, tex) = match fx.create_fbo_rgba8(32, 32) {
                Ok(v) => v,
                Err(e) => return CaseOutcome::Fail { error: format!("cycle {i}: {e}"), metrics: TestMetrics::default() },
            };
            unsafe {
                (fx.gl.as_ref().unwrap().bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 32, 32);
            }
            let exp = [((i * 45 + 30) % 250) as u8, 150, 90, 255];
            fx.draw_solid_quad(exp[0] as f32 / 255.0, exp[1] as f32 / 255.0, exp[2] as f32 / 255.0, 1.0, 0.0);
            let px = fx.read_fbo_rgba8(fbo, 32, 32);
            fx.delete_fbo_tex(fbo, tex);
            match verify_rgba8_solid(&px, 32, 32, 32 * 4, exp, 1) {
                Ok(c) => crc_acc ^= c,
                Err(e) => return CaseOutcome::Fail { error: format!("cycle {i}: {e}"), metrics: TestMetrics::default() },
            }
        }
        if let Err(e) = fx.ctx.swap_buffers() {
            return CaseOutcome::Fail { error: format!("cycle {i}: {e}"), metrics: TestMetrics::default() };
        }
        if let Some(code) = fx.wgl().drain_gl_errors() {
            return CaseOutcome::Fail { error: format!("cycle {i}: GL error 0x{code:04X}"), metrics: TestMetrics::default() };
        }
        drop(fx);
    }
    CaseOutcome::Pass(TestMetrics {
        frames: 5,
        crc32: Some(crc_acc),
        notes: format!("5x sequential WGL create/render/destroy ({})", first_renderer.unwrap_or_default()),
        ..Default::default()
    })
}

fn test_wsi_swap_interval_toggle(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let mut ctx = match GlContext::create("Helios GL SwapInterval", 320, 240, false, wd) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.is_windowed() {
        return CaseOutcome::Skip("OpenGL SwapInterval test requires X11 DISPLAY on Linux".to_string());
    }
    if !ctx.has_swap_interval() {
        return CaseOutcome::Skip("swap interval control unavailable".to_string());
    }
    let tri = if ctx.version.at_least(3, 3) { SimpleTriRenderer::new(&ctx).ok() } else { None };
    let mut err_opt = None;
    for &(iv, count) in &[(0i32, 6u32), (1, 3), (0, 6)] {
        let _ = ctx.set_swap_interval(iv);
        for f in 0..count {
            wd.beat("swap_interval", f as u64);
            ctx.win.pump_messages();
            if let Some(ref r) = tri {
                r.draw(ctx.wgl, 320, 240, (f as f32) * 0.25 + iv as f32);
            } else {
                draw_gl11_frame(ctx.wgl, 320, 240, (f as f32) * 0.25);
            }
            if let Err(e) = ctx.swap_buffers() {
                err_opt = Some(format!("interval={iv} frame {f}: {e}"));
                break;
            }
        }
        if err_opt.is_some() { break; }
    }
    unsafe { (ctx.wgl.gl_finish)(); }
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri { r.destroy(); }
    let metrics = TestMetrics { frames: 15, notes: "wglSwapIntervalEXT 0->1->0 toggled".into(), ..Default::default() };
    if let Some(e) = err_opt { return CaseOutcome::Fail { error: e, metrics }; }
    if let Some(c) = gl_err { return CaseOutcome::Fail { error: format!("GL error 0x{c:04X}"), metrics }; }
    CaseOutcome::Pass(metrics)
}

fn test_wsi_backbuffer_readback(_cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let mut ctx = match GlContext::create("Helios GL Backbuffer Readback", 256, 256, false, wd) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.is_windowed() {
        return CaseOutcome::Skip("OpenGL GL_BACK readback requires X11 DISPLAY on Linux".to_string());
    }
    let tri = if ctx.version.at_least(3, 3) { SimpleTriRenderer::new(&ctx).ok() } else { None };
    let mut capture = |phase: f32| -> Result<Vec<u8>, String> {
        ctx.win.pump_messages();
        if let Some(ref r) = tri {
            r.draw(ctx.wgl, 256, 256, phase);
        } else {
            draw_gl11_frame(ctx.wgl, 256, 256, phase);
        }
        let mut buf = vec![0u8; 256 * 256 * 4];
        unsafe {
            (ctx.wgl.gl_pixel_storei)(GL_PACK_ALIGNMENT, 1);
            if let Some(rb) = ctx.wgl.gl_read_buffer {
                rb(GL_BACK);
            }
            (ctx.wgl.gl_finish)();
            (ctx.wgl.gl_read_pixels)(0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, buf.as_mut_ptr() as *mut c_void);
        }
        ctx.swap_buffers()?;
        Ok(buf)
    };
    wd.beat("backbuffer_readback", 0);
    let b0 = capture(0.2);
    wd.beat("backbuffer_readback", 1);
    let b1 = capture(1.5);
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri { r.destroy(); }
    let (b0, b1) = match (b0, b1) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    let c0 = inspect_packed_frame(&b0, 256, 256);
    let c1 = inspect_packed_frame(&b1, 256, 256);
    let metrics = TestMetrics {
        frames: 2,
        crc32: Some(c1.crc32),
        unique_frames: if c0.crc32 != c1.crc32 { 2 } else { 1 },
        notes: format!("GL_BACK 256x256 crc0=0x{:08X} crc1=0x{:08X}", c0.crc32, c1.crc32),
        ..Default::default()
    };
    if let Some(code) = gl_err {
        return CaseOutcome::Fail { error: format!("GL error 0x{code:04X}"), metrics };
    }
    match verify_frame_change(&c0, &c1, true) {
        Ok(()) => CaseOutcome::Pass(metrics),
        Err(e) => CaseOutcome::Fail { error: e, metrics },
    }
}

fn test_stress_swapbuffers_sustained(cfg: &SuiteConfig, wd: &WatchdogHandle) -> CaseOutcome {
    let target_frames = cfg.effective_frames(200);
    let mut ctx = match GlContext::create(
        "Helios GPU Suite - OpenGL Present Stress",
        cfg.width,
        cfg.height,
        cfg.fullscreen,
        wd,
    ) {
        Ok(c) => c,
        Err(e) => return CaseOutcome::Fail { error: e, metrics: TestMetrics::default() },
    };
    if !ctx.has_default_framebuffer() {
        return CaseOutcome::Skip("OpenGL present stress requires a window or pbuffer surface".to_string());
    }
    let vsync_off = ctx.set_swap_interval(0).unwrap_or(false);
    let use_core_33 = ctx.version.at_least(3, 3);
    let tri = if use_core_33 { SimpleTriRenderer::new(&ctx).ok() } else { None };

    let mut frame_times_ms = Vec::with_capacity(target_frames as usize);
    let mut present_error: Option<String> = None;
    for frame_idx in 0..target_frames {
        if !ctx.win.pump_messages() {
            break;
        }
        let frame_start = Instant::now();
        let phase = (frame_idx as f32) * 0.045;
        wd.beat("draw_frame", frame_idx as u64);
        let w = ctx.win.width();
        let h = ctx.win.height();
        if let Some(ref r) = tri {
            r.draw(ctx.wgl, w, h, phase);
        } else {
            draw_gl11_frame(ctx.wgl, w, h, phase);
        }
        wd.beat("swap_buffers", frame_idx as u64);
        if let Err(e) = ctx.swap_buffers() {
            present_error = Some(format!("frame {frame_idx}: {e}"));
            break;
        }
        frame_times_ms.push(frame_start.elapsed().as_secs_f64() * 1000.0);
    }
    wd.beat("finish_present", frame_times_ms.len() as u64);
    unsafe { (ctx.wgl.gl_finish)(); }
    let gl_err = ctx.wgl.drain_gl_errors();
    if let Some(r) = tri { r.destroy(); }

    let (fps, p50_ms, p99_ms) = compute_frame_stats(&frame_times_ms);
    let mode_label = if use_core_33 { "GL33" } else { "GL11-fallback" };
    let metrics = TestMetrics {
        frames: frame_times_ms.len() as u64,
        fps,
        p50_ms,
        p99_ms,
        unique_frames: frame_times_ms.len() as u32,
        notes: format!(
            "{} {}x{} vsync_off={} | GL {}.{} | {}",
            mode_label,
            ctx.win.width(),
            ctx.win.height(),
            vsync_off,
            ctx.version.major,
            ctx.version.minor,
            ctx.renderer
        ),
        ..Default::default()
    };
    if let Some(err) = present_error {
        return CaseOutcome::Fail { error: err, metrics };
    }
    if let Some(err_code) = gl_err {
        return CaseOutcome::Fail { error: format!("OpenGL error during SwapBuffers stress: 0x{err_code:04X}"), metrics };
    }
    if frame_times_ms.is_empty() {
        return CaseOutcome::Fail { error: "zero frames presented".to_string(), metrics };
    }
    CaseOutcome::Pass(metrics)
}
