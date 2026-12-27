//! OpenGL 4.6 synchronization, memory barrier, and execution ordering tests
//! (`gl_sync_*`, `gl_order_*` — 28 tests).

#![cfg(any(windows, target_os = "linux"))]

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, verify_rgba8_solid, verify_u32_slice_eq};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

pub type FixtureTestFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;

pub const TESTS: &[(&str, FixtureTestFn)] = &[
    ("gl_sync_fence_single", test_sync_fence_single),
    ("gl_sync_fence_30x_sequential", test_sync_fence_30x_sequential),
    ("gl_sync_fence_timeout_zero", test_sync_fence_timeout_zero),
    ("gl_sync_wait_sync_server_side", test_sync_wait_sync_server_side),
    ("gl_sync_barrier_shader_storage", test_sync_barrier_shader_storage),
    ("gl_sync_barrier_shader_image_access", test_sync_barrier_shader_image_access),
    ("gl_sync_barrier_texture_fetch", test_sync_barrier_texture_fetch),
    ("gl_sync_barrier_buffer_update", test_sync_barrier_buffer_update),
    ("gl_sync_barrier_command_draw_indirect", test_sync_barrier_command_draw_indirect),
    ("gl_sync_barrier_command_dispatch_indirect", test_sync_barrier_command_dispatch_indirect),
    ("gl_sync_barrier_element_array", test_sync_barrier_element_array),
    ("gl_sync_barrier_framebuffer", test_sync_barrier_framebuffer),
    ("gl_sync_barrier_pixel_buffer_read", test_sync_barrier_pixel_buffer_read),
    ("gl_sync_barrier_pixel_buffer_upload", test_sync_barrier_pixel_buffer_upload),
    ("gl_sync_barrier_combined_chain", test_sync_barrier_combined_chain),
    ("gl_sync_finish_vs_flush_ordering", test_sync_finish_vs_flush_ordering),
    ("gl_sync_fence_multi_outstanding", test_sync_fence_multi_outstanding),
    ("gl_sync_barrier_vertex_attrib_array", test_sync_barrier_vertex_attrib_array),
    ("gl_sync_barrier_uniform", test_sync_barrier_uniform),
    ("gl_order_pbo_async_readback_ring", test_order_pbo_async_readback_ring),
    ("gl_order_pbo_async_upload_ring", test_order_pbo_async_upload_ring),
    ("gl_order_fbo_pingpong_12_passes", test_order_fbo_pingpong_12_passes),
    ("gl_order_copy_buffer_raw_10hop", test_order_copy_buffer_raw_10hop),
    ("gl_order_copy_buffer_waw_16_overwrites", test_order_copy_buffer_waw_16_overwrites),
    ("gl_order_copy_buffer_subrange_offsets", test_order_copy_buffer_subrange_offsets),
    ("gl_order_fbo_waw_rapid_clear_draw", test_order_fbo_waw_rapid_clear_draw),
    ("gl_order_tex_subimage_waw_updates", test_order_tex_subimage_waw_updates),
    ("gl_order_ssbo_pingpong_8_dispatches", test_order_ssbo_pingpong_8_dispatches),
];

fn wait_fence_ok(gl: &GlProcs, sync: GLsync, timeout_ns: u64) -> Result<GLenum, String> {
    if sync.is_null() {
        return Err("glFenceSync returned null".to_string());
    }
    let status = unsafe { (gl.client_wait_sync)(sync, GL_SYNC_FLUSH_COMMANDS_BIT, timeout_ns) };
    if status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED {
        return Err(format!("glClientWaitSync failed with status=0x{status:04X}"));
    }
    Ok(status)
}

// 1. gl_sync_fence_single
fn test_sync_fence_single(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("fence_single", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(40.0 / 255.0, 120.0 / 255.0, 200.0 / 255.0, 1.0, 0.0);
        let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
        let status = wait_fence_ok(gl, sync, 2_000_000_000);
        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
        }
        let status = status?;
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [40, 120, 200, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("fence status=0x{status:04X}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_fence_single", res)
}

// 2. gl_sync_fence_30x_sequential
fn test_sync_fence_30x_sequential(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        for i in 0..30u32 {
            wd.beat("fence_30x", i as u64);
            let r = (i * 8 + 10) as f32 / 255.0;
            let g = (250 - i * 6) as f32 / 255.0;
            fx.draw_solid_quad(r, g, 90.0 / 255.0, 1.0, 0.0);
            let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
            let wait_res = wait_fence_ok(gl, sync, 2_000_000_000);
            unsafe {
                if !sync.is_null() {
                    (gl.delete_sync)(sync);
                }
            }
            if let Err(e) = wait_res {
                fx.delete_fbo_tex(fbo, tex);
                return Err(format!("iter {i}: {e}"));
            }
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [242, 76, 90, 255], 1)?;
        Ok(TestMetrics {
            frames: 30,
            crc32: Some(crc),
            notes: "30 sequential fences signaled".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_fence_30x_sequential", res)
}

// 3. gl_sync_fence_timeout_zero
fn test_sync_fence_timeout_zero(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("fence_timeout_zero", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Out { uint d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint v = i;
    for (int k = 0; k < 16; ++k) { v = v * 3u + 1u; }
    d[i] = v;
}
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 4096;
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        }
        let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
        unsafe {
            (fx.wgl().gl_flush)();
        }
        let s0 = if sync.is_null() {
            GL_WAIT_FAILED
        } else {
            unsafe { (gl.client_wait_sync)(sync, 0, 0) }
        };
        let valid_s0 = s0 == GL_TIMEOUT_EXPIRED
            || s0 == GL_ALREADY_SIGNALED
            || s0 == GL_CONDITION_SATISFIED;
        let final_wait = if valid_s0 && s0 == GL_TIMEOUT_EXPIRED {
            wait_fence_ok(gl, sync, 2_000_000_000)
        } else if valid_s0 {
            Ok(s0)
        } else {
            Err(format!("timeout=0 returned invalid status 0x{s0:04X}"))
        };
        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
            (gl.delete_program)(prog);
        }
        final_wait?;
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let expected: Vec<u32> = (0..N as u32)
            .map(|mut v| {
                for _ in 0..16 {
                    v = v.wrapping_mul(3).wrapping_add(1);
                }
                v
            })
            .collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: format!("timeout=0 status=0x{s0:04X}"),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_fence_timeout_zero", res)
}

// 4. gl_sync_wait_sync_server_side
fn test_sync_wait_sync_server_side(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("wait_sync_server", 0);
        const CS1: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = i * 3u + 5u; }
"#;
        const CS2: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] + 100u; }
"#;
        let p1 = gl.build_compute(CS1)?;
        let p2 = match gl.build_compute(CS2) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(p1); }
                return Err(e);
            }
        };
        const N: usize = 2048;
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(p1);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            let sync = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            (fx.wgl().gl_flush)();
            if !sync.is_null() {
                (gl.wait_sync)(sync, 0, GL_TIMEOUT_IGNORED);
            }
            (gl.use_program)(p2);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
            (gl.delete_program)(p1);
            (gl.delete_program)(p2);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let expected: Vec<u32> = (0..N as u32).map(|i| i * 3 + 105).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "glWaitSync server-side barrier verified".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_wait_sync_server_side", res)
}

// 5. gl_sync_barrier_shader_storage
fn test_sync_barrier_shader_storage(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_ssbo", 0);
        const CS1: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = i * 3u + 7u; }
"#;
        const CS2: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] * 5u + 11u; }
"#;
        let p1 = gl.build_compute(CS1)?;
        let p2 = match gl.build_compute(CS2) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(p1); }
                return Err(e);
            }
        };
        const N: usize = 4096;
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(p1);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            (gl.use_program)(p2);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(p1);
            (gl.delete_program)(p2);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let expected: Vec<u32> = (0..N as u32)
            .map(|i| (i.wrapping_mul(3).wrapping_add(7)).wrapping_mul(5).wrapping_add(11))
            .collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_SHADER_STORAGE_BARRIER_BIT CS1->CS2".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_shader_storage", res)
}

// 6. gl_sync_barrier_shader_image_access
fn test_sync_barrier_shader_image_access(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("barrier_image", 0);
        const CS_WRITE: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) writeonly uniform image2D uImg;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec4 c = vec4(float(p.x * 3 + 1) / 255.0, float(p.y * 3 + 2) / 255.0, 180.0 / 255.0, 1.0);
    imageStore(uImg, p, c);
}
"#;
        const CS_READ: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) readonly uniform image2D uImg;
layout(std430, binding = 0) buffer Out { uint outPx[]; };
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec4 c = imageLoad(uImg, p);
    uint r = uint(floor(c.r * 255.0 + 0.5));
    uint g = uint(floor(c.g * 255.0 + 0.5));
    uint b = uint(floor(c.b * 255.0 + 0.5));
    uint a = uint(floor(c.a * 255.0 + 0.5));
    outPx[p.y * 64 + p.x] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
"#;
        let pw = gl.build_compute(CS_WRITE)?;
        let pr = match gl.build_compute(CS_READ) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(pw); }
                return Err(e);
            }
        };
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 64, 64);
        }
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, 64 * 64 * 4, GL_DYNAMIC_COPY);
        unsafe {
            bind_img(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(pw);
            dispatch(8, 8, 1);
            barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

            bind_img(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8 as GLenum);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(pr);
            dispatch(8, 8, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(pw);
            (gl.delete_program)(pr);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, 64 * 64);
        fx.delete_buffers(&[ssbo]);
        fx.delete_textures(&[tex]);
        let mut expected = Vec::with_capacity(64 * 64);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let r = x * 3 + 1;
                let g = y * 3 + 2;
                let b = 180u32;
                let a = 255u32;
                expected.push(r | (g << 8) | (b << 16) | (a << 24));
            }
        }
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_SHADER_IMAGE_ACCESS_BARRIER_BIT 64x64 imageStore->imageLoad".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_shader_image_access", res)
}

// 7. gl_sync_barrier_texture_fetch
fn test_sync_barrier_texture_fetch(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("barrier_tex_fetch", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) writeonly uniform image2D uImg;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageStore(uImg, p, vec4(float(p.x * 4) / 255.0, float(p.y * 4) / 255.0, 200.0 / 255.0, 1.0));
}
"#;
        let cs_prog = gl.build_compute(CS)?;
        let mut src_tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut src_tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 64, 64);
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            bind_img(0, src_tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(cs_prog);
            dispatch(8, 8, 1);
            barrier(GL_TEXTURE_FETCH_BARRIER_BIT);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
        }
        fx.draw_textured_quad(src_tex);
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        unsafe {
            (gl.delete_program)(cs_prog);
        }
        fx.delete_fbo_tex(fbo, fbo_tex);
        fx.delete_textures(&[src_tex]);
        check_pixel_rgba8("corner(0,0)", sample_rgba8(&px, 64, 0, 0), [0, 0, 200, 255], 1)?;
        check_pixel_rgba8("mid(32,16)", sample_rgba8(&px, 64, 32, 16), [128, 64, 200, 255], 1)?;
        check_pixel_rgba8("far(63,63)", sample_rgba8(&px, 64, 63, 63), [252, 252, 200, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "GL_TEXTURE_FETCH_BARRIER_BIT CS->FS sample".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_texture_fetch", res)
}

// 8. gl_sync_barrier_buffer_update
fn test_sync_barrier_buffer_update(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_buf_update", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = (i ^ 0x5A5Au) + 19u; }
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 4096;
        let src = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        let dst = fx.create_empty_buffer(GL_COPY_WRITE_BUFFER, N * 4, GL_DYNAMIC_READ);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, src);
            (gl.use_program)(prog);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);

            (gl.bind_buffer)(GL_COPY_READ_BUFFER, src);
            (gl.bind_buffer)(GL_COPY_WRITE_BUFFER, dst);
            (gl.copy_buffer_sub_data)(
                GL_COPY_READ_BUFFER,
                GL_COPY_WRITE_BUFFER,
                0,
                0,
                (N * 4) as GLsizeiptr,
            );
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_COPY_WRITE_BUFFER, dst, N);
        fx.delete_buffers(&[src, dst]);
        let expected: Vec<u32> = (0..N as u32).map(|i| (i ^ 0x5A5A) + 19).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_BUFFER_UPDATE_BARRIER_BIT CS->CopyBufferSubData".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_buffer_update", res)
}

// 9. gl_sync_barrier_command_draw_indirect
fn test_sync_barrier_command_draw_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let Some(draw_indirect) = gl.draw_arrays_indirect else {
        return CaseOutcome::Skip("glDrawArraysIndirect unavailable".to_string());
    };
    let res = (|| {
        wd.beat("barrier_cmd_draw", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Cmd {
    uint count;
    uint instanceCount;
    uint first;
    uint baseInstance;
};
void main() {
    count = 6u;
    instanceCount = 1u;
    first = 0u;
    baseInstance = 0u;
}
"#;
        let prog = gl.build_compute(CS)?;
        let cmd_buf = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0u32; 4], GL_DYNAMIC_COPY);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let loc_color = fx.uniform_loc(fx.prog_solid, "uColor");
        let loc_z = fx.uniform_loc(fx.prog_solid, "uZ");
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, cmd_buf);
            (gl.use_program)(prog);
            dispatch(1, 1, 1);
            barrier(GL_COMMAND_BARRIER_BIT);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(loc_color, 80.0 / 255.0, 200.0 / 255.0, 120.0 / 255.0, 1.0);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, cmd_buf);
            draw_indirect(GL_TRIANGLES, ptr::null());
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[cmd_buf]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [80, 200, 120, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_COMMAND_BARRIER_BIT CS->DrawArraysIndirect".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_command_draw_indirect", res)
}

// 10. gl_sync_barrier_command_dispatch_indirect
fn test_sync_barrier_command_dispatch_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let Some(dispatch_indirect) = gl.dispatch_compute_indirect else {
        return CaseOutcome::Skip("glDispatchComputeIndirect unavailable".to_string());
    };
    let res = (|| {
        wd.beat("barrier_cmd_dispatch", 0);
        const CS_CMD: &str = r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Cmd { uint x; uint y; uint z; };
void main() { x = 64u; y = 1u; z = 1u; }
"#;
        const CS_WORK: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 1) buffer Out { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = i * 11u + 3u; }
"#;
        let p_cmd = gl.build_compute(CS_CMD)?;
        let p_work = match gl.build_compute(CS_WORK) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(p_cmd); }
                return Err(e);
            }
        };
        const N: usize = 4096;
        let cmd_buf = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0u32; 3], GL_DYNAMIC_COPY);
        let out_buf = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &vec![0u32; N], GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, cmd_buf);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, out_buf);
            (gl.use_program)(p_cmd);
            dispatch(1, 1, 1);
            barrier(GL_COMMAND_BARRIER_BIT);

            (gl.bind_buffer)(GL_DISPATCH_INDIRECT_BUFFER, cmd_buf);
            (gl.use_program)(p_work);
            dispatch_indirect(0);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(p_cmd);
            (gl.delete_program)(p_work);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, out_buf, N);
        fx.delete_buffers(&[cmd_buf, out_buf]);
        let expected: Vec<u32> = (0..N as u32).map(|i| i * 11 + 3).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_COMMAND_BARRIER_BIT CS->DispatchComputeIndirect".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_command_dispatch_indirect", res)
}

// 11. gl_sync_barrier_element_array
fn test_sync_barrier_element_array(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_ebo", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Idx { uint idx[6]; };
void main() {
    idx[0] = 0u; idx[1] = 1u; idx[2] = 2u;
    idx[3] = 0u; idx[4] = 2u; idx[5] = 3u;
}
"#;
        let prog = gl.build_compute(CS)?;
        let verts: [f32; 16] = [
            -1.0, -1.0, 0.0, 0.0,
            1.0, -1.0, 1.0, 0.0,
            1.0, 1.0, 1.0, 1.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0u32; 6], GL_DYNAMIC_COPY);
        let mut vao: GLuint = 0;
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let loc_color = fx.uniform_loc(fx.prog_solid, "uColor");
        let loc_z = fx.uniform_loc(fx.prog_solid, "uZ");
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ebo);
            (gl.use_program)(prog);
            dispatch(1, 1, 1);
            barrier(GL_ELEMENT_ARRAY_BARRIER_BIT);

            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            let stride = (4 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(
                1,
                2,
                GL_FLOAT,
                GL_FALSE,
                stride,
                (2 * size_of::<f32>()) as *const c_void,
            );

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(loc_color, 190.0 / 255.0, 60.0 / 255.0, 150.0 / 255.0, 1.0);
            (gl.uniform1f)(loc_z, 0.0);
            (fx.wgl().gl_draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_INT, ptr::null());

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo, ebo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [190, 60, 150, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_ELEMENT_ARRAY_BARRIER_BIT CS->DrawElements".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_element_array", res)
}

// 12. gl_sync_barrier_framebuffer
fn test_sync_barrier_framebuffer(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, _dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_fbo", 0);
        const FS_ADD: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 FragColor;
void main() {
    vec4 c = texture(uTex, vUv);
    FragColor = vec4(c.rgb + vec3(40.0/255.0), 1.0);
}
"#;
        let prog_add = gl.build_program(QUAD_VS_330, FS_ADD)?;
        let (fbo1, tex1) = fx.create_fbo_rgba8(32, 32)?;
        let (fbo2, tex2) = match fx.create_fbo_rgba8(32, 32) {
            Ok(v) => v,
            Err(e) => {
                fx.delete_fbo_tex(fbo1, tex1);
                unsafe { (gl.delete_program)(prog_add); }
                return Err(e);
            }
        };
        let loc_tex = fx.uniform_loc(prog_add, "uTex");
        let loc_z = fx.uniform_loc(prog_add, "uZ");
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo1);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(60.0 / 255.0, 100.0 / 255.0, 140.0 / 255.0, 1.0, 0.0);
        unsafe {
            barrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo2);
            (gl.use_program)(prog_add);
            (gl.active_texture)(GL_TEXTURE0);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex1);
            (gl.uniform1i)(loc_tex, 0);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog_add);
        }
        let px = fx.read_fbo_rgba8(fbo2, 32, 32);
        fx.delete_fbo_tex(fbo1, tex1);
        fx.delete_fbo_tex(fbo2, tex2);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [100, 140, 180, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_FRAMEBUFFER_BARRIER_BIT FBO1->FBO2".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_framebuffer", res)
}

// 13. gl_sync_barrier_pixel_buffer_read
fn test_sync_barrier_pixel_buffer_read(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, _dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_pbo_read", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let pbo = fx.create_empty_buffer(GL_PIXEL_PACK_BUFFER, 32 * 32 * 4, GL_STREAM_READ);
        unsafe {
            (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(33.0 / 255.0, 99.0 / 255.0, 166.0 / 255.0, 1.0, 0.0);
        unsafe {
            (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, pbo);
            (fx.wgl().gl_read_pixels)(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, ptr::null_mut());
            barrier(GL_PIXEL_BUFFER_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
        }
        let px: Vec<u8> = fx.readback_buffer(GL_PIXEL_PACK_BUFFER, pbo, 32 * 32 * 4);
        unsafe {
            (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
        }
        fx.delete_buffers(&[pbo]);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [33, 99, 166, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_PIXEL_BUFFER_BARRIER_BIT FBO->PBO readback".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_pixel_buffer_read", res)
}

// 14. gl_sync_barrier_pixel_buffer_upload
fn test_sync_barrier_pixel_buffer_upload(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_pbo_upload", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Px { uint d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    d[i] = 50u | (150u << 8u) | (220u << 16u) | (255u << 24u);
}
"#;
        let prog = gl.build_compute(CS)?;
        let pbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, 32 * 32 * 4, GL_DYNAMIC_COPY);
        let mut src_tex: GLuint = 0;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut src_tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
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

            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, pbo);
            (gl.use_program)(prog);
            dispatch((32 * 32) / 64, 1, 1);
            barrier(GL_PIXEL_BUFFER_BARRIER_BIT);

            (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, pbo);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
            (fx.wgl().gl_tex_sub_image_2d)(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                32,
                32,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
            (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, 0);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_textured_quad(src_tex);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        unsafe { (gl.delete_program)(prog); }
        fx.delete_buffers(&[pbo]);
        fx.delete_textures(&[src_tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [50, 150, 220, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_PIXEL_BUFFER_BARRIER_BIT CS->PBO->Tex->FBO".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_pixel_buffer_upload", res)
}

// 15. gl_sync_barrier_combined_chain
fn test_sync_barrier_combined_chain(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("barrier_combined", 0);
        const CS1: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    d[i] = ((i & 31u) * 6u + 20u);
}
"#;
        const CS2: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) buffer B { uint d[]; };
layout(rgba8, binding = 0) writeonly uniform image2D uImg;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    uint v = d[p.y * 32 + p.x];
    imageStore(uImg, p, vec4(float(v)/255.0, float(p.y * 7)/255.0, 140.0/255.0, 1.0));
}
"#;
        let p1 = gl.build_compute(CS1)?;
        let p2 = match gl.build_compute(CS2) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(p1); }
                return Err(e);
            }
        };
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, 32 * 32 * 4, GL_DYNAMIC_COPY);
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 32, 32);
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(p1);
            dispatch(16, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT);

            bind_img(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(p2);
            dispatch(4, 4, 1);
            barrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_textured_quad(tex);
        unsafe {
            barrier(GL_FRAMEBUFFER_BARRIER_BIT);
            (gl.delete_program)(p1);
            (gl.delete_program)(p2);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_buffers(&[ssbo]);
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        check_pixel_rgba8("p(0,0)", sample_rgba8(&px, 32, 0, 0), [20, 0, 140, 255], 1)?;
        check_pixel_rgba8("p(15,10)", sample_rgba8(&px, 32, 15, 10), [110, 70, 140, 255], 1)?;
        check_pixel_rgba8("p(31,31)", sample_rgba8(&px, 32, 31, 31), [206, 217, 140, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc32(&px)),
            notes: "SSBO->Image->TexFetch->FBO combined barrier chain".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_combined_chain", res)
}

// 16. gl_sync_finish_vs_flush_ordering
fn test_sync_finish_vs_flush_ordering(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("finish_vs_flush", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        for i in 0..8u32 {
            fx.draw_solid_quad((i * 25 + 20) as f32 / 255.0, 100.0 / 255.0, 200.0 / 255.0, 1.0, 0.0);
            unsafe { (fx.wgl().gl_flush)(); }
        }
        let sync = unsafe { (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) };
        let w = wait_fence_ok(gl, sync, 2_000_000_000);
        unsafe {
            if !sync.is_null() {
                (gl.delete_sync)(sync);
            }
        }
        w?;
        let px_flush = fx.read_fbo_rgba8(fbo, 32, 32);

        for i in 0..8u32 {
            fx.draw_solid_quad((i * 25 + 20) as f32 / 255.0, 100.0 / 255.0, 200.0 / 255.0, 1.0, 0.0);
            unsafe { (fx.wgl().gl_finish)(); }
        }
        let px_finish = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);

        let crc_a = verify_rgba8_solid(&px_flush, 32, 32, 32 * 4, [195, 100, 200, 255], 1)?;
        let crc_b = verify_rgba8_solid(&px_finish, 32, 32, 32 * 4, [195, 100, 200, 255], 1)?;
        if crc_a != crc_b {
            return Err(format!("flush CRC 0x{crc_a:08X} != finish CRC 0x{crc_b:08X}"));
        }
        Ok(TestMetrics {
            frames: 16,
            crc32: Some(crc_b),
            notes: "glFlush+fence matches glFinish identically".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_finish_vs_flush_ordering", res)
}

// 17. gl_sync_fence_multi_outstanding
fn test_sync_fence_multi_outstanding(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("fence_multi", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
uniform uint uSlot;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = uSlot * 10000u + i; }
"#;
        let prog = gl.build_compute(CS)?;
        let loc_slot = fx.uniform_loc(prog, "uSlot");
        const N: usize = 1024;
        let mut bufs = [0u32; 8];
        let mut syncs = [ptr::null_mut(); 8];
        for s in 0..8usize {
            bufs[s] = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
            unsafe {
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, bufs[s]);
                (gl.use_program)(prog);
                (gl.uniform1ui)(loc_slot, (s + 1) as GLuint);
                dispatch((N / 64) as GLuint, 1, 1);
                barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                syncs[s] = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            }
        }
        unsafe { (fx.wgl().gl_flush)(); }
        let mut combined_crc = 0u32;
        let mut err_out: Option<String> = None;
        for s in 0..8usize {
            wd.beat("fence_multi_wait", s as u64);
            if let Err(e) = wait_fence_ok(gl, syncs[s], 2_000_000_000) {
                err_out = Some(format!("slot {s}: {e}"));
            }
            unsafe {
                if !syncs[s].is_null() {
                    (gl.delete_sync)(syncs[s]);
                }
            }
            if err_out.is_none() {
                let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, bufs[s], N);
                let exp: Vec<u32> = (0..N as u32).map(|i| ((s as u32) + 1) * 10000 + i).collect();
                match verify_u32_slice_eq(&out, &exp) {
                    Ok(c) => combined_crc ^= c,
                    Err(e) => err_out = Some(format!("slot {s}: {e}")),
                }
            }
        }
        unsafe { (gl.delete_program)(prog); }
        fx.delete_buffers(&bufs);
        if let Some(e) = err_out {
            return Err(e);
        }
        Ok(TestMetrics {
            frames: 8,
            crc32: Some(combined_crc),
            notes: "8 concurrent in-flight fences verified".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_fence_multi_outstanding", res)
}

// 18. gl_sync_barrier_vertex_attrib_array
fn test_sync_barrier_vertex_attrib_array(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_vbo", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Verts { vec4 v[6]; };
void main() {
    v[0] = vec4(-1.0, -1.0, 0.0, 0.0);
    v[1] = vec4( 1.0, -1.0, 1.0, 0.0);
    v[2] = vec4( 1.0,  1.0, 1.0, 1.0);
    v[3] = vec4(-1.0, -1.0, 0.0, 0.0);
    v[4] = vec4( 1.0,  1.0, 1.0, 1.0);
    v[5] = vec4(-1.0,  1.0, 0.0, 1.0);
}
"#;
        let prog = gl.build_compute(CS)?;
        let vbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0.0f32; 24], GL_DYNAMIC_COPY);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao: GLuint = 0;
        let loc_color = fx.uniform_loc(fx.prog_solid, "uColor");
        let loc_z = fx.uniform_loc(fx.prog_solid, "uZ");
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, vbo);
            (gl.use_program)(prog);
            dispatch(1, 1, 1);
            barrier(GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT);

            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            let stride = (4 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(
                1,
                2,
                GL_FLOAT,
                GL_FALSE,
                stride,
                (2 * size_of::<f32>()) as *const c_void,
            );

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(loc_color, 210.0 / 255.0, 85.0 / 255.0, 45.0 / 255.0, 1.0);
            (gl.uniform1f)(loc_z, 0.0);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [210, 85, 45, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT CS->VBO draw".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_vertex_attrib_array", res)
}

// 19. gl_sync_barrier_uniform
fn test_sync_barrier_uniform(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("barrier_uniform", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer U { vec4 color; };
void main() { color = vec4(64.0/255.0, 128.0/255.0, 191.0/255.0, 1.0); }
"#;
        const FS: &str = r#"#version 430 core
layout(std140, binding = 0) uniform ColorBlock { vec4 uBlockColor; };
out vec4 FragColor;
void main() { FragColor = uBlockColor; }
"#;
        let cs_prog = gl.build_compute(CS)?;
        let draw_prog = match gl.build_program(QUAD_VS_330, FS) {
            Ok(p) => p,
            Err(e) => {
                unsafe { (gl.delete_program)(cs_prog); }
                return Err(e);
            }
        };
        let ubo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0.0f32; 4], GL_DYNAMIC_COPY);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let loc_z = fx.uniform_loc(draw_prog, "uZ");
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ubo);
            (gl.use_program)(cs_prog);
            dispatch(1, 1, 1);
            barrier(GL_UNIFORM_BARRIER_BIT);

            (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, ubo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(draw_prog);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(cs_prog);
            (gl.delete_program)(draw_prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[ubo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [64, 128, 191, 255], 1)?;
        Ok(TestMetrics {
            frames: 1,
            crc32: Some(crc),
            notes: "GL_UNIFORM_BARRIER_BIT CS->UBO->FS".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_sync_barrier_uniform", res)
}

// 20. gl_order_pbo_async_readback_ring
fn test_order_pbo_async_readback_ring(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let byte_len = 32 * 32 * 4;
        let mut pbos = [0u32; 8];
        for p in &mut pbos {
            *p = fx.create_empty_buffer(GL_PIXEL_PACK_BUFFER, byte_len, GL_STREAM_READ);
        }
        unsafe { (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0); }

        let mut syncs: [GLsync; 8] = [ptr::null_mut(); 8];
        let mut slot_expected: [[u8; 4]; 8] = [[0; 4]; 8];
        let mut final_crc = 0u32;

        let verify_slot = |slot: usize, sync: &mut GLsync, exp: [u8; 4]| -> Result<u32, String> {
            if !sync.is_null() {
                wait_fence_ok(gl, *sync, 2_000_000_000)?;
                unsafe {
                    (gl.delete_sync)(*sync);
                }
                *sync = ptr::null_mut();
                unsafe {
                    (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, pbos[slot]);
                }
                let mapped = unsafe {
                    (gl.map_buffer_range)(GL_PIXEL_PACK_BUFFER, 0, byte_len as GLsizeiptr, GL_MAP_READ_BIT)
                };
                if mapped.is_null() {
                    return Err(format!("glMapBufferRange returned null on PBO slot {slot}"));
                }
                let slice = unsafe { std::slice::from_raw_parts(mapped as *const u8, byte_len) };
                let r = verify_rgba8_solid(slice, 32, 32, 32 * 4, exp, 1);
                unsafe {
                    (gl.unmap_buffer)(GL_PIXEL_PACK_BUFFER);
                    (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
                }
                r
            } else {
                Ok(0)
            }
        };

        let mut err_opt: Option<String> = None;
        for f in 0..16u32 {
            wd.beat("pbo_read_ring", f as u64);
            let slot = (f % 8) as usize;
            if f >= 8 {
                if let Err(e) = verify_slot(slot, &mut syncs[slot], slot_expected[slot])
                    .map(|c| final_crc ^= c)
                {
                    err_opt = Some(format!("frame {}: {e}", f - 8));
                    break;
                }
            }
            let col = [
                ((f * 13 + 20) % 250) as u8,
                ((f * 29 + 40) % 250) as u8,
                ((f * 43 + 60) % 250) as u8,
                255u8,
            ];
            slot_expected[slot] = col;
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 32, 32);
            }
            fx.draw_solid_quad(
                col[0] as f32 / 255.0,
                col[1] as f32 / 255.0,
                col[2] as f32 / 255.0,
                1.0,
                0.0,
            );
            unsafe {
                (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, pbos[slot]);
                (fx.wgl().gl_read_pixels)(0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, ptr::null_mut());
                (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0);
                syncs[slot] = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                (fx.wgl().gl_flush)();
            }
        }
        if err_opt.is_none() {
            for slot in 0..8usize {
                if let Err(e) = verify_slot(slot, &mut syncs[slot], slot_expected[slot])
                    .map(|c| final_crc ^= c)
                {
                    err_opt = Some(format!("tail slot {slot}: {e}"));
                    break;
                }
            }
        }
        for s in &mut syncs {
            if !s.is_null() {
                unsafe { (gl.delete_sync)(*s); }
                *s = ptr::null_mut();
            }
        }
        unsafe { (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, 0); }
        fx.delete_buffers(&pbos);
        fx.delete_fbo_tex(fbo, tex);
        if let Some(e) = err_opt {
            return Err(e);
        }
        Ok(TestMetrics {
            frames: 16,
            crc32: Some(final_crc),
            unique_frames: 16,
            notes: "8-PBO async readback ring across 16 frames".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_pbo_async_readback_ring", res)
}

// 21. gl_order_pbo_async_upload_ring
fn test_order_pbo_async_upload_ring(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut src_tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut src_tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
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
        }
        let byte_len = 32 * 32 * 4;
        let mut pbos = [0u32; 8];
        for p in &mut pbos {
            *p = fx.create_empty_buffer(GL_PIXEL_UNPACK_BUFFER, byte_len, GL_STREAM_DRAW);
        }
        unsafe { (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, 0); }

        let mut final_crc = 0u32;
        let mut err_opt: Option<String> = None;
        for f in 0..16u32 {
            wd.beat("pbo_upload_ring", f as u64);
            let slot = (f % 8) as usize;
            let col = [
                ((f * 15 + 10) % 250) as u8,
                ((f * 23 + 30) % 250) as u8,
                ((f * 37 + 50) % 250) as u8,
                255u8,
            ];
            let mut staging = Vec::with_capacity(byte_len);
            for _ in 0..(32 * 32) {
                staging.extend_from_slice(&col);
            }
            unsafe {
                (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, pbos[slot]);
                (gl.buffer_data)(
                    GL_PIXEL_UNPACK_BUFFER,
                    byte_len as GLsizeiptr,
                    staging.as_ptr() as *const c_void,
                    GL_STREAM_DRAW,
                );
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
                (fx.wgl().gl_tex_sub_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    32,
                    32,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    ptr::null(),
                );
                (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, 0);
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 32, 32);
            }
            fx.draw_textured_quad(src_tex);
            let px = fx.read_fbo_rgba8(fbo, 32, 32);
            match verify_rgba8_solid(&px, 32, 32, 32 * 4, col, 1) {
                Ok(c) => final_crc ^= c,
                Err(e) => {
                    err_opt = Some(format!("frame {f}: {e}"));
                    break;
                }
            }
        }
        unsafe { (gl.bind_buffer)(GL_PIXEL_UNPACK_BUFFER, 0); }
        fx.delete_buffers(&pbos);
        fx.delete_textures(&[src_tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        if let Some(e) = err_opt {
            return Err(e);
        }
        Ok(TestMetrics {
            frames: 16,
            crc32: Some(final_crc),
            unique_frames: 16,
            notes: "8-PBO async upload ring across 16 frames".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_pbo_async_upload_ring", res)
}

// 22. gl_order_fbo_pingpong_12_passes
fn test_order_fbo_pingpong_12_passes(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        const FS_INC: &str = r#"#version 330 core
in vec2 vUv;
uniform sampler2D uTex;
out vec4 FragColor;
void main() {
    vec4 c = texture(uTex, vUv);
    float r = (floor(c.r * 255.0 + 0.5) + 15.0) / 255.0;
    float g = (floor(c.g * 255.0 + 0.5) + 10.0) / 255.0;
    float b = (floor(c.b * 255.0 + 0.5) +  5.0) / 255.0;
    FragColor = vec4(r, g, b, 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_INC)?;
        let (fbo_a, tex_a) = fx.create_fbo_rgba8(32, 32)?;
        let (fbo_b, tex_b) = match fx.create_fbo_rgba8(32, 32) {
            Ok(v) => v,
            Err(e) => {
                fx.delete_fbo_tex(fbo_a, tex_a);
                unsafe { (gl.delete_program)(prog); }
                return Err(e);
            }
        };
        let loc_tex = fx.uniform_loc(prog, "uTex");
        let loc_z = fx.uniform_loc(prog, "uZ");
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo_a);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 1.0, 0.0);

        for pass in 0..12u32 {
            wd.beat("fbo_pingpong", pass as u64);
            let (src_tex, dst_fbo) = if pass % 2 == 0 {
                (tex_a, fbo_b)
            } else {
                (tex_b, fbo_a)
            };
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, dst_fbo);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, src_tex);
                (gl.uniform1i)(loc_tex, 0);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
        }
        // After 12 passes (0..11), pass 11 writes into fbo_a.
        let px = fx.read_fbo_rgba8(fbo_a, 32, 32);
        unsafe { (gl.delete_program)(prog); }
        fx.delete_fbo_tex(fbo_a, tex_a);
        fx.delete_fbo_tex(fbo_b, tex_b);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [190, 140, 90, 255], 1)?;
        Ok(TestMetrics {
            frames: 12,
            crc32: Some(crc),
            notes: "12-pass FBO ping-pong RAW/WAW exact [190,140,90,255]".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_fbo_pingpong_12_passes", res)
}

// 23. gl_order_copy_buffer_raw_10hop
fn test_order_copy_buffer_raw_10hop(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        const N: usize = 16_384; // 64 KiB
        let src_data: Vec<u32> = (0..N as u32)
            .map(|i| i.wrapping_mul(0x9E37_79B1) ^ 0xA5A5_5A5A)
            .collect();
        let mut bufs = [0u32; 11];
        bufs[0] = fx.upload_buffer(GL_COPY_READ_BUFFER, &src_data, GL_STATIC_DRAW);
        for b in &mut bufs[1..] {
            *b = fx.create_empty_buffer(GL_COPY_WRITE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        }
        for hop in 0..10usize {
            wd.beat("copy_10hop", hop as u64);
            unsafe {
                (gl.bind_buffer)(GL_COPY_READ_BUFFER, bufs[hop]);
                (gl.bind_buffer)(GL_COPY_WRITE_BUFFER, bufs[hop + 1]);
                (gl.copy_buffer_sub_data)(
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    0,
                    0,
                    (N * 4) as GLsizeiptr,
                );
            }
        }
        unsafe { (fx.wgl().gl_finish)(); }
        let out: Vec<u32> = fx.readback_buffer(GL_COPY_WRITE_BUFFER, bufs[10], N);
        fx.delete_buffers(&bufs);
        let crc = verify_u32_slice_eq(&out, &src_data)?;
        Ok(TestMetrics {
            frames: 10,
            crc32: Some(crc),
            notes: "10-hop CopyBufferSubData RAW chain (64 KiB)".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_copy_buffer_raw_10hop", res)
}

// 24. gl_order_copy_buffer_waw_16_overwrites
fn test_order_copy_buffer_waw_16_overwrites(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        const N: usize = 4096;
        let dst = fx.create_empty_buffer(GL_COPY_WRITE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        let mut srcs = [0u32; 16];
        let mut last_expected = Vec::new();
        for (k, slot) in srcs.iter_mut().enumerate() {
            let pat: Vec<u32> = (0..N as u32)
                .map(|i| ((k as u32 + 1) << 24) ^ i.wrapping_mul(2654435761))
                .collect();
            *slot = fx.upload_buffer(GL_COPY_READ_BUFFER, &pat, GL_STATIC_DRAW);
            if k == 15 {
                last_expected = pat;
            }
        }
        for (k, &src) in srcs.iter().enumerate() {
            wd.beat("copy_waw_16", k as u64);
            unsafe {
                (gl.bind_buffer)(GL_COPY_READ_BUFFER, src);
                (gl.bind_buffer)(GL_COPY_WRITE_BUFFER, dst);
                (gl.copy_buffer_sub_data)(
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    0,
                    0,
                    (N * 4) as GLsizeiptr,
                );
            }
        }
        unsafe { (fx.wgl().gl_finish)(); }
        let out: Vec<u32> = fx.readback_buffer(GL_COPY_WRITE_BUFFER, dst, N);
        fx.delete_buffers(&srcs);
        fx.delete_buffers(&[dst]);
        let crc = verify_u32_slice_eq(&out, &last_expected)?;
        Ok(TestMetrics {
            frames: 16,
            crc32: Some(crc),
            notes: "16 WAW CopyBufferSubData overwrites -> final write won".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_copy_buffer_waw_16_overwrites", res)
}

// 25. gl_order_copy_buffer_subrange_offsets
fn test_order_copy_buffer_subrange_offsets(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        wd.beat("copy_subrange", 0);
        const N: usize = 4096;
        let src_data: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(17).wrapping_add(0x1234)).collect();
        let mut expected = vec![0x5555_5555u32; N];
        let src = fx.upload_buffer(GL_COPY_READ_BUFFER, &src_data, GL_STATIC_DRAW);
        let dst = fx.upload_buffer(GL_COPY_WRITE_BUFFER, &expected, GL_DYNAMIC_COPY);

        // Copy 8 non-overlapping 256-u32 chunks at staggered offsets, leaving guard bands intact.
        for chunk in 0..8usize {
            let src_off_elems = chunk * 384 + 32;
            let dst_off_elems = chunk * 512 + 64;
            let len_elems = 256usize;
            expected[dst_off_elems..dst_off_elems + len_elems]
                .copy_from_slice(&src_data[src_off_elems..src_off_elems + len_elems]);
            unsafe {
                (gl.bind_buffer)(GL_COPY_READ_BUFFER, src);
                (gl.bind_buffer)(GL_COPY_WRITE_BUFFER, dst);
                (gl.copy_buffer_sub_data)(
                    GL_COPY_READ_BUFFER,
                    GL_COPY_WRITE_BUFFER,
                    (src_off_elems * 4) as GLintptr,
                    (dst_off_elems * 4) as GLintptr,
                    (len_elems * 4) as GLsizeiptr,
                );
            }
        }
        unsafe { (fx.wgl().gl_finish)(); }
        let out: Vec<u32> = fx.readback_buffer(GL_COPY_WRITE_BUFFER, dst, N);
        fx.delete_buffers(&[src, dst]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 8,
            crc32: Some(crc),
            notes: "8 staggered subrange CopyBufferSubData chunks + guard bands".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_copy_buffer_subrange_offsets", res)
}

// 26. gl_order_fbo_waw_rapid_clear_draw
fn test_order_fbo_waw_rapid_clear_draw(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
        }
        for i in 0..16u32 {
            wd.beat("fbo_waw", i as u64);
            unsafe {
                (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
                (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            }
            fx.draw_solid_quad(
                (i * 15 + 10) as f32 / 255.0,
                (240 - i * 12) as f32 / 255.0,
                (i * 10 + 50) as f32 / 255.0,
                1.0,
                0.0,
            );
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [235, 60, 200, 255], 1)?;
        Ok(TestMetrics {
            frames: 16,
            crc32: Some(crc),
            notes: "16 rapid FBO clear+draw WAW passes".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_fbo_waw_rapid_clear_draw", res)
}

// 27. gl_order_tex_subimage_waw_updates
fn test_order_tex_subimage_waw_updates(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) {
        Ok(g) => g,
        Err(skip) => return skip,
    };
    let res = (|| {
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_image_2d)(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8,
                64,
                64,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                ptr::null(),
            );
        }
        // 8 dummy overwrites followed by 4 final quadrant tiles
        for step in 0..8u8 {
            wd.beat("tex_sub_waw", step as u64);
            let fill = [step * 25, 10, 10, 255].repeat(64 * 64);
            unsafe {
                (fx.wgl().gl_tex_sub_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    64,
                    64,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    fill.as_ptr() as *const c_void,
                );
            }
        }
        let quads: &[(GLint, GLint, [u8; 4])] = &[
            (0, 0, [220, 40, 40, 255]),
            (32, 0, [40, 220, 40, 255]),
            (0, 32, [40, 40, 220, 255]),
            (32, 32, [220, 220, 40, 255]),
        ];
        for &(qx, qy, col) in quads {
            let tile = col.repeat(32 * 32);
            unsafe {
                (fx.wgl().gl_tex_sub_image_2d)(
                    GL_TEXTURE_2D,
                    0,
                    qx,
                    qy,
                    32,
                    32,
                    GL_RGBA,
                    GL_UNSIGNED_BYTE,
                    tile.as_ptr() as *const c_void,
                );
            }
        }
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
        }
        fx.draw_textured_quad(tex);
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        check_pixel_rgba8("q0", sample_rgba8(&px, 64, 16, 16), [220, 40, 40, 255], 1)?;
        check_pixel_rgba8("q1", sample_rgba8(&px, 64, 48, 16), [40, 220, 40, 255], 1)?;
        check_pixel_rgba8("q2", sample_rgba8(&px, 64, 16, 48), [40, 40, 220, 255], 1)?;
        check_pixel_rgba8("q3", sample_rgba8(&px, 64, 48, 48), [220, 220, 40, 255], 1)?;
        Ok(TestMetrics {
            frames: 12,
            crc32: Some(crc32(&px)),
            notes: "12 TexSubImage2D WAW + 4-quadrant final verify".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_tex_subimage_waw_updates", res)
}

// 28. gl_order_ssbo_pingpong_8_dispatches
fn test_order_ssbo_pingpong_8_dispatches(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() {
        Ok(v) => v,
        Err(skip) => return skip,
    };
    let res = (|| {
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
uniform uint uDelta;
layout(std430, binding = 0) readonly buffer InBuf { uint src[]; };
layout(std430, binding = 1) writeonly buffer OutBuf { uint dst[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    dst[i] = src[i] + uDelta;
}
"#;
        let prog = gl.build_compute(CS)?;
        let loc_delta = fx.uniform_loc(prog, "uDelta");
        const N: usize = 4096;
        let init: Vec<u32> = (0..N as u32).map(|i| i + 1).collect();
        let a = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &init, GL_DYNAMIC_COPY);
        let b = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe { (gl.use_program)(prog); }
        for pass in 0..8u32 {
            wd.beat("ssbo_pingpong", pass as u64);
            let (in_b, out_b) = if pass % 2 == 0 { (a, b) } else { (b, a) };
            unsafe {
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, in_b);
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, out_b);
                (gl.uniform1ui)(loc_delta, (pass + 1) * 13);
                dispatch((N / 64) as GLuint, 1, 1);
                barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
        }
        unsafe {
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, a, N);
        fx.delete_buffers(&[a, b]);
        // Sum of (pass+1)*13 for pass=0..7 = 36 * 13 = 468; +1 initial => i + 469
        let expected: Vec<u32> = (0..N as u32).map(|i| i + 469).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics {
            frames: 8,
            crc32: Some(crc),
            notes: "8-dispatch SSBO ping-pong verified (4096 u32)".to_string(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_order_ssbo_pingpong_8_dispatches", res)
}
