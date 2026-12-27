//! OpenGL 4.6 shader, buffer mapping, UBO/SSBO, atomics, images, compute,
//! instancing, indirect draw, geometry shader, transform feedback, pipeline
//! state, and query tests (`gl_pipe_*`, `gl_compute_*` — 48 tests).

#![cfg(any(windows, target_os = "linux"))]

use super::fixture::*;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, crc32_u32, verify_f32_approx, verify_rgba8_solid, verify_u32_slice_eq};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;

pub type FixtureTestFn = fn(&GlFixture, &WatchdogHandle) -> CaseOutcome;

pub const TESTS: &[(&str, FixtureTestFn)] = &[
    // VAO/VBO/EBO & Buffer Mapping & Resource Bindings
    ("gl_pipe_vao_vbo_ebo_u16", test_pipe_vao_vbo_ebo_u16),
    ("gl_pipe_vao_vbo_ebo_u32", test_pipe_vao_vbo_ebo_u32),
    ("gl_pipe_draw_elements_base_vertex", test_pipe_draw_elements_base_vertex),
    ("gl_pipe_map_buffer_invalidate_24x", test_pipe_map_buffer_invalidate_24x),
    ("gl_pipe_map_buffer_unsynchronized_16_slices", test_pipe_map_buffer_unsynchronized_16_slices),
    ("gl_pipe_persistent_coherent_storage_16x", test_pipe_persistent_coherent_storage_16x),
    ("gl_pipe_ubo_std140_aligned_offsets", test_pipe_ubo_std140_aligned_offsets),
    ("gl_pipe_ssbo_fragment_read_write", test_pipe_ssbo_fragment_read_write),
    ("gl_pipe_ssbo_vertex_read", test_pipe_ssbo_vertex_read),
    ("gl_pipe_atomic_counter_fragment", test_pipe_atomic_counter_fragment),
    ("gl_pipe_atomic_counter_compute", test_pipe_atomic_counter_compute),
    ("gl_pipe_image2d_rgba8_load_store", test_pipe_image2d_rgba8_load_store),
    ("gl_pipe_image2d_r32ui_atomic", test_pipe_image2d_r32ui_atomic),
    // Compute shaders (9)
    ("gl_compute_ssbo", test_compute_ssbo),
    ("gl_compute_dispatch_indirect", test_compute_dispatch_indirect),
    ("gl_compute_shared_mem_reduction", test_compute_shared_mem_reduction),
    ("gl_compute_atomic_add_65536", test_compute_atomic_add_65536),
    ("gl_compute_image2d_to_fragment", test_compute_image2d_to_fragment),
    ("gl_compute_multipass_3_dispatches", test_compute_multipass_3_dispatches),
    ("gl_compute_3d_workgroup_dispatch", test_compute_3d_workgroup_dispatch),
    ("gl_compute_float_fma_matrix", test_compute_float_fma_matrix),
    ("gl_compute_ssbo_write_read_large", test_compute_ssbo_write_read_large),
    // Instancing, Indirect, Geometry Shader, Transform Feedback
    ("gl_pipe_instanced_arrays_64", test_pipe_instanced_arrays_64),
    ("gl_pipe_instanced_elements_64", test_pipe_instanced_elements_64),
    ("gl_pipe_instanced_attrib_divisor", test_pipe_instanced_attrib_divisor),
    ("gl_pipe_multi_draw_arrays_indirect", test_pipe_multi_draw_arrays_indirect),
    ("gl_pipe_multi_draw_elements_indirect", test_pipe_multi_draw_elements_indirect),
    ("gl_pipe_geometry_shader_point_to_quad", test_pipe_geometry_shader_point_to_quad),
    ("gl_pipe_transform_feedback_capture", test_pipe_transform_feedback_capture),
    // Pipeline states (15)
    ("gl_pipe_blend_alpha", test_pipe_blend_alpha),
    ("gl_pipe_blend_add", test_pipe_blend_add),
    ("gl_pipe_blend_sub", test_pipe_blend_sub),
    ("gl_pipe_blend_min_max", test_pipe_blend_min_max),
    ("gl_pipe_color_mask", test_pipe_color_mask),
    ("gl_pipe_depth_less", test_pipe_depth_less),
    ("gl_pipe_depth_greater", test_pipe_depth_greater),
    ("gl_pipe_depth_equal", test_pipe_depth_equal),
    ("gl_pipe_stencil_replace", test_pipe_stencil_replace),
    ("gl_pipe_stencil_incr", test_pipe_stencil_incr),
    ("gl_pipe_stencil_invert", test_pipe_stencil_invert),
    ("gl_pipe_face_culling", test_pipe_face_culling),
    ("gl_pipe_scissor_test", test_pipe_scissor_test),
    ("gl_pipe_polygon_mode_wireframe", test_pipe_polygon_mode_wireframe),
    ("gl_pipe_sampler_objects", test_pipe_sampler_objects),
    // Queries (4)
    ("gl_pipe_query_time_elapsed", test_pipe_query_time_elapsed),
    ("gl_pipe_query_timestamp_monotonic", test_pipe_query_timestamp_monotonic),
    ("gl_pipe_query_samples_passed", test_pipe_query_samples_passed),
    ("gl_pipe_query_any_samples_passed", test_pipe_query_any_samples_passed),
];

// ---------------------------------------------------------------------------
// VAO / VBO / EBO & Buffer Mapping
// ---------------------------------------------------------------------------
fn test_pipe_vao_vbo_ebo_u16(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("ebo_u16", 0);
        let verts: [f32; 16] = [
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 45.0 / 255.0, 180.0 / 255.0, 230.0 / 255.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
            (fx.wgl().gl_draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, ptr::null());
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo, ebo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [45, 180, 230, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "EBO u16 indexed quad verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_vao_vbo_ebo_u16", res)
}

fn test_pipe_vao_vbo_ebo_u32(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("ebo_u32", 0);
        let verts: [f32; 16] = [
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 230.0 / 255.0, 110.0 / 255.0, 30.0 / 255.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
            (fx.wgl().gl_draw_elements)(GL_TRIANGLES, 6, GL_UNSIGNED_INT, ptr::null());
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo, ebo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [230, 110, 30, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "EBO u32 indexed quad verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_vao_vbo_ebo_u32", res)
}

fn test_pipe_draw_elements_base_vertex(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("base_vertex", 0);
        const VS: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aCol;
out vec3 vCol;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vCol = aCol; }
"#;
        const FS: &str = r#"#version 330 core
in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        // First 4 vertices: RED quad. Next 4 vertices (basevertex=4): CYAN quad.
        let verts: [f32; 40] = [
            -1.0, -1.0, 1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0, 0.0,
             1.0,  1.0, 1.0, 0.0, 0.0,
            -1.0,  1.0, 1.0, 0.0, 0.0,
            -1.0, -1.0, 0.0, 0.8, 0.9,
             1.0, -1.0, 0.0, 0.8, 0.9,
             1.0,  1.0, 0.0, 0.8, 0.9,
            -1.0,  1.0, 0.0, 0.8, 0.9,
        ];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (2 * size_of::<f32>()) as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.draw_elements_base_vertex)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, ptr::null(), 4);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        fx.delete_buffers(&[vbo, ebo]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 204, 230, 255], 2)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glDrawElementsBaseVertex(base=4) verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_draw_elements_base_vertex", res)
}

fn test_pipe_map_buffer_invalidate_24x(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        const FS_UBO: &str = r#"#version 330 core
layout(std140) uniform C { vec4 uCol; };
out vec4 FragColor;
void main() { FragColor = uCol; }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_UBO)?;
        let blk = unsafe { (gl.get_uniform_block_index)(prog, c"C".as_ptr()) };
        unsafe { (gl.uniform_block_binding)(prog, blk, 0); }
        let ubo = fx.create_empty_buffer(GL_UNIFORM_BUFFER, 16, GL_STREAM_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        let loc_z = fx.uniform_loc(prog, "uZ");
        let mut last_crc = 0u32;
        let mut err_opt: Option<String> = None;
        for i in 0..24u32 {
            wd.beat("map_invalidate_24x", i as u64);
            let exp = [((i * 10 + 15) % 250) as u8, ((245 - i * 8) % 250) as u8, 120u8, 255u8];
            let rgba = [exp[0] as f32 / 255.0, exp[1] as f32 / 255.0, exp[2] as f32 / 255.0, 1.0f32];
            unsafe {
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, ubo);
                let p = (gl.map_buffer_range)(
                    GL_UNIFORM_BUFFER,
                    0,
                    16,
                    GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT,
                );
                if p.is_null() {
                    err_opt = Some(format!("iter {i}: glMapBufferRange(INVALIDATE) returned null"));
                    break;
                }
                ptr::copy_nonoverlapping(rgba.as_ptr(), p as *mut f32, 4);
                (gl.unmap_buffer)(GL_UNIFORM_BUFFER);
                (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, ubo);

                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            if i == 0 || i == 11 || i == 23 {
                let px = fx.read_fbo_rgba8(fbo, 16, 16);
                match verify_rgba8_solid(&px, 16, 16, 16 * 4, exp, 1) {
                    Ok(c) => last_crc = c,
                    Err(e) => { err_opt = Some(format!("iter {i}: {e}")); break; }
                }
            }
        }
        unsafe { (gl.delete_program)(prog); }
        fx.delete_buffers(&[ubo]);
        fx.delete_fbo_tex(fbo, tex);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics { frames: 24, crc32: Some(last_crc), notes: "24x GL_MAP_INVALIDATE_BUFFER_BIT ring".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_map_buffer_invalidate_24x", res)
}

fn test_pipe_map_buffer_unsynchronized_16_slices(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        const FS_UBO: &str = r#"#version 330 core
layout(std140) uniform C { vec4 uCol; };
out vec4 FragColor;
void main() { FragColor = uCol; }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_UBO)?;
        let blk = unsafe { (gl.get_uniform_block_index)(prog, c"C".as_ptr()) };
        unsafe { (gl.uniform_block_binding)(prog, blk, 0); }
        let align = (fx.get_int(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT).max(16) as usize).next_multiple_of(16);
        let ubo = fx.create_empty_buffer(GL_UNIFORM_BUFFER, align * 16, GL_STREAM_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(16, 16)?;
        let loc_z = fx.uniform_loc(prog, "uZ");
        let mut crc_acc = 0u32;
        let mut err_opt: Option<String> = None;
        for s in 0..16usize {
            wd.beat("map_unsync_16", s as u64);
            let exp = [((s * 14 + 20) % 250) as u8, ((s * 9 + 60) % 250) as u8, ((250 - s * 12) % 250) as u8, 255u8];
            let rgba = [exp[0] as f32 / 255.0, exp[1] as f32 / 255.0, exp[2] as f32 / 255.0, 1.0f32];
            let off = (s * align) as GLintptr;
            unsafe {
                (gl.bind_buffer)(GL_UNIFORM_BUFFER, ubo);
                let p = (gl.map_buffer_range)(
                    GL_UNIFORM_BUFFER,
                    off,
                    16,
                    GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT,
                );
                if p.is_null() {
                    err_opt = Some(format!("slice {s}: map returned null"));
                    break;
                }
                ptr::copy_nonoverlapping(rgba.as_ptr(), p as *mut f32, 4);
                (gl.unmap_buffer)(GL_UNIFORM_BUFFER);
                (gl.bind_buffer_range)(GL_UNIFORM_BUFFER, 0, ubo, off, 16);

                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 16, 16);
                (gl.use_program)(prog);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 16, 16);
            match verify_rgba8_solid(&px, 16, 16, 16 * 4, exp, 1) {
                Ok(c) => crc_acc ^= c,
                Err(e) => { err_opt = Some(format!("slice {s}: {e}")); break; }
            }
        }
        unsafe { (gl.delete_program)(prog); }
        fx.delete_buffers(&[ubo]);
        fx.delete_fbo_tex(fbo, tex);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics { frames: 16, crc32: Some(crc_acc), notes: format!("16 UNSYNCHRONIZED slices (align={align})"), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_map_buffer_unsynchronized_16_slices", res)
}

fn test_pipe_persistent_coherent_storage_16x(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    if !fx.ctx.version.at_least(4, 4) {
        return CaseOutcome::Skip(format!("requires GL >= 4.4 for glBufferStorage (active {}.{})", fx.ctx.version.major, fx.ctx.version.minor));
    }
    let Some(buffer_storage) = gl.buffer_storage else {
        return CaseOutcome::Skip("glBufferStorage unavailable".to_string());
    };
    let res = (|| {
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
uniform uint uBaseOffset;
layout(std430, binding = 0) readonly buffer InPersistent { uint src[]; };
layout(std430, binding = 1) writeonly buffer OutBuf { uint dst[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    dst[i] = src[uBaseOffset + i] * 3u + 5u;
}
"#;
        let prog = gl.build_compute(CS)?;
        let loc_off = fx.uniform_loc(prog, "uBaseOffset");
        const SLICE_ELEMS: usize = 64;
        const ITERS: usize = 16;
        let total_bytes = (SLICE_ELEMS * ITERS * 4) as GLsizeiptr;
        let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;

        let mut in_buf: GLuint = 0;
        let out_buf = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, SLICE_ELEMS * 4, GL_DYNAMIC_COPY);
        let mapped: *mut u32 = unsafe {
            (gl.gen_buffers)(1, &mut in_buf);
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, in_buf);
            buffer_storage(GL_SHADER_STORAGE_BUFFER, total_bytes, ptr::null(), flags);
            (gl.map_buffer_range)(GL_SHADER_STORAGE_BUFFER, 0, total_bytes, flags) as *mut u32
        };
        if mapped.is_null() {
            unsafe { (gl.delete_program)(prog); }
            fx.delete_buffers(&[in_buf, out_buf]);
            return Err("glMapBufferRange(PERSISTENT|COHERENT) returned null".to_string());
        }

        let mut crc_acc = 0u32;
        let mut err_opt: Option<String> = None;
        for iter in 0..ITERS {
            wd.beat("persistent_coherent", iter as u64);
            let base = iter * SLICE_ELEMS;
            let mut expected = Vec::with_capacity(SLICE_ELEMS);
            for i in 0..SLICE_ELEMS {
                let v = ((iter as u32 + 1) * 1000) + (i as u32 * 7 + 3);
                // Direct coherent CPU write through persistent pointer — NO unmap, NO flush!
                unsafe {
                    ptr::write_volatile(mapped.add(base + i), v);
                }
                expected.push(v.wrapping_mul(3).wrapping_add(5));
            }
            unsafe {
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, in_buf);
                (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, out_buf);
                (gl.use_program)(prog);
                (gl.uniform1ui)(loc_off, base as GLuint);
                dispatch(1, 1, 1);
                barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                let sync = (gl.fence_sync)(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                let st = (gl.client_wait_sync)(sync, GL_SYNC_FLUSH_COMMANDS_BIT, 2_000_000_000);
                if !sync.is_null() {
                    (gl.delete_sync)(sync);
                }
                if st != GL_ALREADY_SIGNALED && st != GL_CONDITION_SATISFIED {
                    err_opt = Some(format!("iter {iter}: fence wait failed (0x{st:04X})"));
                    break;
                }
            }
            let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, out_buf, SLICE_ELEMS);
            match verify_u32_slice_eq(&out, &expected) {
                Ok(c) => crc_acc ^= c,
                Err(e) => { err_opt = Some(format!("iter {iter}: {e}")); break; }
            }
        }
        unsafe {
            (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, in_buf);
            (gl.unmap_buffer)(GL_SHADER_STORAGE_BUFFER);
            (gl.delete_program)(prog);
        }
        fx.delete_buffers(&[in_buf, out_buf]);
        if let Some(e) = err_opt { return Err(e); }
        Ok(TestMetrics {
            frames: ITERS as u64,
            crc32: Some(crc_acc),
            notes: "16x PERSISTENT|COHERENT mapped CPU->GPU verified".into(),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_persistent_coherent_storage_16x", res)
}

fn test_pipe_ubo_std140_aligned_offsets(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("ubo_std140", 0);
        const FS_UBO: &str = r#"#version 330 core
layout(std140) uniform Block { vec4 uColor; };
out vec4 FragColor;
void main() { FragColor = uColor; }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_UBO)?;
        let blk = unsafe { (gl.get_uniform_block_index)(prog, c"Block".as_ptr()) };
        unsafe { (gl.uniform_block_binding)(prog, blk, 0); }

        let align = (fx.get_int(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT).max(16) as usize).next_multiple_of(16);
        let colors: [[u8; 4]; 4] = [
            [220, 40, 40, 255],
            [40, 220, 40, 255],
            [40, 40, 220, 255],
            [220, 200, 40, 255],
        ];
        let mut backing = vec![0u8; align * 4];
        for (i, c) in colors.iter().enumerate() {
            let f = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0f32];
            backing[i * align..i * align + 16].copy_from_slice(bytemuck::cast_slice(&f));
        }
        let ubo = fx.upload_buffer(GL_UNIFORM_BUFFER, &backing, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let loc_z = fx.uniform_loc(prog, "uZ");
        let rects: [(GLint, GLint); 4] = [(0, 0), (32, 0), (0, 32), (32, 32)];
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (gl.use_program)(prog);
            (gl.uniform1f)(loc_z, 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            for (i, &(rx, ry)) in rects.iter().enumerate() {
                (fx.wgl().gl_scissor)(rx, ry, 32, 32);
                (gl.bind_buffer_range)(GL_UNIFORM_BUFFER, 0, ubo, (i * align) as GLintptr, 16);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[ubo]);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("q0", sample_rgba8(&px, 64, 16, 16), colors[0], 1)?;
        check_pixel_rgba8("q1", sample_rgba8(&px, 64, 48, 16), colors[1], 1)?;
        check_pixel_rgba8("q2", sample_rgba8(&px, 64, 16, 48), colors[2], 1)?;
        check_pixel_rgba8("q3", sample_rgba8(&px, 64, 48, 48), colors[3], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: format!("std140 UBO align={align} 4 quadrants"), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_ubo_std140_aligned_offsets", res)
}

fn test_pipe_ssbo_fragment_read_write(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, _dc, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("ssbo_frag_rw", 0);
        const FS: &str = r#"#version 430 core
layout(std430, binding = 0) readonly buffer InB { uint src[]; };
layout(std430, binding = 1) writeonly buffer OutB { uint dst[]; };
out vec4 FragColor;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int idx = p.y * 32 + p.x;
    dst[idx] = src[idx] * 2u + 1u;
    FragColor = vec4(0.5, 0.5, 0.5, 1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, FS)?;
        const N: usize = 32 * 32;
        let input: Vec<u32> = (0..N as u32).map(|i| i * 13 + 7).collect();
        let expected: Vec<u32> = input.iter().map(|&v| v * 2 + 1).collect();
        let in_b = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &input, GL_STATIC_DRAW);
        let out_b = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &vec![0u32; N], GL_DYNAMIC_COPY);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, in_b);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, out_b);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, out_b, N);
        fx.delete_buffers(&[in_b, out_b]);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "Fragment SSBO read+write 1024 entries".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_ssbo_fragment_read_write", res)
}

fn test_pipe_ssbo_vertex_read(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("ssbo_vert_read", 0);
        const VS: &str = r#"#version 430 core
layout(std430, binding = 0) readonly buffer Verts { vec4 posCol[]; };
out vec4 vCol;
void main() {
    vec2 p = posCol[gl_VertexID * 2].xy;
    vCol = posCol[gl_VertexID * 2 + 1];
    gl_Position = vec4(p, 0.0, 1.0);
}
"#;
        const FS: &str = r#"#version 430 core
in vec4 vCol;
out vec4 FragColor;
void main() { FragColor = vCol; }
"#;
        let prog = gl.build_program(VS, FS)?;
        let c = [70.0f32 / 255.0, 190.0 / 255.0, 240.0 / 255.0, 1.0];
        let data: [f32; 48] = [
            -1.0, -1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
             1.0, -1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
             1.0,  1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
            -1.0, -1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
             1.0,  1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
            -1.0,  1.0, 0.0, 0.0, c[0], c[1], c[2], c[3],
        ];
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &data, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.empty_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_buffers(&[ssbo]);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [70, 190, 240, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "Vertex shader SSBO pull verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_ssbo_vertex_read", res)
}

fn test_pipe_atomic_counter_fragment(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, _dc, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("atomic_frag", 0);
        const FS: &str = r#"#version 430 core
layout(binding = 0, offset = 0) uniform atomic_uint uCounter;
out vec4 FragColor;
void main() {
    atomicCounterIncrement(uCounter);
    FragColor = vec4(1.0);
}
"#;
        let prog = gl.build_program(QUAD_VS_330, FS)?;
        let ac_buf = fx.upload_buffer(GL_ATOMIC_COUNTER_BUFFER, &[0u32], GL_DYNAMIC_COPY);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_buffer_base)(GL_ATOMIC_COUNTER_BUFFER, 0, ac_buf);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (gl.use_program)(prog);
            (gl.uniform1f)(fx.uniform_loc(prog, "uZ"), 0.0);
            (gl.bind_vertex_array)(fx.quad_vao);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            barrier(GL_ATOMIC_COUNTER_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_ATOMIC_COUNTER_BUFFER, ac_buf, 1);
        fx.delete_buffers(&[ac_buf]);
        fx.delete_fbo_tex(fbo, tex);
        if out[0] != 1024 {
            return Err(format!("fragment atomic counter got {}, expected 1024", out[0]));
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32_u32(&out)), notes: "fragment atomic counter == 1024".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_atomic_counter_fragment", res)
}

fn test_pipe_atomic_counter_compute(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("atomic_cs", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(binding = 0, offset = 0) uniform atomic_uint uCounter;
void main() { atomicCounterIncrement(uCounter); }
"#;
        let prog = gl.build_compute(CS)?;
        let ac_buf = fx.upload_buffer(GL_ATOMIC_COUNTER_BUFFER, &[0u32], GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_ATOMIC_COUNTER_BUFFER, 0, ac_buf);
            (gl.use_program)(prog);
            dispatch(16, 1, 1);
            barrier(GL_ATOMIC_COUNTER_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_ATOMIC_COUNTER_BUFFER, ac_buf, 1);
        fx.delete_buffers(&[ac_buf]);
        if out[0] != 1024 {
            return Err(format!("compute atomic counter got {}, expected 1024", out[0]));
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32_u32(&out)), notes: "compute atomic counter == 1024".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_atomic_counter_compute", res)
}

fn test_pipe_image2d_rgba8_load_store(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("img2d_rgba8", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) readonly uniform image2D uSrc;
layout(rgba8, binding = 1) writeonly uniform image2D uDst;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    vec4 c = imageLoad(uSrc, p);
    imageStore(uDst, p, vec4(c.b, c.g, c.r, c.a));
}
"#;
        let prog = gl.build_compute(CS)?;
        let mut tex_src: GLuint = 0;
        let mut tex_dst: GLuint = 0;
        let init = [30u8, 120, 220, 255].repeat(32 * 32);
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex_src);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex_src);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 32, 32);
            (fx.wgl().gl_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 32, 32, GL_RGBA, GL_UNSIGNED_BYTE, init.as_ptr() as *const c_void);

            (fx.wgl().gl_gen_textures)(1, &mut tex_dst);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex_dst);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 32, 32);

            bind_img(0, tex_src, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8 as GLenum);
            bind_img(1, tex_dst, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(prog);
            dispatch(4, 4, 1);
            barrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
            (gl.delete_program)(prog);
        }
        let mut fbo: GLuint = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex_dst, 0);
        }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        unsafe { (gl.delete_framebuffers)(1, &fbo); }
        fx.delete_textures(&[tex_src, tex_dst]);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [220, 120, 30, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "image2D RGBA8 R/B swizzle verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_image2d_rgba8_load_store", res)
}

fn test_pipe_image2d_r32ui_atomic(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("img2d_r32ui_atomic", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(r32ui, binding = 0) uniform uimage2D uImg;
void main() {
    uint i = gl_GlobalInvocationID.x;
    ivec2 p = ivec2(int(i & 3u), int((i >> 2u) & 3u));
    imageAtomicAdd(uImg, p, (i & 15u) + 1u);
}
"#;
        let prog = gl.build_compute(CS)?;
        let mut tex: GLuint = 0;
        let zeros = [0u32; 16];
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_storage(GL_TEXTURE_2D, 1, GL_R32UI as GLenum, 4, 4);
            (fx.wgl().gl_tex_sub_image_2d)(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RED_INTEGER, GL_UNSIGNED_INT, zeros.as_ptr() as *const c_void);

            bind_img(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI as GLenum);
            (gl.use_program)(prog);
            dispatch(4, 1, 1); // 256 invocations -> 16 additions to each of 16 texels
            barrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            (gl.delete_program)(prog);
        }
        let mut fbo: GLuint = 0;
        unsafe {
            (gl.gen_framebuffers)(1, &mut fbo);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (gl.framebuffer_texture_2d)(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        }
        let out = fx.read_fbo_u32(fbo, 4, 4, GL_RED_INTEGER, 1);
        unsafe { (gl.delete_framebuffers)(1, &fbo); }
        fx.delete_textures(&[tex]);
        let expected: Vec<u32> = (0..16u32).map(|k| 16 * (k + 1)).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "imageAtomicAdd R32UI 256 invocations exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_image2d_r32ui_atomic", res)
}

// ---------------------------------------------------------------------------
// Compute Shaders (9 tests)
// ---------------------------------------------------------------------------
fn test_compute_ssbo(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_ssbo", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer DataBuf { uint data[]; };
void main() { uint idx = gl_GlobalInvocationID.x; data[idx] = data[idx] * 3u + 7u; }
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 65_536;
        let input: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(17).wrapping_add(5)).collect();
        let expected: Vec<u32> = input.iter().map(|&v| v.wrapping_mul(3).wrapping_add(7)).collect();
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &input, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "65536 u32 SSBO compute exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_ssbo", res)
}

fn test_compute_dispatch_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, _dc, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let Some(dispatch_indirect) = gl.dispatch_compute_indirect else {
        return CaseOutcome::Skip("glDispatchComputeIndirect unavailable".to_string());
    };
    let res = (|| {
        wd.beat("compute_indirect", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = (i * 29u) ^ 0x13579BDFu; }
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 16_384;
        let cmd = fx.upload_buffer(GL_DISPATCH_INDIRECT_BUFFER, &[256u32, 1, 1], GL_STATIC_DRAW);
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.bind_buffer)(GL_DISPATCH_INDIRECT_BUFFER, cmd);
            (gl.use_program)(prog);
            dispatch_indirect(0);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[cmd, ssbo]);
        let expected: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(29) ^ 0x1357_9BDF).collect();
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glDispatchComputeIndirect 16384 u32".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_dispatch_indirect", res)
}

fn test_compute_shared_mem_reduction(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_shared_reduce", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer InB { uint src[]; };
layout(std430, binding = 1) writeonly buffer OutB { uint sums[]; };
shared uint sdata[256];
void main() {
    uint tid = gl_LocalInvocationID.x;
    uint gid = gl_GlobalInvocationID.x;
    sdata[tid] = src[gid];
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        barrier();
    }
    if (tid == 0u) {
        sums[gl_WorkGroupID.x] = sdata[0];
    }
}
"#;
        let prog = gl.build_compute(CS)?;
        const GROUPS: usize = 64;
        const N: usize = GROUPS * 256;
        let input: Vec<u32> = (0..N as u32).map(|i| (i % 97) + 1).collect();
        let expected: Vec<u32> = (0..GROUPS)
            .map(|g| input[g * 256..(g + 1) * 256].iter().copied().sum())
            .collect();
        let in_b = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &input, GL_STATIC_DRAW);
        let out_b = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, GROUPS * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, in_b);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, out_b);
            (gl.use_program)(prog);
            dispatch(GROUPS as GLuint, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, out_b, GROUPS);
        fx.delete_buffers(&[in_b, out_b]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        let total: u32 = out.iter().copied().sum();
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: format!("shared[256] tree reduction sum={total}"), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_shared_mem_reduction", res)
}

fn test_compute_atomic_add_65536(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_atomic_65536", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Counter { uint total; };
void main() { atomicAdd(total, 1u); }
"#;
        let prog = gl.build_compute(CS)?;
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &[0u32], GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
            dispatch(1024, 1, 1);
            barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, 1);
        fx.delete_buffers(&[ssbo]);
        if out[0] != 65_536 {
            return Err(format!("atomicAdd 65536 got {}, expected 65536", out[0]));
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32_u32(&out)), notes: "atomicAdd exact == 65536".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_atomic_add_65536", res)
}

fn test_compute_image2d_to_fragment(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let (Some(bind_img), Some(tex_storage)) = (gl.bind_image_texture, gl.tex_storage_2d) else {
        return CaseOutcome::Skip("glBindImageTexture/glTexStorage2D unavailable".to_string());
    };
    let res = (|| {
        wd.beat("compute_img_to_fs", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba8, binding = 0) writeonly uniform image2D uImg;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    bool checker = (((p.x >> 3) + (p.y >> 3)) & 1) == 0;
    vec4 col = checker ? vec4(240.0/255.0, 60.0/255.0, 20.0/255.0, 1.0)
                       : vec4(20.0/255.0, 90.0/255.0, 230.0/255.0, 1.0);
    imageStore(uImg, p, col);
}
"#;
        let cs_prog = gl.build_compute(CS)?;
        let mut tex: GLuint = 0;
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            (fx.wgl().gl_tex_parameteri)(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            tex_storage(GL_TEXTURE_2D, 1, GL_RGBA8 as GLenum, 64, 64);
        }
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            bind_img(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8 as GLenum);
            (gl.use_program)(cs_prog);
            dispatch(8, 8, 1);
            barrier(GL_TEXTURE_FETCH_BARRIER_BIT);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
        }
        fx.draw_textured_quad(tex);
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        unsafe { (gl.delete_program)(cs_prog); }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);
        check_pixel_rgba8("tile(0,0)", sample_rgba8(&px, 64, 4, 4), [240, 60, 20, 255], 1)?;
        check_pixel_rgba8("tile(1,0)", sample_rgba8(&px, 64, 12, 4), [20, 90, 230, 255], 1)?;
        check_pixel_rgba8("tile(1,1)", sample_rgba8(&px, 64, 12, 12), [240, 60, 20, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "CS 64x64 checker -> FS sample verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_image2d_to_fragment", res)
}

fn test_compute_multipass_3_dispatches(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_3pass", 0);
        const P1: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] * 2u + 1u; }
"#;
        const P2: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] ^ 0xA5A5u; }
"#;
        const P3: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() { uint i = gl_GlobalInvocationID.x; d[i] = d[i] + i; }
"#;
        let prog1 = gl.build_compute(P1)?;
        let prog2 = gl.build_compute(P2)?;
        let prog3 = gl.build_compute(P3)?;
        const N: usize = 8192;
        let init: Vec<u32> = (0..N as u32).map(|i| i + 42).collect();
        let expected: Vec<u32> = init
            .iter()
            .enumerate()
            .map(|(i, &v)| ((v * 2 + 1) ^ 0xA5A5).wrapping_add(i as u32))
            .collect();
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &init, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            for &p in &[prog1, prog2, prog3] {
                (gl.use_program)(p);
                dispatch((N / 64) as GLuint, 1, 1);
                barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog1);
            (gl.delete_program)(prog2);
            (gl.delete_program)(prog3);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 3, crc32: Some(crc), notes: "3 chained compute dispatches exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_multipass_3_dispatches", res)
}

fn test_compute_3d_workgroup_dispatch(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_3d_wg", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(std430, binding = 0) writeonly buffer Out { uint d[]; };
void main() {
    uvec3 id = gl_GlobalInvocationID;
    uint idx = id.x + id.y * 16u + id.z * 256u;
    d[idx] = (id.z << 16u) | (id.y << 8u) | id.x;
}
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 16 * 16 * 16;
        let ssbo = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, N * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
            dispatch(4, 4, 4);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let mut expected = Vec::with_capacity(N);
        for z in 0..16u32 {
            for y in 0..16u32 {
                for x in 0..16u32 {
                    expected.push((z << 16) | (y << 8) | x);
                }
            }
        }
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "3D dispatch (4,4,4)x(4,4,4) exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_3d_workgroup_dispatch", res)
}

fn test_compute_float_fma_matrix(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_mat4", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer A { mat4 a[]; };
layout(std430, binding = 1) readonly buffer B { mat4 b[]; };
layout(std430, binding = 2) writeonly buffer C { mat4 c[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    c[i] = a[i] * b[i];
}
"#;
        let prog = gl.build_compute(CS)?;
        const M: usize = 64;
        let mut a = vec![0.0f32; M * 16];
        let mut b = vec![0.0f32; M * 16];
        let mut expected = vec![0.0f32; M * 16];
        for m in 0..M {
            let s = (m as f32) * 0.25 + 1.0;
            // Column-major 4x4 matrices
            for col in 0..4usize {
                for row in 0..4usize {
                    a[m * 16 + col * 4 + row] = if row == col { s } else { 0.1 * (row + col) as f32 };
                    b[m * 16 + col * 4 + row] = if row == col { 2.0 } else { 0.05 * (row as f32 - col as f32) };
                }
            }
            for col in 0..4usize {
                for row in 0..4usize {
                    let mut sum = 0.0f32;
                    for k in 0..4usize {
                        sum += a[m * 16 + k * 4 + row] * b[m * 16 + col * 4 + k];
                    }
                    expected[m * 16 + col * 4 + row] = sum;
                }
            }
        }
        let ba = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &a, GL_STATIC_DRAW);
        let bb = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &b, GL_STATIC_DRAW);
        let bc = fx.create_empty_buffer(GL_SHADER_STORAGE_BUFFER, M * 16 * 4, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ba);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 1, bb);
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 2, bc);
            (gl.use_program)(prog);
            dispatch(1, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<f32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, bc, M * 16);
        fx.delete_buffers(&[ba, bb, bc]);
        let crc = verify_f32_approx(&out, &expected, 1e-3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "64x mat4*mat4 FP32 compute exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_float_fma_matrix", res)
}

fn test_compute_ssbo_write_read_large(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let (gl, dispatch, barrier) = match fx.require_compute() { Ok(v) => v, Err(s) => return s };
    let res = (|| {
        wd.beat("compute_large_1mb", 0);
        const CS: &str = r#"#version 430 core
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint x = d[i];
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    d[i] = x;
}
"#;
        let prog = gl.build_compute(CS)?;
        const N: usize = 262_144; // 1 MiB
        let input: Vec<u32> = (0..N as u32).map(|i| i.wrapping_add(12345)).collect();
        let expected: Vec<u32> = input
            .iter()
            .map(|&v| {
                let mut x = v;
                x ^= x >> 16;
                x = x.wrapping_mul(0x7FEB_352D);
                x ^= x >> 15;
                x
            })
            .collect();
        let ssbo = fx.upload_buffer(GL_SHADER_STORAGE_BUFFER, &input, GL_DYNAMIC_COPY);
        unsafe {
            (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
            (gl.use_program)(prog);
            dispatch((N / 64) as GLuint, 1, 1);
            barrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            (fx.wgl().gl_finish)();
            (gl.delete_program)(prog);
        }
        let out: Vec<u32> = fx.readback_buffer(GL_SHADER_STORAGE_BUFFER, ssbo, N);
        fx.delete_buffers(&[ssbo]);
        let crc = verify_u32_slice_eq(&out, &expected)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), vram_mb: Some(1.0), notes: "1MiB compute hash mix exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_compute_ssbo_write_read_large", res)
}

// ---------------------------------------------------------------------------
// Instancing, Indirect Draws, Geometry Shader, Transform Feedback
// ---------------------------------------------------------------------------
fn test_pipe_instanced_arrays_64(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("instanced_arrays_64", 0);
        const VS: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
flat out vec3 vCol;
void main() {
    int gx = gl_InstanceID & 7;
    int gy = gl_InstanceID >> 3;
    vec2 cell = vec2(float(gx), float(gy));
    vec2 p = ((aPos * 0.5 + 0.5) + cell) / 8.0 * 2.0 - 1.0;
    gl_Position = vec4(p, 0.0, 1.0);
    vCol = vec3(float(gx * 30 + 20) / 255.0, float(gy * 30 + 20) / 255.0, 180.0 / 255.0);
}
"#;
        const FS: &str = r#"#version 330 core
flat in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.bind_vertex_array)(fx.quad_vao);
            (gl.draw_arrays_instanced)(GL_TRIANGLES, 0, 6, 64);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        for gy in 0..8u32 {
            for gx in 0..8u32 {
                let expected = [(gx * 30 + 20) as u8, (gy * 30 + 20) as u8, 180, 255];
                check_pixel_rgba8(&format!("inst({gx},{gy})"), sample_rgba8(&px, 64, gx * 8 + 4, gy * 8 + 4), expected, 1)?;
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "glDrawArraysInstanced 64 quads (8x8 grid)".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_instanced_arrays_64", res)
}

fn test_pipe_instanced_elements_64(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("instanced_elements_64", 0);
        const VS: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
flat out vec3 vCol;
void main() {
    int gx = gl_InstanceID & 7;
    int gy = gl_InstanceID >> 3;
    vec2 cell = vec2(float(gx), float(gy));
    vec2 p = ((aPos * 0.5 + 0.5) + cell) / 8.0 * 2.0 - 1.0;
    gl_Position = vec4(p, 0.0, 1.0);
    vCol = vec3(float(gy * 30 + 15) / 255.0, 160.0 / 255.0, float(gx * 30 + 15) / 255.0);
}
"#;
        const FS: &str = r#"#version 330 core
flat in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.draw_elements_instanced)(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, ptr::null(), 64);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo, ebo]);
        fx.delete_fbo_tex(fbo, tex);
        for gy in 0..8u32 {
            for gx in 0..8u32 {
                let expected = [(gy * 30 + 15) as u8, 160, (gx * 30 + 15) as u8, 255];
                check_pixel_rgba8(&format!("einst({gx},{gy})"), sample_rgba8(&px, 64, gx * 8 + 4, gy * 8 + 4), expected, 1)?;
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "glDrawElementsInstanced 64 quads verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_instanced_elements_64", res)
}

fn test_pipe_instanced_attrib_divisor(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("attrib_divisor", 0);
        const VS: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aOffset;
layout(location = 2) in vec3 aCol;
flat out vec3 vCol;
void main() {
    vec2 p = aPos * 0.25 + aOffset;
    gl_Position = vec4(p, 0.0, 1.0);
    vCol = aCol;
}
"#;
        const FS: &str = r#"#version 330 core
flat in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        let quad: [f32; 12] = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let mut inst_data = Vec::with_capacity(16 * 5);
        for gy in 0..4u32 {
            for gx in 0..4u32 {
                let ox = -0.75 + gx as f32 * 0.5;
                let oy = -0.75 + gy as f32 * 0.5;
                inst_data.extend_from_slice(&[
                    ox,
                    oy,
                    (gx * 60 + 30) as f32 / 255.0,
                    (gy * 60 + 30) as f32 / 255.0,
                    200.0 / 255.0,
                ]);
            }
        }
        let vbo_q = fx.upload_buffer(GL_ARRAY_BUFFER, &quad, GL_STATIC_DRAW);
        let vbo_i = fx.upload_buffer(GL_ARRAY_BUFFER, &inst_data, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo_q);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 8, ptr::null());

            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo_i);
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.vertex_attrib_divisor)(1, 1);
            (gl.enable_vertex_attrib_array)(2);
            (gl.vertex_attrib_pointer)(2, 3, GL_FLOAT, GL_FALSE, stride, (2 * size_of::<f32>()) as *const c_void);
            (gl.vertex_attrib_divisor)(2, 1);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.draw_arrays_instanced)(GL_TRIANGLES, 0, 6, 16);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo_q, vbo_i]);
        fx.delete_fbo_tex(fbo, tex);
        for gy in 0..4u32 {
            for gx in 0..4u32 {
                let exp = [(gx * 60 + 30) as u8, (gy * 60 + 30) as u8, 200, 255];
                check_pixel_rgba8(&format!("div({gx},{gy})"), sample_rgba8(&px, 64, gx * 16 + 8, gy * 16 + 8), exp, 1)?;
            }
        }
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "glVertexAttribDivisor 4x4 instanced grid".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_instanced_attrib_divisor", res)
}

fn test_pipe_multi_draw_arrays_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(mdi) = gl.multi_draw_arrays_indirect else {
        return CaseOutcome::Skip("glMultiDrawArraysIndirect unavailable".to_string());
    };
    let res = (|| {
        wd.beat("mdi_arrays", 0);
        const VS: &str = r#"#version 430 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aCol;
out vec3 vCol;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vCol = aCol; }
"#;
        const FS: &str = r#"#version 430 core
in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        let quads: [([f32; 4], [u8; 4]); 4] = [
            ([-1.0, -1.0, 0.0, 0.0], [230, 30, 30, 255]),
            ([ 0.0, -1.0, 1.0, 0.0], [30, 230, 30, 255]),
            ([-1.0,  0.0, 0.0, 1.0], [30, 30, 230, 255]),
            ([ 0.0,  0.0, 1.0, 1.0], [230, 230, 30, 255]),
        ];
        let mut verts: Vec<f32> = Vec::new();
        for &(r, c) in &quads {
            let [x0, y0, x1, y1] = r;
            let [cr, cg, cb] = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0];
            verts.extend_from_slice(&[
                x0, y0, cr, cg, cb,  x1, y0, cr, cg, cb,  x1, y1, cr, cg, cb,
                x0, y0, cr, cg, cb,  x1, y1, cr, cg, cb,  x0, y1, cr, cg, cb,
            ]);
        }
        // 4 DrawArraysIndirectCommand structs
        let cmds: [u32; 16] = [
            6, 1, 0, 0,
            6, 1, 6, 0,
            6, 1, 12, 0,
            6, 1, 18, 0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ibuf = fx.upload_buffer(GL_DRAW_INDIRECT_BUFFER, &cmds, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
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

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, ibuf);
            mdi(GL_TRIANGLES, ptr::null(), 4, 0);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo, ibuf]);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("q0", sample_rgba8(&px, 64, 16, 16), quads[0].1, 1)?;
        check_pixel_rgba8("q1", sample_rgba8(&px, 64, 48, 16), quads[1].1, 1)?;
        check_pixel_rgba8("q2", sample_rgba8(&px, 64, 16, 48), quads[2].1, 1)?;
        check_pixel_rgba8("q3", sample_rgba8(&px, 64, 48, 48), quads[3].1, 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "glMultiDrawArraysIndirect 4 draws verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_multi_draw_arrays_indirect", res)
}

fn test_pipe_multi_draw_elements_indirect(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(4, 3) { Ok(g) => g, Err(s) => return s };
    let Some(mdei) = gl.multi_draw_elements_indirect else {
        return CaseOutcome::Skip("glMultiDrawElementsIndirect unavailable".to_string());
    };
    let res = (|| {
        wd.beat("mdei_elements", 0);
        const VS: &str = r#"#version 430 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aCol;
out vec3 vCol;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vCol = aCol; }
"#;
        const FS: &str = r#"#version 430 core
in vec3 vCol;
out vec4 FragColor;
void main() { FragColor = vec4(vCol, 1.0); }
"#;
        let prog = gl.build_program(VS, FS)?;
        let quads: [([f32; 4], [u8; 4]); 4] = [
            ([-1.0, -1.0, 0.0, 0.0], [200, 50, 150, 255]),
            ([ 0.0, -1.0, 1.0, 0.0], [50, 200, 150, 255]),
            ([-1.0,  0.0, 0.0, 1.0], [150, 200, 50, 255]),
            ([ 0.0,  0.0, 1.0, 1.0], [50, 100, 220, 255]),
        ];
        let mut verts: Vec<f32> = Vec::new();
        for &(r, c) in &quads {
            let [x0, y0, x1, y1] = r;
            let [cr, cg, cb] = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0];
            verts.extend_from_slice(&[
                x0, y0, cr, cg, cb,
                x1, y0, cr, cg, cb,
                x1, y1, cr, cg, cb,
                x0, y1, cr, cg, cb,
            ]);
        }
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        // DrawElementsIndirectCommand: count, instanceCount, firstIndex, baseVertex, baseInstance
        let cmds: [u32; 20] = [
            6, 1, 0, 0, 0,
            6, 1, 0, 4, 0,
            6, 1, 0, 8, 0,
            6, 1, 0, 12, 0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let ebo = fx.upload_buffer(GL_ELEMENT_ARRAY_BUFFER, &indices, GL_STATIC_DRAW);
        let ibuf = fx.upload_buffer(GL_DRAW_INDIRECT_BUFFER, &cmds, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.bind_buffer)(GL_ELEMENT_ARRAY_BUFFER, ebo);
            let stride = (5 * size_of::<f32>()) as GLsizei;
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, stride, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 3, GL_FLOAT, GL_FALSE, stride, (2 * size_of::<f32>()) as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(prog);
            (gl.bind_buffer)(GL_DRAW_INDIRECT_BUFFER, ibuf);
            mdei(GL_TRIANGLES, GL_UNSIGNED_INT, ptr::null(), 4, 0);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo, ebo, ibuf]);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("q0", sample_rgba8(&px, 64, 16, 16), quads[0].1, 1)?;
        check_pixel_rgba8("q1", sample_rgba8(&px, 64, 48, 16), quads[1].1, 1)?;
        check_pixel_rgba8("q2", sample_rgba8(&px, 64, 16, 48), quads[2].1, 1)?;
        check_pixel_rgba8("q3", sample_rgba8(&px, 64, 48, 48), quads[3].1, 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "glMultiDrawElementsIndirect 4 indexed draws".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_multi_draw_elements_indirect", res)
}

fn test_pipe_geometry_shader_point_to_quad(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("geom_shader", 0);
        const VS: &str = r#"#version 330 core
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aCol;
out vec3 vCol;
void main() { gl_Position = vec4(aPos, 0.0, 1.0); vCol = aCol; }
"#;
        const GS: &str = r#"#version 330 core
layout(points) in;
layout(triangle_strip, max_vertices = 4) out;
in vec3 vCol[];
out vec3 gCol;
void main() {
    vec4 c = gl_in[0].gl_Position;
    float r = 0.35;
    gCol = vCol[0];
    gl_Position = c + vec4(-r, -r, 0.0, 0.0); EmitVertex();
    gl_Position = c + vec4( r, -r, 0.0, 0.0); EmitVertex();
    gl_Position = c + vec4(-r,  r, 0.0, 0.0); EmitVertex();
    gl_Position = c + vec4( r,  r, 0.0, 0.0); EmitVertex();
    EndPrimitive();
}
"#;
        const FS: &str = r#"#version 330 core
in vec3 gCol;
out vec4 FragColor;
void main() { FragColor = vec4(gCol, 1.0); }
"#;
        let prog = gl.build_vs_gs_fs(VS, GS, FS)?;
        let pts: [f32; 20] = [
            -0.5, -0.5, 1.0, 0.0, 0.0,
             0.5, -0.5, 0.0, 1.0, 0.0,
            -0.5,  0.5, 0.0, 0.0, 1.0,
             0.5,  0.5, 1.0, 1.0, 0.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &pts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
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

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (gl.use_program)(prog);
            (fx.wgl().gl_draw_arrays)(GL_POINTS, 0, 4);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo]);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("pt0", sample_rgba8(&px, 64, 16, 16), [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("pt1", sample_rgba8(&px, 64, 48, 16), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("pt2", sample_rgba8(&px, 64, 16, 48), [0, 0, 255, 255], 1)?;
        check_pixel_rgba8("pt3", sample_rgba8(&px, 64, 48, 48), [255, 255, 0, 255], 1)?;
        check_pixel_rgba8("center_gap", sample_rgba8(&px, 64, 32, 32), [0, 0, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GS point->quad expansion 4 quads verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_geometry_shader_point_to_quad", res)
}

fn test_pipe_transform_feedback_capture(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("tfb_capture", 0);
        const VS_TFB: &str = r#"#version 330 core
layout(location = 0) in vec4 aIn;
out vec4 vOut;
void main() {
    vOut = aIn * vec4(2.0, -3.0, 0.5, 1.0) + vec4(1.0, 4.0, -2.0, 0.25);
}
"#;
        let prog = gl.build_tfb_program(VS_TFB, &["vOut"])?;
        const COUNT: usize = 64;
        let mut input = Vec::with_capacity(COUNT * 4);
        let mut expected = Vec::with_capacity(COUNT * 4);
        for i in 0..COUNT {
            let v = [i as f32, (i as f32) * 0.5, -1.0 + i as f32 * 0.1, 2.0];
            input.extend_from_slice(&v);
            expected.extend_from_slice(&[v[0] * 2.0 + 1.0, v[1] * -3.0 + 4.0, v[2] * 0.5 - 2.0, v[3] + 0.25]);
        }
        let in_vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &input, GL_STATIC_DRAW);
        let out_vbo = fx.create_empty_buffer(GL_TRANSFORM_FEEDBACK_BUFFER, COUNT * 16, GL_STATIC_READ);
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, in_vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 4, GL_FLOAT, GL_FALSE, 16, ptr::null());

            (fx.wgl().gl_enable)(GL_RASTERIZER_DISCARD);
            (gl.use_program)(prog);
            (gl.bind_buffer_base)(GL_TRANSFORM_FEEDBACK_BUFFER, 0, out_vbo);
            (gl.begin_transform_feedback)(GL_POINTS);
            (fx.wgl().gl_draw_arrays)(GL_POINTS, 0, COUNT as GLsizei);
            (gl.end_transform_feedback)();
            (fx.wgl().gl_disable)(GL_RASTERIZER_DISCARD);
            (fx.wgl().gl_finish)();

            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
            (gl.delete_program)(prog);
        }
        let out: Vec<f32> = fx.readback_buffer(GL_TRANSFORM_FEEDBACK_BUFFER, out_vbo, COUNT * 4);
        fx.delete_buffers(&[in_vbo, out_vbo]);
        let crc = verify_f32_approx(&out, &expected, 1e-4)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "Transform Feedback 64x vec4 exact".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_transform_feedback_capture", res)
}

// ---------------------------------------------------------------------------
// Pipeline States (15 tests)
// ---------------------------------------------------------------------------
fn test_pipe_blend_alpha(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blend_alpha", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 1.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_BLEND);
            (gl.blend_equation)(GL_FUNC_ADD);
            (fx.wgl().gl_blend_func)(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        }
        fx.draw_solid_quad(1.0, 0.0, 0.0, 0.5, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        // R=128, G=0, B=128, A=0.5*0.5 + 1.0*0.5 = 0.75 (191)
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [128, 0, 128, 191], 3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "alpha blend SRC_ALPHA/ONE_MINUS_SRC_ALPHA".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_blend_alpha", res)
}

fn test_pipe_blend_add(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blend_add", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.2, 0.3, 0.1, 0.5);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_BLEND);
            (gl.blend_equation)(GL_FUNC_ADD);
            (fx.wgl().gl_blend_func)(GL_ONE, GL_ONE);
        }
        fx.draw_solid_quad(0.4, 0.2, 0.5, 0.5, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [153, 128, 153, 255], 3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "additive blend ONE/ONE verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_blend_add", res)
}

fn test_pipe_blend_sub(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blend_sub", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.8, 0.6, 0.4, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_BLEND);
            (gl.blend_equation)(GL_FUNC_REVERSE_SUBTRACT);
            (fx.wgl().gl_blend_func)(GL_ONE, GL_ONE);
        }
        fx.draw_solid_quad(0.3, 0.2, 0.1, 0.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        // dst - src = (0.5, 0.4, 0.3, 1.0) = [128, 102, 77, 255]
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [128, 102, 77, 255], 3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_FUNC_REVERSE_SUBTRACT verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_blend_sub", res)
}

fn test_pipe_blend_min_max(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("blend_min_max", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 32);
            (fx.wgl().gl_clear_color)(0.2, 0.8, 0.5, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_BLEND);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(0, 0, 32, 32);
            (gl.blend_equation)(GL_MIN);
        }
        fx.draw_solid_quad(0.7, 0.3, 0.5, 1.0, 0.0);
        unsafe {
            (fx.wgl().gl_scissor)(32, 0, 32, 32);
            (gl.blend_equation)(GL_MAX);
        }
        fx.draw_solid_quad(0.7, 0.3, 0.5, 1.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 64, 32);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("min_left", sample_rgba8(&px, 64, 16, 16), [51, 77, 128, 255], 3)?;
        check_pixel_rgba8("max_right", sample_rgba8(&px, 64, 48, 16), [179, 204, 128, 255], 3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GL_MIN + GL_MAX blend equations verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_blend_min_max", res)
}

fn test_pipe_color_mask(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("color_mask", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.1, 0.8, 0.1, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_color_mask)(GL_TRUE, GL_FALSE, GL_TRUE, GL_FALSE);
        }
        fx.draw_solid_quad(0.9, 0.1, 0.9, 0.0, 0.0);
        unsafe { (fx.wgl().gl_color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE); }
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [230, 204, 230, 255], 3)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "glColorMask(T,F,T,F) preserved G & A".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_color_mask", res)
}

fn create_fbo_with_d24s8(fx: &GlFixture, w: u32, h: u32) -> Result<(GLuint, GLuint, GLuint), String> {
    let gl = fx.gl.as_ref().ok_or("GL 3.3 required")?;
    let (fbo, tex) = fx.create_fbo_rgba8(w, h)?;
    let mut rbo: GLuint = 0;
    unsafe {
        (gl.gen_renderbuffers)(1, &mut rbo);
        (gl.bind_renderbuffer)(GL_RENDERBUFFER, rbo);
        (gl.renderbuffer_storage)(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8 as GLenum, w as GLsizei, h as GLsizei);
        (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
        (gl.framebuffer_renderbuffer)(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbo);
    }
    let st = unsafe { (gl.check_framebuffer_status)(GL_FRAMEBUFFER) };
    if st != GL_FRAMEBUFFER_COMPLETE {
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        return Err(format!("D24S8 FBO incomplete: 0x{st:04X}"));
    }
    Ok((fbo, tex, rbo))
}

fn test_pipe_depth_less(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("depth_less", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.0); // win depth 0.5
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.5); // win depth 0.75 (rejected)
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, -0.5); // win depth 0.25 (wins)
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 0, 255, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_LESS depth test verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_depth_less", res)
}

fn test_pipe_depth_greater(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("depth_greater", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(0.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_GREATER);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.4); // 0.3
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.6); // 0.8 (wins)
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.0); // 0.5 (rejected)
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [255, 0, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_GREATER depth test verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_depth_greater", res)
}

fn test_pipe_depth_equal(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("depth_equal", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 32, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_ALWAYS);
        }
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.0); // write z=0.0
        unsafe { (fx.wgl().gl_depth_func)(GL_EQUAL); }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.0); // matches -> GREEN
        fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, -0.2); // mismatches -> rejected
        let px = fx.read_fbo_rgba8(fbo, 32, 32);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        let crc = verify_rgba8_solid(&px, 32, 32, 32 * 4, [0, 255, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc), notes: "GL_EQUAL depth test verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_depth_equal", res)
}

fn test_pipe_stencil_replace(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("stencil_replace", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 64, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 32);
            (fx.wgl().gl_clear_color)(0.1, 0.1, 0.1, 1.0);
            (fx.wgl().gl_clear_stencil)(0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_STENCIL_TEST);
            (fx.wgl().gl_stencil_func)(GL_ALWAYS, 1, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_REPLACE);
            (fx.wgl().gl_color_mask)(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(0, 0, 32, 32);
        }
        fx.draw_solid_quad(1.0, 1.0, 1.0, 1.0, 0.0);
        unsafe {
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 1, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
        }
        fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 64, 32);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("left", sample_rgba8(&px, 64, 16, 16), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("right", sample_rgba8(&px, 64, 48, 16), [26, 26, 26, 255], 2)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GL_REPLACE stencil test verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_stencil_replace", res)
}

fn test_pipe_stencil_incr(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("stencil_incr", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 60, 32)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 60, 32);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_stencil)(0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_STENCIL_TEST);
            (fx.wgl().gl_stencil_func)(GL_ALWAYS, 0, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_INCR);
            (fx.wgl().gl_color_mask)(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            for w in [60, 40, 20] {
                (fx.wgl().gl_scissor)(0, 0, w, 32);
                fx.draw_solid_quad(1.0, 1.0, 1.0, 1.0, 0.0);
            }
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 3, 0xFF);
            fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.0);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 2, 0xFF);
            fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, 0.0);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 1, 0xFF);
            fx.draw_solid_quad(0.0, 0.0, 1.0, 1.0, 0.0);
        }
        let px = fx.read_fbo_rgba8(fbo, 60, 32);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("cnt3", sample_rgba8(&px, 60, 10, 16), [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("cnt2", sample_rgba8(&px, 60, 30, 16), [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("cnt1", sample_rgba8(&px, 60, 50, 16), [0, 0, 255, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GL_INCR stencil 1/2/3 bands verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_stencil_incr", res)
}

fn test_pipe_stencil_invert(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("stencil_invert", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear_stencil)(0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_STENCIL_TEST);
            (fx.wgl().gl_stencil_func)(GL_ALWAYS, 0, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_INVERT);
            (fx.wgl().gl_color_mask)(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(16, 16, 32, 32);
        }
        fx.draw_solid_quad(1.0, 1.0, 1.0, 1.0, 0.0);
        unsafe {
            (fx.wgl().gl_disable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_color_mask)(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            (fx.wgl().gl_stencil_func)(GL_EQUAL, 0xFF, 0xFF);
            (fx.wgl().gl_stencil_op)(GL_KEEP, GL_KEEP, GL_KEEP);
        }
        fx.draw_solid_quad(1.0, 1.0, 0.0, 1.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        unsafe { (gl.delete_renderbuffers)(1, &rbo); }
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("center", sample_rgba8(&px, 64, 32, 32), [255, 255, 0, 255], 1)?;
        check_pixel_rgba8("border", sample_rgba8(&px, 64, 4, 4), [0, 0, 0, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GL_INVERT 0x00->0xFF stencil verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_stencil_invert", res)
}

fn test_pipe_face_culling(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("face_culling", 0);
        // Left half: CCW triangle (front); Right half: CW triangle (back)
        let verts: [f32; 24] = [
            // Left CCW
            -0.9, -0.9, 0.0, 0.0,
            -0.1, -0.9, 1.0, 0.0,
            -0.5,  0.9, 0.5, 1.0,
            // Right CW
             0.1, -0.9, 0.0, 0.0,
             0.5,  0.9, 0.5, 1.0,
             0.9, -0.9, 1.0, 0.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &verts, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 1.0, 1.0, 1.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);
        }

        let draw_mode = |enable: bool, mode: GLenum| -> Vec<u8> {
            unsafe {
                (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
                (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
                if enable {
                    (fx.wgl().gl_enable)(GL_CULL_FACE);
                    (fx.wgl().gl_cull_face)(mode);
                } else {
                    (fx.wgl().gl_disable)(GL_CULL_FACE);
                }
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            fx.read_fbo_rgba8(fbo, 64, 64)
        };

        let px_back = draw_mode(true, GL_BACK);
        let px_front = draw_mode(true, GL_FRONT);
        let px_none = draw_mode(false, GL_BACK);

        unsafe {
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        fx.delete_buffers(&[vbo]);
        fx.delete_fbo_tex(fbo, tex);

        // GL_BACK culls right CW, keeps left CCW
        check_pixel_rgba8("cull_back_left", sample_rgba8(&px_back, 64, 16, 16), [255, 255, 255, 255], 1)?;
        check_pixel_rgba8("cull_back_right", sample_rgba8(&px_back, 64, 48, 16), [0, 0, 0, 255], 1)?;
        // GL_FRONT culls left CCW, keeps right CW
        check_pixel_rgba8("cull_front_left", sample_rgba8(&px_front, 64, 16, 16), [0, 0, 0, 255], 1)?;
        check_pixel_rgba8("cull_front_right", sample_rgba8(&px_front, 64, 48, 16), [255, 255, 255, 255], 1)?;
        // Disabled keeps both
        check_pixel_rgba8("cull_none_left", sample_rgba8(&px_none, 64, 16, 16), [255, 255, 255, 255], 1)?;
        check_pixel_rgba8("cull_none_right", sample_rgba8(&px_none, 64, 48, 16), [255, 255, 255, 255], 1)?;

        Ok(TestMetrics { frames: 3, crc32: Some(crc32(&px_back) ^ crc32(&px_front)), notes: "GL_FRONT / GL_BACK / NONE culling verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_face_culling", res)
}

fn test_pipe_scissor_test(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("scissor_test", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        unsafe {
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (fx.wgl().gl_clear_color)(0.0, 0.0, 1.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_SCISSOR_TEST);
            (fx.wgl().gl_scissor)(16, 16, 32, 32);
        }
        fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.0);
        let px = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_fbo_tex(fbo, tex);
        check_pixel_rgba8("outside(4,4)", sample_rgba8(&px, 64, 4, 4), [0, 0, 255, 255], 1)?;
        check_pixel_rgba8("inside(32,32)", sample_rgba8(&px, 64, 32, 32), [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("outside(60,60)", sample_rgba8(&px, 64, 60, 60), [0, 0, 255, 255], 1)?;
        Ok(TestMetrics { frames: 1, crc32: Some(crc32(&px)), notes: "GL_SCISSOR_TEST [16..48]^2 verified".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_scissor_test", res)
}

fn test_pipe_polygon_mode_wireframe(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("polygon_wireframe", 0);
        // Single large triangle so interior (32, 24) has zero diagonal edge
        let tri: [f32; 12] = [
            -0.8, -0.8, 0.0, 0.0,
             0.8, -0.8, 1.0, 0.0,
             0.0,  0.8, 0.5, 1.0,
        ];
        let vbo = fx.upload_buffer(GL_ARRAY_BUFFER, &tri, GL_STATIC_DRAW);
        let (fbo, tex) = fx.create_fbo_rgba8(64, 64)?;
        let mut vao: GLuint = 0;
        unsafe {
            (gl.gen_vertex_arrays)(1, &mut vao);
            (gl.bind_vertex_array)(vao);
            (gl.bind_buffer)(GL_ARRAY_BUFFER, vbo);
            (gl.enable_vertex_attrib_array)(0);
            (gl.vertex_attrib_pointer)(0, 2, GL_FLOAT, GL_FALSE, 16, ptr::null());
            (gl.enable_vertex_attrib_array)(1);
            (gl.vertex_attrib_pointer)(1, 2, GL_FLOAT, GL_FALSE, 16, 8 as *const c_void);

            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 64, 64);
            (gl.use_program)(fx.prog_solid);
            (gl.uniform4f)(fx.uniform_loc(fx.prog_solid, "uColor"), 1.0, 1.0, 1.0, 1.0);
            (gl.uniform1f)(fx.uniform_loc(fx.prog_solid, "uZ"), 0.0);

            // FILL
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_polygon_mode)(GL_FRONT_AND_BACK, GL_FILL);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 3);
        }
        let px_fill = fx.read_fbo_rgba8(fbo, 64, 64);

        unsafe {
            // LINE
            (fx.wgl().gl_clear_color)(0.0, 0.0, 0.0, 1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT);
            (fx.wgl().gl_polygon_mode)(GL_FRONT_AND_BACK, GL_LINE);
            (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 3);
            (fx.wgl().gl_polygon_mode)(GL_FRONT_AND_BACK, GL_FILL);
            (gl.bind_vertex_array)(0);
            (gl.delete_vertex_arrays)(1, &vao);
        }
        let px_line = fx.read_fbo_rgba8(fbo, 64, 64);
        fx.delete_buffers(&[vbo]);
        fx.delete_fbo_tex(fbo, tex);

        check_pixel_rgba8("fill_interior", sample_rgba8(&px_fill, 64, 32, 24), [255, 255, 255, 255], 1)?;
        check_pixel_rgba8("line_interior_empty", sample_rgba8(&px_line, 64, 32, 24), [0, 0, 0, 255], 1)?;
        let line_lit = px_line.as_chunks::<4>().0.iter().filter(|p| p[0] > 200).count();
        let fill_lit = px_fill.as_chunks::<4>().0.iter().filter(|p| p[0] > 200).count();
        if line_lit < 40 || line_lit >= fill_lit {
            return Err(format!("GL_LINE lit={line_lit} vs GL_FILL lit={fill_lit} unexpected"));
        }
        Ok(TestMetrics { frames: 2, crc32: Some(crc32(&px_line)), notes: format!("GL_LINE lit={line_lit} vs GL_FILL lit={fill_lit}"), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_polygon_mode_wireframe", res)
}

fn test_pipe_sampler_objects(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("sampler_objects", 0);
        const FS_SAMP: &str = r#"#version 330 core
uniform sampler2D uTex;
uniform vec2 uCoord;
out vec4 FragColor;
void main() { FragColor = texture(uTex, uCoord); }
"#;
        let prog = gl.build_program(QUAD_VS_330, FS_SAMP)?;
        let (fbo, fbo_tex) = fx.create_fbo_rgba8(8, 8)?;
        let tex_px: [u8; 16] = [
            255, 0, 0, 255,     0, 255, 0, 255,
            0, 0, 255, 255,     255, 255, 255, 255,
        ];
        let mut tex: GLuint = 0;
        let mut samplers = [0u32; 4];
        unsafe {
            (fx.wgl().gl_gen_textures)(1, &mut tex);
            (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
            (fx.wgl().gl_tex_image_2d)(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, tex_px.as_ptr() as *const c_void);

            (gl.gen_samplers)(4, samplers.as_mut_ptr());
            let configs: [(GLint, GLint); 4] = [
                (GL_NEAREST, GL_CLAMP_TO_EDGE),
                (GL_NEAREST, GL_REPEAT),
                (GL_NEAREST, GL_MIRRORED_REPEAT),
                (GL_LINEAR, GL_CLAMP_TO_EDGE),
            ];
            for (i, &(filt, wrap)) in configs.iter().enumerate() {
                (gl.sampler_parameteri)(samplers[i], GL_TEXTURE_MIN_FILTER, filt);
                (gl.sampler_parameteri)(samplers[i], GL_TEXTURE_MAG_FILTER, filt);
                (gl.sampler_parameteri)(samplers[i], GL_TEXTURE_WRAP_S, wrap);
                (gl.sampler_parameteri)(samplers[i], GL_TEXTURE_WRAP_T, wrap);
            }
        }

        let loc_tex = fx.uniform_loc(prog, "uTex");
        let loc_uv = fx.uniform_loc(prog, "uCoord");
        let loc_z = fx.uniform_loc(prog, "uZ");

        let sample_with = |s_idx: usize, u: f32, v: f32| -> [u8; 4] {
            unsafe {
                (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
                (fx.wgl().gl_viewport)(0, 0, 8, 8);
                (gl.use_program)(prog);
                (gl.active_texture)(GL_TEXTURE0);
                (fx.wgl().gl_bind_texture)(GL_TEXTURE_2D, tex);
                (gl.bind_sampler)(0, samplers[s_idx]);
                (gl.uniform1i)(loc_tex, 0);
                (gl.uniform2f)(loc_uv, u, v);
                (gl.uniform1f)(loc_z, 0.0);
                (gl.bind_vertex_array)(fx.quad_vao);
                (fx.wgl().gl_draw_arrays)(GL_TRIANGLES, 0, 6);
            }
            let px = fx.read_fbo_rgba8(fbo, 8, 8);
            sample_rgba8(&px, 8, 4, 4)
        };

        let c_clamp = sample_with(0, 1.25, 0.25); // clamp->(1.0,0.25)=Green
        let c_repeat = sample_with(1, 1.25, 0.25); // repeat->(0.25,0.25)=Red
        let c_mirror_a = sample_with(2, 1.25, 0.25); // mirror->(0.75,0.25)=Green
        let c_mirror_b = sample_with(2, 1.75, 0.25); // mirror->(0.25,0.25)=Red
        let c_linear = sample_with(3, 0.5, 0.25); // linear mid Red/Green -> [128,128,0,255]

        unsafe {
            (gl.bind_sampler)(0, 0);
            (gl.delete_samplers)(4, samplers.as_ptr());
            (gl.delete_program)(prog);
        }
        fx.delete_textures(&[tex]);
        fx.delete_fbo_tex(fbo, fbo_tex);

        check_pixel_rgba8("clamp", c_clamp, [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("repeat", c_repeat, [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("mirror_a", c_mirror_a, [0, 255, 0, 255], 1)?;
        check_pixel_rgba8("mirror_b", c_mirror_b, [255, 0, 0, 255], 1)?;
        check_pixel_rgba8("linear", c_linear, [128, 128, 0, 255], 3)?;
        Ok(TestMetrics { frames: 5, crc32: Some(crc32(&c_linear)), notes: "glGenSamplers nearest/linear + clamp/repeat/mirror".into(), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_sampler_objects", res)
}

// ---------------------------------------------------------------------------
// Queries (4 tests)
// ---------------------------------------------------------------------------
fn test_pipe_query_time_elapsed(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_time_elapsed", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(128, 128)?;
        let mut q: GLuint = 0;
        let mut elapsed_ns: GLuint64 = 0;
        unsafe {
            (gl.gen_queries)(1, &mut q);
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 128, 128);
            (gl.begin_query)(GL_TIME_ELAPSED, q);
            for i in 0..16u32 {
                fx.draw_solid_quad((i * 15) as f32 / 255.0, 0.5, 0.5, 1.0, 0.0);
            }
            (gl.end_query)(GL_TIME_ELAPSED);
            (fx.wgl().gl_finish)();
            (gl.get_query_objectui64v)(q, GL_QUERY_RESULT, &mut elapsed_ns);
            (gl.delete_queries)(1, &q);
        }
        fx.delete_fbo_tex(fbo, tex);
        if elapsed_ns == 0 || elapsed_ns > 10_000_000_000 {
            return Err(format!("GL_TIME_ELAPSED out of sane range: {elapsed_ns} ns"));
        }
        Ok(TestMetrics {
            frames: 16,
            notes: format!("GL_TIME_ELAPSED = {:.3} us", elapsed_ns as f64 / 1000.0),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_query_time_elapsed", res)
}

fn test_pipe_query_timestamp_monotonic(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_timestamp", 0);
        let (fbo, tex) = fx.create_fbo_rgba8(128, 128)?;
        let mut qs = [0u32; 2];
        let mut t0: GLuint64 = 0;
        let mut t1: GLuint64 = 0;
        unsafe {
            (gl.gen_queries)(2, qs.as_mut_ptr());
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 128, 128);
            (gl.query_counter)(qs[0], GL_TIMESTAMP);
            for i in 0..16u32 {
                fx.draw_solid_quad(0.3, (i * 12) as f32 / 255.0, 0.7, 1.0, 0.0);
            }
            (gl.query_counter)(qs[1], GL_TIMESTAMP);
            (fx.wgl().gl_finish)();
            (gl.get_query_objectui64v)(qs[0], GL_QUERY_RESULT, &mut t0);
            (gl.get_query_objectui64v)(qs[1], GL_QUERY_RESULT, &mut t1);
            (gl.delete_queries)(2, qs.as_ptr());
        }
        fx.delete_fbo_tex(fbo, tex);
        if t1 < t0 {
            return Err(format!("GL_TIMESTAMP not monotonic: t0={t0}, t1={t1}"));
        }
        Ok(TestMetrics {
            frames: 16,
            notes: format!("GL_TIMESTAMP delta={} ns (t0={t0})", t1 - t0),
            ..Default::default()
        })
    })();
    finish_case(fx, "gl_pipe_query_timestamp_monotonic", res)
}

fn test_pipe_query_samples_passed(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_samples_passed", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 32, 32)?;
        let mut qs = [0u32; 2];
        let mut visible: GLuint = 0;
        let mut occluded: GLuint = 0;
        unsafe {
            (gl.gen_queries)(2, qs.as_mut_ptr());
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);

            (gl.begin_query)(GL_SAMPLES_PASSED, qs[0]);
            fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.5); // visible
            (gl.end_query)(GL_SAMPLES_PASSED);

            (gl.begin_query)(GL_SAMPLES_PASSED, qs[1]);
            fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.5); // occluded behind -0.5
            (gl.end_query)(GL_SAMPLES_PASSED);

            (fx.wgl().gl_finish)();
            (gl.get_query_objectuiv)(qs[0], GL_QUERY_RESULT, &mut visible);
            (gl.get_query_objectuiv)(qs[1], GL_QUERY_RESULT, &mut occluded);
            (gl.delete_queries)(2, qs.as_ptr());
            (gl.delete_renderbuffers)(1, &rbo);
        }
        fx.delete_fbo_tex(fbo, tex);
        if visible != 1024 {
            return Err(format!("GL_SAMPLES_PASSED visible={visible}, expected 1024"));
        }
        if occluded != 0 {
            return Err(format!("GL_SAMPLES_PASSED occluded={occluded}, expected 0"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("SAMPLES_PASSED visible={visible}, occluded={occluded}"), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_query_samples_passed", res)
}

fn test_pipe_query_any_samples_passed(fx: &GlFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let gl = match fx.require_gl(3, 3) { Ok(g) => g, Err(s) => return s };
    let res = (|| {
        wd.beat("query_any_samples", 0);
        let (fbo, tex, rbo) = create_fbo_with_d24s8(fx, 32, 32)?;
        let mut qs = [0u32; 2];
        let mut vis: GLuint = 0;
        let mut occ: GLuint = 0;
        unsafe {
            (gl.gen_queries)(2, qs.as_mut_ptr());
            (gl.bind_framebuffer)(GL_FRAMEBUFFER, fbo);
            (fx.wgl().gl_viewport)(0, 0, 32, 32);
            (fx.wgl().gl_clear_depth)(1.0);
            (fx.wgl().gl_clear)(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            (fx.wgl().gl_enable)(GL_DEPTH_TEST);
            (fx.wgl().gl_depth_func)(GL_LESS);

            (gl.begin_query)(GL_ANY_SAMPLES_PASSED, qs[0]);
            fx.draw_solid_quad(0.0, 1.0, 0.0, 1.0, -0.5);
            (gl.end_query)(GL_ANY_SAMPLES_PASSED);

            (gl.begin_query)(GL_ANY_SAMPLES_PASSED, qs[1]);
            fx.draw_solid_quad(1.0, 0.0, 0.0, 1.0, 0.5);
            (gl.end_query)(GL_ANY_SAMPLES_PASSED);

            (fx.wgl().gl_finish)();
            (gl.get_query_objectuiv)(qs[0], GL_QUERY_RESULT, &mut vis);
            (gl.get_query_objectuiv)(qs[1], GL_QUERY_RESULT, &mut occ);
            (gl.delete_queries)(2, qs.as_ptr());
            (gl.delete_renderbuffers)(1, &rbo);
        }
        fx.delete_fbo_tex(fbo, tex);
        if vis == 0 || occ != 0 {
            return Err(format!("GL_ANY_SAMPLES_PASSED vis={vis} (want 1), occ={occ} (want 0)"));
        }
        Ok(TestMetrics { frames: 1, notes: format!("ANY_SAMPLES_PASSED vis={vis}, occ={occ}"), ..Default::default() })
    })();
    finish_case(fx, "gl_pipe_query_any_samples_passed", res)
}
