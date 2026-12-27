//! Vulkan Pipelines, Blend, Rasterizer, Vertex/Indirect Draw, Descriptors, Samplers,
//! Compute & Queries deep tests (44 tests: `vk_pipe_*`, `vk_compute_*`).

use crate::backends::vulkan::fixture::{
    align_up, build_compute_pipeline, build_graphics_pipeline, cmd_img_barrier, cmd_mem_barrier,
    cmd_set_full_vp_scissor, fill_prng_u32, GfxPipeCfg, ImageSpec, VkFixture, ONE_MIB,
};
use crate::backends::vulkan::spirv;
use crate::backends::vulkan::sync_ordering::FixtureCaseFn;
use crate::backends::CaseOutcome;
use crate::crc::{crc32, crc32_u32};
use crate::report::TestMetrics;
use crate::watchdog::WatchdogHandle;
use ash::vk;

pub const CASES: &[(&str, FixtureCaseFn)] = &[
    // Blend modes (6)
    ("vk_pipe_blend_alpha", test_blend_alpha),
    ("vk_pipe_blend_additive", test_blend_additive),
    ("vk_pipe_blend_subtract", test_blend_subtract),
    ("vk_pipe_blend_min", test_blend_min),
    ("vk_pipe_blend_max", test_blend_max),
    ("vk_pipe_blend_color_write_mask_r_only", test_blend_color_write_mask_r_only),
    // Rasterizer (8)
    ("vk_pipe_raster_cull_front", test_raster_cull_front),
    ("vk_pipe_raster_cull_back", test_raster_cull_back),
    ("vk_pipe_raster_cull_none", test_raster_cull_none),
    ("vk_pipe_raster_scissor_clip", test_raster_scissor_clip),
    ("vk_pipe_raster_viewport_subrect", test_raster_viewport_subrect),
    ("vk_pipe_raster_depth_bias", test_raster_depth_bias),
    ("vk_pipe_raster_line_list", test_raster_line_list),
    ("vk_pipe_raster_triangle_strip", test_raster_triangle_strip),
    // Vertex & Draw (8)
    ("vk_pipe_draw_indexed_u16", test_draw_indexed_u16),
    ("vk_pipe_draw_indexed_u32", test_draw_indexed_u32),
    ("vk_pipe_draw_vertex_offset", test_draw_vertex_offset),
    ("vk_pipe_draw_first_instance", test_draw_first_instance),
    ("vk_pipe_draw_instanced_64_quads", test_draw_instanced_64_quads),
    ("vk_pipe_draw_indirect_4_cmds", test_draw_indirect_4_cmds),
    ("vk_pipe_draw_indexed_indirect", test_draw_indexed_indirect),
    ("vk_pipe_push_constants_128b", test_push_constants_128b),
    // Descriptors & Samplers (11)
    ("vk_pipe_desc_ubo_static", test_desc_ubo_static),
    ("vk_pipe_desc_ubo_dynamic_8_offsets", test_desc_ubo_dynamic_8_offsets),
    ("vk_pipe_desc_ssbo_rw", test_desc_ssbo_rw),
    ("vk_pipe_desc_storage_image_load_store", test_desc_storage_image_load_store),
    ("vk_pipe_sampler_nearest_vs_linear", test_sampler_nearest_vs_linear),
    ("vk_pipe_sampler_address_clamp", test_sampler_address_clamp),
    ("vk_pipe_sampler_address_repeat", test_sampler_address_repeat),
    ("vk_pipe_sampler_address_mirrored_repeat", test_sampler_address_mirrored_repeat),
    ("vk_pipe_desc_pool_reset_20x", test_desc_pool_reset_20x),
    ("vk_pipe_desc_set_churn_256", test_desc_set_churn_256),
    ("vk_pipe_desc_update_between_submits", test_desc_update_between_submits),
    // Compute & Queries & Pipeline Cache (11)
    ("vk_compute_ssbo_1m_elements", test_compute_ssbo_1m_elements),
    ("vk_compute_shared_mem_reduction", test_compute_shared_mem_reduction),
    ("vk_compute_atomic_add_65536", test_compute_atomic_add_65536),
    ("vk_compute_dispatch_indirect", test_compute_dispatch_indirect),
    ("vk_compute_2d_dispatch_64x64_image", test_compute_2d_dispatch_64x64_image),
    ("vk_compute_3d_dispatch_16x16x8", test_compute_3d_dispatch_16x16x8),
    ("vk_compute_multi_ssbo_xor_add", test_compute_multi_ssbo_xor_add),
    ("vk_pipe_query_occlusion_visible_vs_culled", test_query_occlusion_visible_vs_culled),
    ("vk_pipe_query_timestamp_monotonic", test_query_timestamp_monotonic),
    ("vk_pipe_pipeline_cache_serialize_recreate", test_pipeline_cache_serialize_recreate),
    ("vk_pipe_spec_constants_compute", test_spec_constants_compute),
    ("vk_pipe_conditional_rendering", test_pipe_conditional_rendering),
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
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(16),
        ],
    )
}

// ---------------------------------------------------------------------------
// 1..6: Blend Modes
// ---------------------------------------------------------------------------

fn run_blend_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    clear_rgba: [f32; 4],
    draw_rgba: [f32; 4],
    blend: vk::PipelineColorBlendAttachmentState,
    exp_rgba: [u8; 4],
    label: &str,
) -> CaseOutcome {
    wd.beat("pipe_blend", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        gcfg.blend_attachments = vec![blend];
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let pc: [f32; 12] = [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                draw_rgba[0], draw_rgba[1], draw_rgba[2], draw_rgba[3],
            ];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: clear_rgba } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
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
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let p = &px[0..4];
            if !near_u8(p[0], exp_rgba[0], 3)
                || !near_u8(p[1], exp_rgba[1], 3)
                || !near_u8(p[2], exp_rgba[2], 3)
                || !near_u8(p[3], exp_rgba[3], 3)
            {
                return Err(format!("{label}: got {p:?}, exp ~{exp_rgba:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("{label} -> {p:?} exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_blend_alpha(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD);
    run_blend_test(fix, wd, [0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.5], b, [128, 0, 128, 128], "blend_alpha")
}

fn test_blend_additive(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD);
    run_blend_test(
        fix, wd,
        [60.0 / 255.0, 80.0 / 255.0, 100.0 / 255.0, 1.0],
        [100.0 / 255.0, 50.0 / 255.0, 40.0 / 255.0, 1.0],
        b, [160, 130, 140, 255], "blend_additive",
    )
}

fn test_blend_subtract(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::SUBTRACT)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .alpha_blend_op(vk::BlendOp::ADD);
    run_blend_test(
        fix, wd,
        [50.0 / 255.0, 40.0 / 255.0, 30.0 / 255.0, 1.0],
        [200.0 / 255.0, 150.0 / 255.0, 100.0 / 255.0, 1.0],
        b, [150, 110, 70, 255], "blend_subtract",
    )
}

fn test_blend_min(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::MIN)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::MIN);
    run_blend_test(
        fix, wd,
        [200.0 / 255.0, 50.0 / 255.0, 180.0 / 255.0, 1.0],
        [80.0 / 255.0, 220.0 / 255.0, 100.0 / 255.0, 1.0],
        b, [80, 50, 100, 255], "blend_min",
    )
}

fn test_blend_max(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ONE)
        .color_blend_op(vk::BlendOp::MAX)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::MAX);
    run_blend_test(
        fix, wd,
        [200.0 / 255.0, 50.0 / 255.0, 180.0 / 255.0, 1.0],
        [80.0 / 255.0, 220.0 / 255.0, 100.0 / 255.0, 1.0],
        b, [200, 220, 180, 255], "blend_max",
    )
}

fn test_blend_color_write_mask_r_only(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let b = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::R);
    run_blend_test(
        fix, wd,
        [10.0 / 255.0, 120.0 / 255.0, 200.0 / 255.0, 1.0],
        [250.0 / 255.0, 250.0 / 255.0, 250.0 / 255.0, 1.0],
        b, [250, 120, 200, 255], "color_write_mask_r_only",
    )
}

// ---------------------------------------------------------------------------
// 7..14: Rasterizer States
// ---------------------------------------------------------------------------

fn run_cull_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    cull_mode: vk::CullModeFlags,
    expect_left_green: bool,
    expect_right_red: bool,
    label: &str,
) -> CaseOutcome {
    wd.beat("pipe_cull", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;

        // In Vulkan screen space (+Y down):
        // Left green triangle: (-0.9,-0.8) -> (-0.1,-0.8) -> (-0.5, 0.8) has positive signed area (CLOCKWISE in Vulkan!).
        // Right red triangle: (0.1,-0.8) -> (0.5, 0.8) -> (0.9,-0.8) has negative signed area (COUNTER_CLOCKWISE in Vulkan!).
        // With front_face = COUNTER_CLOCKWISE: Right=FRONT, Left=BACK!
        let verts = [
            // Left (BACK = CW): green
            PosColVtx { pos: [-0.9, -0.8, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-0.1, -0.8, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-0.5, 0.8, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            // Right (FRONT = CCW): red
            PosColVtx { pos: [0.1, -0.8, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.5, 0.8, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.9, -0.8, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        gcfg.cull_mode = cull_mode;
        gcfg.front_face = vk::FrontFace::COUNTER_CLOCKWISE;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let left = &px[(14 * w as usize + 8) * 4..(14 * w as usize + 8) * 4 + 4];
            let right = &px[(14 * w as usize + 24) * 4..(14 * w as usize + 24) * 4 + 4];
            let got_left = left[1] > 200;
            let got_right = right[0] > 200;
            if got_left != expect_left_green || got_right != expect_right_red {
                return Err(format!(
                    "{label}: left_green={got_left} (exp {expect_left_green}), right_red={got_right} (exp {expect_right_red})"
                ));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("{label} verified")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_raster_cull_front(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cull_test(fix, wd, vk::CullModeFlags::FRONT, true, false, "cull_front")
}
fn test_raster_cull_back(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cull_test(fix, wd, vk::CullModeFlags::BACK, false, true, "cull_back")
}
fn test_raster_cull_none(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_cull_test(fix, wd, vk::CullModeFlags::NONE, true, true, "cull_none")
}

fn test_raster_scissor_clip(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_scissor", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let res = (|| {
            let pc: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                let vp = [vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }];
                let sc = [vk::Rect2D { offset: vk::Offset2D { x: 8, y: 8 }, extent: vk::Extent2D { width: 16, height: 16 } }];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    dev.cmd_set_viewport(cb, 0, &vp);
                    dev.cmd_set_scissor(cb, 0, &sc);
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
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            for y in 0..32usize {
                for x in 0..32usize {
                    let p = &px[(y * 32 + x) * 4..(y * 32 + x) * 4 + 4];
                    let inside = (8..24).contains(&x) && (8..24).contains(&y);
                    let exp = if inside { [255, 255, 0, 255] } else { [0, 0, 0, 255] };
                    if p != exp {
                        return Err(format!("scissor mismatch at ({x},{y}): got {p:?}, exp {exp:?}"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&px), "scissor (8,8,16,16) pixel-exact clip"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_raster_viewport_subrect(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_viewport", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let res = (|| {
            let pc: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                let vp = [vk::Viewport { x: 16.0, y: 0.0, width: 16.0, height: 16.0, min_depth: 0.0, max_depth: 1.0 }];
                let sc = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    dev.cmd_set_viewport(cb, 0, &vp);
                    dev.cmd_set_scissor(cb, 0, &sc);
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
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let tr = &px[(8 * 32 + 24) * 4..(8 * 32 + 24) * 4 + 4];
            let tl = &px[(8 * 32 + 8) * 4..(8 * 32 + 8) * 4 + 4];
            let br = &px[(24 * 32 + 24) * 4..(24 * 32 + 24) * 4 + 4];
            if tr != [0, 255, 255, 255] || tl != [0, 0, 0, 255] || br != [0, 0, 0, 255] {
                return Err(format!("viewport subrect mismatch: tr={tr:?} tl={tl:?} br={br:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), "viewport (16,0,16,16) top-right cyan exact"))
        })();
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_raster_depth_bias(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_depth_bias", 0);
    if !fix.format_supports(vk::Format::D32_SFLOAT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        return CaseOutcome::Skip("D32_SFLOAT unsupported".into());
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dep = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ))?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT, vk::AttachmentLoadOp::DONT_CARE,
        )?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;

        let mut cfg_base = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg_base.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let (layout, p_base) = build_graphics_pipeline(&fix.ctx, &cfg_base)?;

        let mut cfg_bias = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        cfg_bias.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        cfg_bias.depth_bias = Some((-4.0, 0.0));
        let (lb, p_bias) = build_graphics_pipeline(&fix.ctx, &cfg_bias)?;
        unsafe { dev.destroy_pipeline_layout(lb, None) };

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                let pc_blue: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
                let pc_red: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p_base);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_blue),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p_bias);
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_red),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let c = &px[(8 * w as usize + 8) * 4..(8 * w as usize + 8) * 4 + 4];
            if c[0] < 250 || c[2] > 5 {
                return Err(format!("depth bias=-4.0 failed to beat coplanar z=0.5: got {c:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), "depthBias(-4.0) beat coplanar z=0.5"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(p_bias, None);
            dev.destroy_pipeline(p_base, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_raster_line_list(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_line_list", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let verts = [
            PosColVtx { pos: [-0.9, 0.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [0.9, 0.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        gcfg.topology = vk::PrimitiveTopology::LINE_LIST;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_draw(cb, 2, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            // Count green pixels along y=15..=16 vs top/bottom rows
            let mid_lit: usize = (15..=16)
                .flat_map(|y| (4..28).map(move |x| (y * 32 + x) * 4))
                .filter(|&o| px[o + 1] > 200)
                .count();
            let top_lit: usize = (0..6)
                .flat_map(|y| (0..32).map(move |x| (y * 32 + x) * 4))
                .filter(|&o| px[o + 1] > 0)
                .count();
            if mid_lit < 20 || top_lit != 0 {
                return Err(format!("LINE_LIST mismatch: mid_lit={mid_lit} (exp >=20), top_lit={top_lit} (exp 0)"));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("LINE_LIST horizontal line ({mid_lit} lit pixels)")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_raster_triangle_strip(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_tri_strip", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let verts = [
            PosColVtx { pos: [-1.0, -1.0, 0.0, 1.0], col: [0.25, 0.5, 0.75, 1.0] },
            PosColVtx { pos: [1.0, -1.0, 0.0, 1.0], col: [0.25, 0.5, 0.75, 1.0] },
            PosColVtx { pos: [-1.0, 1.0, 0.0, 1.0], col: [0.25, 0.5, 0.75, 1.0] },
            PosColVtx { pos: [1.0, 1.0, 0.0, 1.0], col: [0.25, 0.5, 0.75, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        gcfg.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_draw(cb, 4, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            for p in px.as_chunks::<4>().0 {
                if !near_u8(p[0], 64, 2) || !near_u8(p[1], 128, 2) || !near_u8(p[2], 191, 2) {
                    return Err(format!("TRIANGLE_STRIP unfilled pixel {p:?}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&px), "4-vertex TRIANGLE_STRIP fullscreen quad exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

// ---------------------------------------------------------------------------
// 15..22: Vertex Input, Indexed, Instanced, Indirect, Push Constants
// ---------------------------------------------------------------------------

fn run_indexed_draw_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    use_u32: bool,
    vertex_offset: i32,
) -> CaseOutcome {
    wd.beat("pipe_indexed", u64::from(use_u32));
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        // 8 vertices: 0..4 = red quad, 4..8 = green quad
        let verts = [
            PosColVtx { pos: [-1.0, -1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [1.0, -1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [1.0, 1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [-1.0, 1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [-1.0, -1.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [1.0, -1.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [1.0, 1.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-1.0, 1.0, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let ibo_bytes: Vec<u8> = if use_u32 {
            let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
            bytemuck::cast_slice(&idx).to_vec()
        } else {
            let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
            bytemuck::cast_slice(&idx).to_vec()
        };
        let ibo = fix.ctx.create_buffer(
            ibo_bytes.len() as u64,
            vk::BufferUsageFlags::INDEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.ctx.write_buffer(&ibo, &ibo_bytes)?;
            let idx_ty = if use_u32 { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 };
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_bind_index_buffer(cb, ibo.buffer, 0, idx_ty);
                    dev.cmd_draw_indexed(cb, 6, 1, 0, vertex_offset, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let exp = if vertex_offset == 4 { [0, 255, 0, 255] } else { [255, 0, 0, 255] };
            if px[0..4] != exp {
                return Err(format!("indexed draw mismatch: got {:?}, exp {exp:?}", &px[0..4]));
            }
            Ok(fix.metrics_crc(crc32(&px), format!("indexed u{} vtx_off={vertex_offset} exact", if use_u32 { 32 } else { 16 })))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(ibo);
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_draw_indexed_u16(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_indexed_draw_test(fix, wd, false, 0)
}
fn test_draw_indexed_u32(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_indexed_draw_test(fix, wd, true, 0)
}
fn test_draw_vertex_offset(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_indexed_draw_test(fix, wd, true, 4)
}

fn test_draw_first_instance(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_first_inst", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let pos_verts: [[f32; 4]; 6] = [
            [-1.0, -1.0, 0.0, 1.0], [1.0, -1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0],
            [-1.0, -1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0], [-1.0, 1.0, 0.0, 1.0],
        ];
        let inst_cols: [[f32; 4]; 4] = [
            [1.0, 0.0, 0.0, 1.0], // 0: red
            [0.0, 1.0, 0.0, 1.0], // 1: green
            [0.0, 0.0, 1.0, 1.0], // 2: blue <-- first_instance = 2!
            [1.0, 1.0, 0.0, 1.0], // 3: yellow
        ];
        let vbo_pos = fix.ctx.create_buffer(
            std::mem::size_of_val(&pos_verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let vbo_inst = fix.ctx.create_buffer(
            std::mem::size_of_val(&inst_cols) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let vb = [
            vk::VertexInputBindingDescription::default()
                .binding(0).stride(16).input_rate(vk::VertexInputRate::VERTEX),
            vk::VertexInputBindingDescription::default()
                .binding(1).stride(16).input_rate(vk::VertexInputRate::INSTANCE),
        ];
        let va = [
            vk::VertexInputAttributeDescription::default()
                .location(0).binding(0).format(vk::Format::R32G32B32A32_SFLOAT).offset(0),
            vk::VertexInputAttributeDescription::default()
                .location(1).binding(1).format(vk::Format::R32G32B32A32_SFLOAT).offset(0),
        ];
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_INSTANCED_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo_pos, bytemuck::cast_slice(&pos_verts))?;
            fix.ctx.write_buffer(&vbo_inst, bytemuck::cast_slice(&inst_cols))?;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo_pos.buffer, vbo_inst.buffer], &[0, 0]);
                    dev.cmd_draw(cb, 6, 1, 0, 2); // first_instance = 2 -> blue!
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            if px[0..4] != [0, 0, 255, 255] {
                return Err(format!("firstInstance=2 expected blue [0,0,255,255], got {:?}", &px[0..4]));
            }
            Ok(fix.metrics_crc(crc32(&px), "firstInstance=2 selected blue instance exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(vbo_inst);
        fix.ctx.destroy_buffer(vbo_pos);
        fix.destroy_image(rt);
        res
    })())
}

fn test_draw_instanced_64_quads(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_instanced_64", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_INSTANCED_64_GRID_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_draw(cb, 6, 64, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            for id in 0..64usize {
                let gx = id & 7;
                let gy = id >> 3;
                let cx = gx * 4 + 2;
                let cy = gy * 4 + 2;
                let p = &px[(cy * 32 + cx) * 4..(cy * 32 + cx) * 4 + 4];
                let er = (gx * 32 + 16) as u8;
                let eg = (gy * 32 + 16) as u8;
                let eb = (((id * 37) & 63) * 4 + 2) as u8;
                if !near_u8(p[0], er, 2) || !near_u8(p[1], eg, 2) || !near_u8(p[2], eb, 2) {
                    return Err(format!("instanced quad {id} ({gx},{gy}) mismatch: got {p:?}, exp [{er},{eg},{eb},255]"));
                }
            }
            Ok(fix.metrics_crc(crc32(&px), "64 instanced 4x4 quads (8x8 grid) all verified"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_draw_indirect_4_cmds(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_draw_indirect_4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;

        // 4 colored quadrant quads (6 vertices each = 24 vertices total)
        let mk_quad = |x0: f32, y0: f32, x1: f32, y1: f32, col: [f32; 4]| -> [PosColVtx; 6] {
            [
                PosColVtx { pos: [x0, y0, 0.0, 1.0], col },
                PosColVtx { pos: [x1, y0, 0.0, 1.0], col },
                PosColVtx { pos: [x1, y1, 0.0, 1.0], col },
                PosColVtx { pos: [x0, y0, 0.0, 1.0], col },
                PosColVtx { pos: [x1, y1, 0.0, 1.0], col },
                PosColVtx { pos: [x0, y1, 0.0, 1.0], col },
            ]
        };
        let mut verts = Vec::with_capacity(24);
        verts.extend_from_slice(&mk_quad(-1.0, -1.0, 0.0, 0.0, [1.0, 0.0, 0.0, 1.0])); // TL red
        verts.extend_from_slice(&mk_quad(0.0, -1.0, 1.0, 0.0, [0.0, 1.0, 0.0, 1.0]));  // TR green
        verts.extend_from_slice(&mk_quad(-1.0, 0.0, 0.0, 1.0, [0.0, 0.0, 1.0, 1.0]));  // BL blue
        verts.extend_from_slice(&mk_quad(0.0, 0.0, 1.0, 1.0, [1.0, 1.0, 0.0, 1.0]));   // BR yellow

        let vbo = fix.ctx.create_buffer(
            (verts.len() * std::mem::size_of::<PosColVtx>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DrawInd {
            vertex_count: u32,
            instance_count: u32,
            first_vertex: u32,
            first_instance: u32,
        }
        let cmds = [
            DrawInd { vertex_count: 6, instance_count: 1, first_vertex: 0, first_instance: 0 },
            DrawInd { vertex_count: 6, instance_count: 1, first_vertex: 6, first_instance: 0 },
            DrawInd { vertex_count: 6, instance_count: 1, first_vertex: 12, first_instance: 0 },
            DrawInd { vertex_count: 6, instance_count: 1, first_vertex: 18, first_instance: 0 },
        ];
        let ind_buf = fix.ctx.create_buffer(
            std::mem::size_of_val(&cmds) as u64,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.ctx.write_buffer(&ind_buf, bytemuck::cast_slice(&cmds))?;
            let multi = fix.ctx.info.multi_draw_indirect;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    if multi {
                        dev.cmd_draw_indirect(cb, ind_buf.buffer, 0, 4, 16);
                    } else {
                        for k in 0u64..4 {
                            dev.cmd_draw_indirect(cb, ind_buf.buffer, k * 16, 1, 16);
                        }
                    }
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let samples = [
                ((8 * 32 + 8) * 4, [255, 0, 0, 255], "TL"),
                ((8 * 32 + 24) * 4, [0, 255, 0, 255], "TR"),
                ((24 * 32 + 8) * 4, [0, 0, 255, 255], "BL"),
                ((24 * 32 + 24) * 4, [255, 255, 0, 255], "BR"),
            ];
            for (o, exp, tag) in samples {
                if px[o..o + 4] != exp {
                    return Err(format!("drawIndirect {tag} mismatch: got {:?}, exp {exp:?}", &px[o..o + 4]));
                }
            }
            Ok(fix.metrics_crc(crc32(&px), format!("vkCmdDrawIndirect 4 cmds (multi={multi}) exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(ind_buf);
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_draw_indexed_indirect(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_draw_idx_indirect", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let verts = [
            PosColVtx { pos: [0.0, 0.0, 0.0, 1.0], col: [1.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [1.0, 0.0, 0.0, 1.0], col: [1.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [1.0, 1.0, 0.0, 1.0], col: [1.0, 0.0, 1.0, 1.0] },
            PosColVtx { pos: [0.0, 1.0, 0.0, 1.0], col: [1.0, 0.0, 1.0, 1.0] },
        ];
        let indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct DrawIdxInd {
            index_count: u32,
            instance_count: u32,
            first_index: u32,
            vertex_offset: i32,
            first_instance: u32,
        }
        let cmd = DrawIdxInd {
            index_count: 6,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        };
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let ibo = fix.ctx.create_buffer(std::mem::size_of_val(&indices) as u64, vk::BufferUsageFlags::INDEX_BUFFER, fix.host_coherent_flags())?;
        let ind = fix.ctx.create_buffer(std::mem::size_of_val(&cmd) as u64, vk::BufferUsageFlags::INDIRECT_BUFFER, fix.host_coherent_flags())?;
        let (vb, va) = pos_col_input_desc();
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, rp);
        gcfg.push_const_size = 0;
        gcfg.vertex_bindings = &vb;
        gcfg.vertex_attrs = &va;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.ctx.write_buffer(&ibo, bytemuck::cast_slice(&indices))?;
            fix.ctx.write_buffer(&ind, bytemuck::bytes_of(&cmd))?;
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                    dev.cmd_bind_index_buffer(cb, ibo.buffer, 0, vk::IndexType::UINT32);
                    dev.cmd_draw_indexed_indirect(cb, ind.buffer, 0, 1, 20);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let tl = &px[(4 * 16 + 4) * 4..(4 * 16 + 4) * 4 + 4];
            let br = &px[(12 * 16 + 12) * 4..(12 * 16 + 12) * 4 + 4];
            if tl != [0, 0, 0, 255] || br != [255, 0, 255, 255] {
                return Err(format!("drawIndexedIndirect mismatch: tl={tl:?} br={br:?}"));
            }
            Ok(fix.metrics_crc(crc32(&px), "vkCmdDrawIndexedIndirect exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(ind);
        fix.ctx.destroy_buffer(ibo);
        fix.ctx.destroy_buffer(vbo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_push_constants_128b(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_push_128b", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let out_buf = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_PUSH_128B_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            128,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let res = (|| {
            let mut pc = [0u32; 32];
            fill_prng_u32(&mut pc, 0x0128_0128);
            fix.update_desc_ssbos(set, &[(0, out_buf.buffer, 256)]);
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out_buf, 64)?;
            for (i, &v) in got.iter().enumerate() {
                let exp = pc[i & 31] ^ ((i as u32).wrapping_mul(0x0001_0101));
                if v != exp {
                    return Err(format!("128B push constant mismatch at [{i}]: got 0x{v:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "128-byte push constants all 32 words exact"))
        })();
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_buf);
        res
    })())
}

// ---------------------------------------------------------------------------
// 23..33: Descriptors & Samplers
// ---------------------------------------------------------------------------

fn test_desc_ubo_static(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_ubo_static", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let ubo = fix.ctx.create_buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER, fix.host_coherent_flags())?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None)
        }
        .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let s_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_UBO_COLOR_SPV, rp);
        gcfg.set_layouts = &s_layouts;
        gcfg.push_const_size = 0;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let data: [f32; 8] = [0.8, 0.5, 0.4, 1.0, 0.5, 1.0, 0.5, 1.0]; // product = (0.4, 0.5, 0.2, 1.0)
            fix.ctx.write_buffer(&ubo, bytemuck::cast_slice(&data))?;
            let bi = [vk::DescriptorBufferInfo::default().buffer(ubo.buffer).offset(0).range(32)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(set).dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&bi)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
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
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let px = fix.readback_image_2d(
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let p = &px[0..4];
            if !near_u8(p[0], 102, 2) || !near_u8(p[1], 128, 2) || !near_u8(p[2], 51, 2) || p[3] != 255 {
                return Err(format!("UBO static mismatch: got {p:?}, exp ~[102,128,51,255]"));
            }
            Ok(fix.metrics_crc(crc32(&px), "static UBO color*scale exact"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.free_desc_set(set);
        unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        fix.ctx.destroy_buffer(ubo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_desc_ubo_dynamic_8_offsets(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_ubo_dyn_8", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 8u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let stride = align_up(32, fix.ctx.info.limits.min_uniform_buffer_offset_alignment.max(64));
        let ubo = fix.ctx.create_buffer(
            stride * 8,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None)
        }
        .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let s_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_UBO_COLOR_SPV, rp);
        gcfg.set_layouts = &s_layouts;
        gcfg.push_const_size = 32;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            let mut raw = vec![0u8; (stride * 8) as usize];
            for k in 0..8usize {
                let d: [f32; 8] = [
                    (k + 1) as f32 / 8.0,
                    (8 - k) as f32 / 8.0,
                    ((k * 5) % 8) as f32 / 8.0,
                    1.0,
                    1.0, 1.0, 1.0, 1.0,
                ];
                let off = k * stride as usize;
                raw[off..off + 32].copy_from_slice(bytemuck::cast_slice(&d));
            }
            fix.ctx.write_buffer(&ubo, &raw)?;
            let bi = [vk::DescriptorBufferInfo::default().buffer(ubo.buffer).offset(0).range(32)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(set).dst_binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .buffer_info(&bi)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clr);
                unsafe {
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);
                    for k in 0..8u32 {
                        let dyn_off = [(k as u64 * stride) as u32];
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &dyn_off,
                        );
                        let x0 = -1.0 + (k as f32) * 0.25;
                        let x1 = x0 + 0.25;
                        let pc: [f32; 8] = [x0, -1.0, x1, 1.0, 0.0, 0.0, 0.0, 0.0];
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
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            for k in 0..8usize {
                let x = k * 8 + 4;
                let p = &px[(4 * w as usize + x) * 4..(4 * w as usize + x) * 4 + 4];
                let er = (((k + 1) as f32 / 8.0) * 255.0).round() as u8;
                let eg = (((8 - k) as f32 / 8.0) * 255.0).round() as u8;
                if !near_u8(p[0], er, 2) || !near_u8(p[1], eg, 2) {
                    return Err(format!("dynamic UBO stripe {k} mismatch: got {p:?}, exp ~[{er},{eg},..]"));
                }
            }
            Ok(fix.metrics_crc(crc32(&px), format!("UNIFORM_BUFFER_DYNAMIC 8 offsets (stride={stride}) exact")))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.free_desc_set(set);
        unsafe { dev.destroy_descriptor_set_layout(dsl, None) };
        fix.ctx.destroy_buffer(ubo);
        fix.destroy_image(rt);
        res
    })())
}

fn test_desc_ssbo_rw(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_ssbo_rw", 0);
    finish(fix, (|| {
        let count = 4096usize;
        let bytes = (count * 4) as u64;
        let a = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0x55B0_55B0);
            fix.ctx.write_buffer_u32(&a, &input)?;
            fix.update_desc_ssbos(set, &[(0, a.buffer, bytes), (1, b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc: [u32; 4] = [count as u32, 7, 13, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&b, count)?;
            let exp: Vec<u32> = input.iter().map(|&x| x.wrapping_mul(7).wrapping_add(13)).collect();
            if got != exp {
                return Err("SSBO R/W mismatch".into());
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "SSBO 4096 u32 read/write exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

fn test_desc_storage_image_load_store(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_storage_img", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let src = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE,
        ))?;
        let dst = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_STORAGE_IMG_INVERT_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            8,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            let mut src_px = vec![0u8; (w * h * 4) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let o = (y * w as usize + x) * 4;
                    src_px[o] = (x * 8) as u8;
                    src_px[o + 1] = (y * 8) as u8;
                    src_px[o + 2] = 60;
                    src_px[o + 3] = 255;
                }
            }
            fix.upload_image_2d(
                &src, &src_px, vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ,
            )?;
            let i0 = [vk::DescriptorImageInfo::default().image_view(src.view).image_layout(vk::ImageLayout::GENERAL)];
            let i1 = [vk::DescriptorImageInfo::default().image_view(dst.view).image_layout(vk::ImageLayout::GENERAL)];
            let wr = [
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i0),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i1),
            ];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, dst.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::empty(), vk::AccessFlags::SHADER_WRITE,
                    0, 1, 0, 1,
                );
                let pc = [w, h];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                }
            })?;
            let got = fix.readback_image_2d(&dst, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::GENERAL)?;
            for i in 0..(w * h) as usize {
                let o = i * 4;
                if got[o] != 255 - src_px[o]
                    || got[o + 1] != 255 - src_px[o + 1]
                    || got[o + 2] != 255 - src_px[o + 2]
                    || got[o + 3] != 255
                {
                    return Err(format!("storage image invert mismatch at pixel {i}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "image2D imageLoad->invert->imageStore exact"))
        })();

        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.destroy_image(dst);
        fix.destroy_image(src);
        res
    })())
}

#[allow(clippy::too_many_arguments)]
fn run_sampler_test(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    tex_w: u32,
    tex_h: u32,
    tex_px: &[u8],
    filter: vk::Filter,
    addr: vk::SamplerAddressMode,
    sample_uv: [f32; 2],
    check: impl FnOnce(&[u8]) -> Result<(), String>,
    note: &str,
) -> CaseOutcome {
    wd.beat("pipe_sampler", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (8u32, 8u32);
        let tex = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, tex_w, tex_h,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let sci = vk::SamplerCreateInfo::default()
            .mag_filter(filter)
            .min_filter(filter)
            .address_mode_u(addr)
            .address_mode_v(addr)
            .address_mode_w(addr);
        let sampler = unsafe { dev.create_sampler(&sci, None) }.map_err(|e| format!("sampler: {e}"))?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dsl_b), None)
        }
        .map_err(|e| format!("dsl: {e}"))?;
        let set = fix.alloc_desc_set(dsl)?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM, vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let s_layouts = [dsl];
        let mut gcfg = GfxPipeCfg::simple(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, rp);
        gcfg.set_layouts = &s_layouts;
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            fix.upload_image_2d(
                &tex, tex_px, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ,
            )?;
            let ii = [vk::DescriptorImageInfo::default()
                .sampler(sampler).image_view(tex.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(set).dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ii)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            let pc: [f32; 12] = [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                sample_uv[0], sample_uv[1], 1.0, 0.0, // override UV = sample_uv
            ];
            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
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
                &rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            check(&px[0..4])?;
            Ok(fix.metrics_crc(crc32(&px), note))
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
        fix.destroy_image(rt);
        fix.destroy_image(tex);
        res
    })())
}

fn test_sampler_nearest_vs_linear(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    // 2x2: red, green / blue, white -> center (0.5, 0.5) linear avg = (128, 128, 128, 255)
    let tex_px: [u8; 16] = [
        255, 0, 0, 255, 0, 255, 0, 255,
        0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let r_n = run_sampler_test(
        fix, wd, 2, 2, &tex_px, vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE,
        [0.49, 0.49],
        |p| {
            if p != [255, 0, 0, 255] {
                return Err(format!("NEAREST at (0.49,0.49) got {p:?}, exp [255,0,0,255]"));
            }
            Ok(())
        },
        "NEAREST",
    );
    if !matches!(r_n, CaseOutcome::Pass(_)) {
        return r_n;
    }
    run_sampler_test(
        fix, wd, 2, 2, &tex_px, vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE,
        [0.5, 0.5],
        |p| {
            if !near_u8(p[0], 128, 3) || !near_u8(p[1], 128, 3) || !near_u8(p[2], 128, 3) {
                return Err(format!("LINEAR at (0.5,0.5) got {p:?}, exp ~[128,128,128,255]"));
            }
            Ok(())
        },
        "sampler NEAREST(red) vs LINEAR(~128 gray) exact",
    )
}

fn test_sampler_address_clamp(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let tex_px: [u8; 8] = [255, 0, 0, 255, 0, 0, 255, 255]; // [red, blue]
    run_sampler_test(
        fix, wd, 2, 1, &tex_px, vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE,
        [1.5, 0.5],
        |p| {
            if p != [0, 0, 255, 255] {
                return Err(format!("CLAMP_TO_EDGE u=1.5 got {p:?}, exp blue"));
            }
            Ok(())
        },
        "CLAMP_TO_EDGE u=1.5 -> blue exact",
    )
}

fn test_sampler_address_repeat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let tex_px: [u8; 8] = [255, 0, 0, 255, 0, 0, 255, 255]; // [red, blue]
    run_sampler_test(
        fix, wd, 2, 1, &tex_px, vk::Filter::NEAREST, vk::SamplerAddressMode::REPEAT,
        [1.25, 0.5], // wraps to 0.25 -> red
        |p| {
            if p != [255, 0, 0, 255] {
                return Err(format!("REPEAT u=1.25 got {p:?}, exp red"));
            }
            Ok(())
        },
        "REPEAT u=1.25 -> red exact",
    )
}

fn test_sampler_address_mirrored_repeat(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let tex_px: [u8; 8] = [255, 0, 0, 255, 0, 0, 255, 255]; // [red, blue]
    run_sampler_test(
        fix, wd, 2, 1, &tex_px, vk::Filter::NEAREST, vk::SamplerAddressMode::MIRRORED_REPEAT,
        [1.25, 0.5], // mirrors to 0.75 -> blue
        |p| {
            if p != [0, 0, 255, 255] {
                return Err(format!("MIRRORED_REPEAT u=1.25 got {p:?}, exp blue"));
            }
            Ok(())
        },
        "MIRRORED_REPEAT u=1.25 -> blue exact",
    )
}

fn test_desc_pool_reset_20x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let ps = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(8)];
        let pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(4).pool_sizes(&ps),
                None,
            )
        }
        .map_err(|e| format!("create_descriptor_pool: {e}"))?;
        let buf = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            for iter in 0u32..20 {
                wd.beat("desc_pool_reset", u64::from(iter));
                let layouts = [fix.xor_fill_pipe.desc_layout];
                let set = unsafe {
                    dev.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&layouts),
                    )
                }
                .map_err(|e| format!("iter {iter} alloc set: {e}"))?[0];
                fix.update_desc_ssbos(set, &[(0, buf.buffer, 256)]);
                let pat = 0xD000_0000 | iter;
                fix.run_oneshot(|dev, cb| {
                    let pc = [64u32, pat];
                    unsafe {
                        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout,
                            0, &[set], &[],
                        );
                        dev.cmd_push_constants(
                            cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                    cmd_mem_barrier(
                        dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                        vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                    );
                })?;
                let got = fix.ctx.read_buffer_u32(&buf, 64)?;
                if got[7] != (7 ^ pat) {
                    return Err(format!("desc pool reset iter {iter} mismatch"));
                }
                unsafe { dev.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()) }
                    .map_err(|e| format!("reset_descriptor_pool iter {iter}: {e}"))?;
            }
            Ok(fix.metrics("20x vkResetDescriptorPool + dispatch verified"))
        })();

        fix.ctx.destroy_buffer(buf);
        unsafe { dev.destroy_descriptor_pool(pool, None) };
        res
    })())
}

fn test_desc_set_churn_256(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_set_churn_256", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let ps = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(256)];
        let pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(256).pool_sizes(&ps),
                None,
            )
        }
        .map_err(|e| format!("pool 256: {e}"))?;
        let stride = align_up(64, fix.ctx.info.limits.min_storage_buffer_offset_alignment.max(64));
        let total = stride * 256;
        let buf = fix.ctx.create_buffer(total, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            let layouts = vec![fix.xor_fill_pipe.desc_layout; 256];
            let sets = unsafe {
                dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|e| format!("alloc 256 sets: {e}"))?;
            let infos: Vec<vk::DescriptorBufferInfo> = (0..256u64)
                .map(|i| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(buf.buffer)
                        .offset(i * stride)
                        .range(64)
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = (0..256usize)
                .map(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[i])
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&infos[i]))
                })
                .collect();
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                }
                for (i, &s) in sets.iter().enumerate() {
                    let pc = [16u32, 0x2560_0000 | i as u32];
                    unsafe {
                        dev.cmd_bind_descriptor_sets(
                            cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout,
                            0, &[s], &[],
                        );
                        dev.cmd_push_constants(
                            cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                            0, bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_dispatch(cb, 1, 1, 1);
                    }
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let raw = fix.ctx.read_buffer(&buf, total as usize)?;
            for i in 0..256usize {
                let off = i * stride as usize;
                let w0 = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                let exp = 0x2560_0000 | i as u32;
                if w0 != exp {
                    return Err(format!("desc set {i} mismatch: got 0x{w0:08X}, exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32(&raw), "256 distinct descriptor sets updated & dispatched"))
        })();

        fix.ctx.destroy_buffer(buf);
        unsafe { dev.destroy_descriptor_pool(pool, None) };
        res
    })())
}

fn test_desc_update_between_submits(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("desc_update_submits", 0);
    finish(fix, (|| {
        let a = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b = fix.ctx.create_buffer(256, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&a, &[0u32; 64])?;
            fix.ctx.write_buffer_u32(&b, &[0u32; 64])?;
            // Submit 1: point set -> A
            fix.update_desc_ssbos(set, &[(0, a.buffer, 256)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [64u32, 0xAAAA_0000];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            // Update SAME set -> B, Submit 2
            fix.update_desc_ssbos(set, &[(0, b.buffer, 256)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [64u32, 0xBBBB_0000];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let ga = fix.ctx.read_buffer_u32(&a, 64)?;
            let gb = fix.ctx.read_buffer_u32(&b, 64)?;
            if ga[3] != (3 ^ 0xAAAA_0000) || gb[3] != (3 ^ 0xBBBB_0000) {
                return Err(format!("descriptor update between submits mismatch: a=0x{:08X} b=0x{:08X}", ga[3], gb[3]));
            }
            Ok(fix.metrics_crc(crc32_u32(&gb), "vkUpdateDescriptorSets A -> B between submits exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

// ---------------------------------------------------------------------------
// 34..44: Compute, Queries, Pipeline Cache, Specialization Constants
// ---------------------------------------------------------------------------

fn test_compute_ssbo_1m_elements(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_ssbo_1m", 0);
    finish(fix, (|| {
        let count = ONE_MIB; // 1,048,576 u32s = 4 MiB
        let bytes = (count * 4) as u64;
        let in_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0x1048_5760);
            fix.ctx.write_buffer_u32(&in_b, &input)?;
            fix.update_desc_ssbos(set, &[(0, in_b.buffer, bytes), (1, out_b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc: [u32; 4] = [count as u32, 3, 0x1357_2468, 0];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out_b, count)?;
            for v in &mut input {
                *v = v.wrapping_mul(3).wrapping_add(0x1357_2468);
            }
            let ce = crc32_u32(&input);
            let cg = crc32_u32(&got);
            if cg != ce {
                return Err(format!("1M compute SSBO CRC mismatch: got 0x{cg:08X} exp 0x{ce:08X}"));
            }
            Ok(fix.metrics_crc(cg, "1,048,576 u32 compute SSBO exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(out_b);
        fix.ctx.destroy_buffer(in_b);
        res
    })())
}

fn test_compute_shared_mem_reduction(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_shared_reduce", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let groups = 256usize;
        let count = groups * 256; // 65,536 elements
        let in_b = fix.ctx.create_buffer((count * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_b = fix.ctx.create_buffer((groups * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SHARED_REDUCE_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            0,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            let input: Vec<u32> = (0..count as u32).map(|i| (i % 100) + 1).collect();
            fix.ctx.write_buffer_u32(&in_b, &input)?;
            fix.update_desc_ssbos(
                set,
                &[(0, in_b.buffer, (count * 4) as u64), (1, out_b.buffer, (groups * 4) as u64)],
            );
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_dispatch(cb, groups as u32, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out_b, groups)?;
            let mut total = 0u64;
            for g in 0..groups {
                let exp: u32 = input[g * 256..(g + 1) * 256].iter().copied().sum();
                if got[g] != exp {
                    return Err(format!("workgroup {g} reduction mismatch: got {}, exp {exp}", got[g]));
                }
                total += u64::from(got[g]);
            }
            Ok(fix.metrics_crc(crc32_u32(&got), format!("256 workgroups shared[256] reduce sum={total}")))
        })();

        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_b);
        fix.ctx.destroy_buffer(in_b);
        res
    })())
}

fn test_compute_atomic_add_65536(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_atomic_65536", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let buf = fix.ctx.create_buffer(16, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_ATOMIC_ADD_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            0,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&buf, &[0u32; 4])?;
            fix.update_desc_ssbos(set, &[(0, buf.buffer, 16)]);
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_dispatch(cb, 256, 1, 1); // 256 * 256 = 65,536 invocations
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, 2)?;
            // sum_{i=0..65535} (i & 15) = 4096 * (0+1+..+15) = 4096 * 120 = 491,520
            if got[0] != 65536 || got[1] != 491_520 {
                return Err(format!("atomicAdd mismatch: got {:?}, exp [65536, 491520]", got));
            }
            Ok(fix.metrics("65,536 invocations atomicAdd == [65536, 491520] exact"))
        })();
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_compute_dispatch_indirect(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_dispatch_indirect", 0);
    finish(fix, (|| {
        let count = 64 * 256usize; // 16,384
        let bytes = (count * 4) as u64;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let ind_b = fix.ctx.create_buffer(16, vk::BufferUsageFlags::INDIRECT_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let res = (|| {
            fix.ctx.write_buffer_u32(&ind_b, &[64, 1, 1, 0])?;
            fix.update_desc_ssbos(set, &[(0, out_b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [count as u32, 0x5A5A_5A5A];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch_indirect(cb, ind_b.buffer, 0);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out_b, count)?;
            for (i, &v) in got.iter().enumerate() {
                if v != ((i as u32) ^ 0x5A5A_5A5A) {
                    return Err(format!("dispatchIndirect mismatch at [{i}]"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkCmdDispatchIndirect (64,1,1) -> 16,384 exact"))
        })();
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(ind_b);
        fix.ctx.destroy_buffer(out_b);
        res
    })())
}

fn test_compute_2d_dispatch_64x64_image(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_2d_64x64", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (64u32, 64u32);
        let img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_STORAGE_IMG_PATTERN_SPV,
            &[(0, vk::DescriptorType::STORAGE_IMAGE)],
            16,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let res = (|| {
            let ii = [vk::DescriptorImageInfo::default().image_view(img.view).image_layout(vk::ImageLayout::GENERAL)];
            let wr = [vk::WriteDescriptorSet::default()
                .dst_set(set).dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&ii)];
            unsafe { dev.update_descriptor_sets(&wr, &[]) };

            fix.run_oneshot(|dev, cb| {
                cmd_img_barrier(
                    dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::empty(), vk::AccessFlags::SHADER_WRITE,
                    0, 1, 0, 1,
                );
                let pc = [w, h, 0u32, 5];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 8, 8, 1); // 8x8 workgroups * 8x8 local = 64x64
                }
            })?;
            let px = fix.readback_image_2d(&img, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::GENERAL)?;
            for y in 0..64usize {
                for x in 0..64usize {
                    let o = (y * 64 + x) * 4;
                    let er = ((((x + 5) & 63) as f32 / 63.0) * 255.0).round() as u8;
                    let eg = ((((y + 15) & 63) as f32 / 63.0) * 255.0).round() as u8;
                    if !near_u8(px[o], er, 2) || !near_u8(px[o + 1], eg, 2) || px[o + 3] != 255 {
                        return Err(format!("2D compute image mismatch at ({x},{y})"));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&px), "2D dispatch (8,8,1) 64x64 storage image exact"))
        })();
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.destroy_image(img);
        res
    })())
}

fn test_compute_3d_dispatch_16x16x8(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_3d_16x16x8", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 16 * 16 * 8usize;
        let bytes = (count * 4) as u64;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_3D_FILL_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            0,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, out_b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_dispatch(cb, 4, 4, 2); // 4x4x2 * 4x4x4 = 16x16x8
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out_b, count)?;
            for z in 0..8u32 {
                for y in 0..16u32 {
                    for x in 0..16u32 {
                        let idx = (z * 256 + y * 16 + x) as usize;
                        let exp = (z << 16) | (y << 8) | x;
                        if got[idx] != exp {
                            return Err(format!("3D dispatch mismatch at ({x},{y},{z})"));
                        }
                    }
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "3D dispatch (4,4,2) 16x16x8 exact"))
        })();
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out_b);
        res
    })())
}

fn test_compute_multi_ssbo_xor_add(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("compute_multi3_ssbo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 65536usize;
        let bytes = (count * 4) as u64;
        let a = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let c = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_MULTI3_XOR_ADD_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
                (2, vk::DescriptorType::STORAGE_BUFFER),
                (3, vk::DescriptorType::STORAGE_BUFFER),
            ],
            4,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;
        let res = (|| {
            let mut va = vec![0u32; count];
            let mut vb = vec![0u32; count];
            let mut vc = vec![0u32; count];
            fill_prng_u32(&mut va, 0xA001);
            fill_prng_u32(&mut vb, 0xB002);
            fill_prng_u32(&mut vc, 0xC003);
            fix.ctx.write_buffer_u32(&a, &va)?;
            fix.ctx.write_buffer_u32(&b, &vb)?;
            fix.ctx.write_buffer_u32(&c, &vc)?;
            fix.update_desc_ssbos(
                set,
                &[(0, a.buffer, bytes), (1, b.buffer, bytes), (2, c.buffer, bytes), (3, out.buffer, bytes)],
            );
            fix.run_oneshot(|dev, cb| {
                let pc = [count as u32];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&out, count)?;
            for i in 0..count {
                let exp = (va[i] ^ vb[i]).wrapping_add(vc[i]);
                if got[i] != exp {
                    return Err(format!("multi-SSBO mismatch at [{i}]"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "4-SSBO (A^B)+C over 65,536 u32s exact"))
        })();
        fix.free_desc_set(set);
        pipe.destroy(dev);
        fix.ctx.destroy_buffer(out);
        fix.ctx.destroy_buffer(c);
        fix.ctx.destroy_buffer(b);
        fix.ctx.destroy_buffer(a);
        res
    })())
}

fn test_query_occlusion_visible_vs_culled(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("query_occlusion", 0);
    if !fix.format_supports(vk::Format::D32_SFLOAT, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        return CaseOutcome::Skip("D32_SFLOAT unsupported".into());
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let dep = fix.create_image(&ImageSpec::depth_2d(
            vk::Format::D32_SFLOAT, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        ))?;
        let rp = fix.create_render_pass_color_depth(
            vk::Format::R8G8B8A8_UNORM, vk::Format::D32_SFLOAT, vk::AttachmentLoadOp::DONT_CARE,
        )?;
        let fb = fix.create_framebuffer(rp, &[col.view, dep.view], w, h)?;
        let mut gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        gcfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::LESS);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;
        let qp = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::OCCLUSION)
                    .query_count(2),
                None,
            )
        }
        .map_err(|e| format!("create_query_pool(occlusion): {e}"))?;

        let res = (|| {
            fix.run_oneshot(|dev, cb| {
                let clrs = [
                    vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
                    vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
                ];
                let rpb = vk::RenderPassBeginInfo::default()
                    .render_pass(rp).framebuffer(fb)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .clear_values(&clrs);
                let pc_vis: [f32; 12] = [-0.5, -0.5, 0.5, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
                let pc_culled: [f32; 12] = [-0.5, -0.5, 0.5, 0.5, 0.9, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
                unsafe {
                    dev.cmd_reset_query_pool(cb, qp, 0, 2);
                    dev.cmd_begin_render_pass(cb, &rpb, vk::SubpassContents::INLINE);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                    cmd_set_full_vp_scissor(dev, cb, w, h);

                    // Q0: visible 16x16 quad at z=0.2 (passes depth test!)
                    dev.cmd_begin_query(cb, qp, 0, vk::QueryControlFlags::empty());
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_vis),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_query(cb, qp, 0);

                    // Q1: occluded 16x16 quad at z=0.9 behind z=0.2 (must pass 0 samples!)
                    dev.cmd_begin_query(cb, qp, 1, vk::QueryControlFlags::empty());
                    dev.cmd_push_constants(
                        cb, layout,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        0, bytemuck::cast_slice(&pc_culled),
                    );
                    dev.cmd_draw(cb, 6, 1, 0, 0);
                    dev.cmd_end_query(cb, qp, 1);

                    dev.cmd_end_render_pass(cb);
                }
            })?;
            let mut results = [0u64; 2];
            unsafe {
                dev.get_query_pool_results(
                    qp, 0, &mut results, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| format!("get_query_pool_results(occlusion): {e}"))?;
            if results[0] == 0 || results[1] != 0 {
                return Err(format!(
                    "occlusion query mismatch: visible={} (exp >0), culled={} (exp 0)",
                    results[0], results[1]
                ));
            }
            Ok(fix.metrics(format!("occlusion: visible={} samples, culled={}", results[0], results[1])))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_query_pool(qp, None);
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

fn test_query_timestamp_monotonic(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("query_timestamp", 0);
    if fix.ctx.info.timestamp_valid_bits == 0 {
        return CaseOutcome::Skip("queue family timestampValidBits == 0".into());
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let qp = unsafe {
            dev.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        }
        .map_err(|e| format!("create_query_pool(timestamp): {e}"))?;
        let buf = fix.ctx.create_buffer(256 * 1024, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, 256 * 1024)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [65536u32, 0x1234_5678];
                unsafe {
                    dev.cmd_reset_query_pool(cb, qp, 0, 2);
                    dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 256, 1, 1);
                    dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                }
            })?;
            let mut ts = [0u64; 2];
            unsafe {
                dev.get_query_pool_results(
                    qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|e| format!("get_query_pool_results(timestamp): {e}"))?;
            if ts[1] < ts[0] {
                return Err(format!("non-monotonic GPU timestamps: t0={} > t1={}", ts[0], ts[1]));
            }
            let period = f64::from(fix.ctx.info.limits.timestamp_period);
            let delta_us = (ts[1] - ts[0]) as f64 * period / 1000.0;
            Ok(fix.metrics(format!(
                "timestamps monotonic: delta={delta_us:.2} us (period={period:.2} ns)"
            )))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(buf);
        unsafe { dev.destroy_query_pool(qp, None) };
        res
    })())
}

fn test_pipeline_cache_serialize_recreate(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipeline_cache", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let cache1 = unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
            .map_err(|e| format!("create_pipeline_cache(1): {e}"))?;
        let p1 = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_XOR_FILL_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            8,
            None,
            cache1,
        )?;
        let cache_bytes = unsafe { dev.get_pipeline_cache_data(cache1) }
            .map_err(|e| format!("get_pipeline_cache_data: {e}"))?;
        p1.destroy(dev);
        unsafe { dev.destroy_pipeline_cache(cache1, None) };

        if cache_bytes.is_empty() {
            return Err("vkGetPipelineCacheData returned 0 bytes".into());
        }

        let cache2 = unsafe {
            dev.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(&cache_bytes),
                None,
            )
        }
        .map_err(|e| format!("create_pipeline_cache(2 from {}B): {e}", cache_bytes.len()))?;
        let p2 = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_XOR_FILL_SPV,
            &[(0, vk::DescriptorType::STORAGE_BUFFER)],
            8,
            None,
            cache2,
        )?;
        let buf = fix.ctx.create_buffer(1024, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(p2.desc_layout)?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, 1024)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [256u32, 0xCACE_0002];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p2.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, p2.pipe_layout, 0, &[set], &[],
                    );
                    dev.cmd_push_constants(
                        cb, p2.pipe_layout, vk::ShaderStageFlags::COMPUTE,
                        0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 1, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&buf, 256)?;
            if got[42] != (42 ^ 0xCACE_0002) {
                return Err("pipeline recreated from cache produced wrong output".into());
            }
            Ok(fix.metrics_crc(
                crc32_u32(&got),
                format!("pipeline cache serialized {} B -> recreated & verified", cache_bytes.len()),
            ))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(buf);
        p2.destroy(dev);
        unsafe { dev.destroy_pipeline_cache(cache2, None) };
        res
    })())
}

fn test_spec_constants_compute(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("spec_constants", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 512usize;
        let bytes = (count * 4) as u64;
        let in_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_a = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;

        let map_entries = [
            vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 },
            vk::SpecializationMapEntry { constant_id: 1, offset: 4, size: 4 },
        ];
        let data_a: [u32; 2] = [5, 11];
        let data_b: [u32; 2] = [13, 29];
        let spec_a = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(bytemuck::cast_slice(&data_a));
        let spec_b = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(bytemuck::cast_slice(&data_b));

        let pipe_a = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SPEC_CONST_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            4,
            Some(&spec_a),
            vk::PipelineCache::null(),
        )?;
        let pipe_b = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_SPEC_CONST_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            4,
            Some(&spec_b),
            vk::PipelineCache::null(),
        )?;
        let set_a = fix.alloc_desc_set(pipe_a.desc_layout)?;
        let set_b = fix.alloc_desc_set(pipe_b.desc_layout)?;

        let res = (|| {
            let mut input = vec![0u32; count];
            fill_prng_u32(&mut input, 0x5EC0_0001);
            fix.ctx.write_buffer_u32(&in_b, &input)?;
            fix.update_desc_ssbos(set_a, &[(0, in_b.buffer, bytes), (1, out_a.buffer, bytes)]);
            fix.update_desc_ssbos(set_b, &[(0, in_b.buffer, bytes), (1, out_b.buffer, bytes)]);
            fix.run_oneshot(|dev, cb| {
                let pc = [count as u32];
                unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_a.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe_a.pipe_layout, 0, &[set_a], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe_a.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 2, 1, 1);

                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe_b.pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb, vk::PipelineBindPoint::COMPUTE, pipe_b.pipe_layout, 0, &[set_b], &[],
                    );
                    dev.cmd_push_constants(
                        cb, pipe_b.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, 2, 1, 1);
                }
                cmd_mem_barrier(
                    dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ,
                );
            })?;
            let ga = fix.ctx.read_buffer_u32(&out_a, count)?;
            let gb = fix.ctx.read_buffer_u32(&out_b, count)?;
            for i in 0..count {
                if ga[i] != input[i].wrapping_mul(5).wrapping_add(11)
                    || gb[i] != input[i].wrapping_mul(13).wrapping_add(29)
                {
                    return Err(format!("spec constants mismatch at [{i}]"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&gb), "spec constants (5,11) & (13,29) both exact"))
        })();

        fix.free_desc_set(set_b);
        fix.free_desc_set(set_a);
        pipe_b.destroy(dev);
        pipe_a.destroy(dev);
        fix.ctx.destroy_buffer(out_b);
        fix.ctx.destroy_buffer(out_a);
        fix.ctx.destroy_buffer(in_b);
        res
    })())
}

fn test_pipe_conditional_rendering(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("pipe_cond_render", 0);
    if !fix.ctx.conditional_rendering_enabled {
        return CaseOutcome::Skip("VK_EXT_conditional_rendering not enabled on device".into());
    }
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let cond_ext = ash::ext::conditional_rendering::Device::new(&fix.ctx.instance, dev);
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let pred_buf = fix.ctx.create_buffer(
            16,
            vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT,
            fix.host_coherent_flags(),
        )?;
        let rp = fix.create_render_pass_color(
            vk::Format::R8G8B8A8_UNORM,
            vk::AttachmentLoadOp::CLEAR,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
        )?;
        let fb = fix.create_framebuffer(rp, &[rt.view], w, h)?;
        let gcfg = GfxPipeCfg::simple(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, rp);
        let (layout, pipe) = build_graphics_pipeline(&fix.ctx, &gcfg)?;

        let res = (|| {
            // offset 0 = 0u32 (false), offset 4 = 1u32 (true)
            fix.ctx.write_buffer_u32(&pred_buf, &[0u32, 1u32, 0u32, 0u32])?;

            // 4 quadrants:
            // TL: pred=0, normal   -> SKIP  (remains clear black)
            // TR: pred=1, normal   -> DRAW  (green)
            // BL: pred=0, INVERTED -> DRAW  (blue)
            // BR: pred=1, INVERTED -> SKIP  (remains clear black)
            let draws: [(u64, vk::ConditionalRenderingFlagsEXT, [f32; 4], [f32; 4]); 4] = [
                (0, vk::ConditionalRenderingFlagsEXT::empty(), [-1.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]),
                (4, vk::ConditionalRenderingFlagsEXT::empty(), [0.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]),
                (0, vk::ConditionalRenderingFlagsEXT::INVERTED, [-1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
                (4, vk::ConditionalRenderingFlagsEXT::INVERTED, [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0]),
            ];

            fix.run_oneshot(|dev, cb| {
                let clr = [vk::ClearValue {
                    color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] },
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
                    for (offset, flags, rect, color) in draws {
                        let cr_begin = vk::ConditionalRenderingBeginInfoEXT::default()
                            .buffer(pred_buf.buffer)
                            .offset(offset)
                            .flags(flags);
                        (cond_ext.fp().cmd_begin_conditional_rendering_ext)(cb, &cr_begin);
                        let pc: [f32; 12] = [
                            rect[0], rect[1], rect[2], rect[3],
                            0.0, 0.0, 0.0, 0.0,
                            color[0], color[1], color[2], color[3],
                        ];
                        dev.cmd_push_constants(
                            cb,
                            layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::cast_slice(&pc),
                        );
                        dev.cmd_draw(cb, 6, 1, 0, 0);
                        (cond_ext.fp().cmd_end_conditional_rendering_ext)(cb);
                    }
                    dev.cmd_end_render_pass(cb);
                }
            })?;

            let px = fix.readback_image_2d(
                &rt,
                vk::ImageAspectFlags::COLOR,
                4,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let checks = [
                ((8 * 32 + 8) * 4, [0u8, 0, 0, 255], "TL(pred=0 normal -> skip)"),
                ((8 * 32 + 24) * 4, [0u8, 255, 0, 255], "TR(pred=1 normal -> green)"),
                ((24 * 32 + 8) * 4, [0u8, 0, 255, 255], "BL(pred=0 INVERTED -> blue)"),
                ((24 * 32 + 24) * 4, [0u8, 0, 0, 255], "BR(pred=1 INVERTED -> skip)"),
            ];
            for (off, exp, label) in checks {
                let got = &px[off..off + 4];
                if got != exp {
                    return Err(format!(
                        "VK_EXT_conditional_rendering {label} mismatch: got {got:?}, exp {exp:?}"
                    ));
                }
            }
            Ok(fix.metrics_crc(
                crc32(&px),
                "VK_EXT_conditional_rendering 4 modes (0/1 x normal/INVERTED) exact",
            ))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_framebuffer(fb, None);
            dev.destroy_render_pass(rp, None);
        }
        fix.ctx.destroy_buffer(pred_buf);
        fix.destroy_image(rt);
        res
    })())
}
