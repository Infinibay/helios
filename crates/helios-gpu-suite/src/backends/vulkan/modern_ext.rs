//! Wave 2 Modern Vulkan 1.3 & Extension deep tests (44 tests):
//! - `VK_KHR_synchronization2` / Vulkan 1.3 core sync2 (11 tests: `vk_sync_sync2_*`, `vk_order_sync2_*`)
//! - `VK_KHR_dynamic_rendering` / Vulkan 1.3 core dynamic rendering (8 tests: `vk_pipe_dynrender_*`, `vk_fmt_dynrender_*`)
//! - `VK_EXT_extended_dynamic_state` / Vulkan 1.3 dynamic state (10 tests: `vk_pipe_eds_*`)
//! - Bindless / `VK_EXT_descriptor_indexing`, `VK_KHR_push_descriptor`, `VK_EXT_robustness2` (9 tests)
//! - `VK_EXT_transform_feedback` (4 tests: `vk_pipe_xfb_*`)
//! - `HostShadow` rapid map/unmap + submit interleaving (2 tests)

use crate::backends::vulkan::fixture::{
    build_compute_pipeline, cmd_img_barrier, cmd_mem_barrier, cmd_set_full_vp_scissor,
    fill_prng_u32, ImageSpec, VkContext, VkFixture, FENCE_TIMEOUT_NS,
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
    // 1. Vulkan 1.3 Synchronization2 (11)
    ("vk_sync_sync2_buffer_barrier_raw", test_sync2_buffer_barrier_raw),
    ("vk_sync_sync2_buffer_barrier_war", test_sync2_buffer_barrier_war),
    ("vk_sync_sync2_buffer_barrier_waw", test_sync2_buffer_barrier_waw),
    ("vk_sync_sync2_image_layout_chain", test_sync2_image_layout_chain),
    ("vk_sync_sync2_global_memory_barrier", test_sync2_global_memory_barrier),
    ("vk_sync_sync2_queue_submit2_compute", test_sync2_queue_submit2_compute),
    ("vk_sync_sync2_queue_submit2_binsem_chain", test_sync2_queue_submit2_binsem_chain),
    ("vk_sync_sync2_queue_submit2_timeline", test_sync2_queue_submit2_timeline),
    ("vk_sync_sync2_queue_submit2_multi_cb", test_sync2_queue_submit2_multi_cb),
    ("vk_sync_sync2_event2_set_wait", test_sync2_event2_set_wait),
    ("vk_order_sync2_event2_reset_reuse", test_sync2_event2_reset_reuse),
    // 2. Vulkan 1.3 Dynamic Rendering (8)
    ("vk_pipe_dynrender_color_clear_draw", test_dynrender_color_clear_draw),
    ("vk_pipe_dynrender_depth_less", test_dynrender_depth_less),
    ("vk_pipe_dynrender_stencil_replace", test_dynrender_stencil_replace),
    ("vk_fmt_dynrender_mrt_4", test_dynrender_mrt_4),
    ("vk_fmt_dynrender_msaa_4x_resolve", test_dynrender_msaa_4x_resolve),
    ("vk_pipe_dynrender_load_op_preserve", test_dynrender_load_op_preserve),
    ("vk_pipe_dynrender_secondary_cmdbuf", test_dynrender_secondary_cmdbuf),
    ("vk_pipe_dynrender_render_area_scissor", test_dynrender_render_area_scissor),
    // 3. Extended Dynamic State / Vulkan 1.3 Dynamic State (10)
    ("vk_pipe_eds_cull_mode_dynamic", test_eds_cull_mode_dynamic),
    ("vk_pipe_eds_front_face_dynamic", test_eds_front_face_dynamic),
    ("vk_pipe_eds_primitive_topology_dynamic", test_eds_primitive_topology_dynamic),
    ("vk_pipe_eds_viewport_with_count", test_eds_viewport_with_count),
    ("vk_pipe_eds_scissor_with_count", test_eds_scissor_with_count),
    ("vk_pipe_eds_depth_test_enable", test_eds_depth_test_enable),
    ("vk_pipe_eds_depth_write_enable", test_eds_depth_write_enable),
    ("vk_pipe_eds_depth_compare_op", test_eds_depth_compare_op),
    ("vk_pipe_eds_stencil_test_and_op", test_eds_stencil_test_and_op),
    ("vk_pipe_eds_bind_vertex_buffers2_stride", test_eds_bind_vertex_buffers2_stride),
    // 4. Bindless / Descriptor Indexing, Push Descriptor & Robustness2 (9)
    ("vk_pipe_bindless_partially_bound_ssbo", test_bindless_partially_bound_ssbo),
    ("vk_pipe_bindless_update_after_bind_ssbo", test_bindless_update_after_bind_ssbo),
    ("vk_pipe_bindless_256_textures", test_bindless_256_textures),
    ("vk_pipe_bindless_partially_bound_textures", test_bindless_partially_bound_textures),
    ("vk_pipe_bindless_update_after_bind_textures", test_bindless_update_after_bind_textures),
    ("vk_pipe_push_descriptor_gfx_ubo", test_push_descriptor_gfx_ubo),
    ("vk_pipe_push_descriptor_gfx_sampled_img", test_push_descriptor_gfx_sampled_img),
    ("vk_pipe_push_descriptor_compute_ssbo", test_push_descriptor_compute_ssbo),
    ("vk_pipe_robustness2_null_descriptor", test_robustness2_null_descriptor),
    // 5. Transform Feedback (4)
    ("vk_pipe_xfb_capture_vertices", test_xfb_capture_vertices),
    ("vk_pipe_xfb_multiple_buffers", test_xfb_multiple_buffers),
    ("vk_pipe_xfb_counter_draw_indirect_byte_count", test_xfb_counter_draw_indirect_byte_count),
    ("vk_pipe_xfb_pause_resume", test_xfb_pause_resume),
    // 6. HostShadow rapid map/unmap + submit interleaving (2)
    ("vk_mem_hostshadow_rapid_map_unmap_64x", test_hostshadow_rapid_map_unmap_64x),
    ("vk_order_hostshadow_interleaved_ring_64x", test_hostshadow_interleaved_ring_64x),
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

/// Flexible graphics pipeline builder supporting dynamic rendering (`render_pass == null`),
/// custom dynamic states (EDS1), and optional rasterizer discard (XFB).
struct ModernGfxPipeCfg<'a> {
    vert_spv: &'a [u32],
    frag_spv: Option<&'a [u32]>,
    render_pass: vk::RenderPass,
    color_formats: &'a [vk::Format],
    depth_format: vk::Format,
    stencil_format: vk::Format,
    set_layouts: &'a [vk::DescriptorSetLayout],
    push_const_size: u32,
    push_const_stages: vk::ShaderStageFlags,
    vertex_bindings: &'a [vk::VertexInputBindingDescription],
    vertex_attrs: &'a [vk::VertexInputAttributeDescription],
    topology: vk::PrimitiveTopology,
    cull_mode: vk::CullModeFlags,
    front_face: vk::FrontFace,
    rasterizer_discard: bool,
    samples: vk::SampleCountFlags,
    depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'a>,
    blend_attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    dynamic_states: &'a [vk::DynamicState],
}

impl<'a> ModernGfxPipeCfg<'a> {
    fn dynrender(
        vert_spv: &'a [u32],
        frag_spv: &'a [u32],
        color_formats: &'a [vk::Format],
    ) -> Self {
        let blend_attachments = vec![
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(false);
            color_formats.len()
        ];
        Self {
            vert_spv,
            frag_spv: Some(frag_spv),
            render_pass: vk::RenderPass::null(),
            color_formats,
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            set_layouts: &[],
            push_const_size: 48,
            push_const_stages: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            vertex_bindings: &[],
            vertex_attrs: &[],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
            rasterizer_discard: false,
            samples: vk::SampleCountFlags::TYPE_1,
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default(),
            blend_attachments,
            dynamic_states: &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR],
        }
    }
}

fn build_modern_gfx_pipeline(
    ctx: &VkContext,
    cfg: &ModernGfxPipeCfg<'_>,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let vert_mod = ctx.create_shader_module(cfg.vert_spv)?;
    let frag_mod = match cfg.frag_spv {
        Some(spv) => match ctx.create_shader_module(spv) {
            Ok(m) => Some(m),
            Err(e) => {
                // SAFETY: Valid shader module.
                unsafe { ctx.device.destroy_shader_module(vert_mod, None) };
                return Err(e);
            }
        },
        None => None,
    };

    let push_ranges = if cfg.push_const_size > 0 {
        vec![vk::PushConstantRange::default()
            .stage_flags(cfg.push_const_stages)
            .offset(0)
            .size(cfg.push_const_size)]
    } else {
        Vec::new()
    };
    let pl_ci = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(cfg.set_layouts)
        .push_constant_ranges(&push_ranges);
    // SAFETY: Valid device & create info.
    let layout = match unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                if let Some(fm) = frag_mod {
                    ctx.device.destroy_shader_module(fm, None);
                }
                ctx.device.destroy_shader_module(vert_mod, None);
            }
            return Err(format!("vkCreatePipelineLayout(modern) failed: {e}"));
        }
    };

    let entry_name = CString::new("main").expect("valid cstr");
    let mut stages = vec![vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert_mod)
        .name(&entry_name)];
    if let Some(fm) = frag_mod {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fm)
                .name(&entry_name),
        );
    }

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(cfg.vertex_bindings)
        .vertex_attribute_descriptions(cfg.vertex_attrs);
    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(cfg.topology);

    let has_vp_count = cfg
        .dynamic_states
        .contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
    let has_sc_count = cfg
        .dynamic_states
        .contains(&vk::DynamicState::SCISSOR_WITH_COUNT);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(if has_vp_count { 0 } else { 1 })
        .scissor_count(if has_sc_count { 0 } else { 1 });

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cfg.cull_mode)
        .front_face(cfg.front_face)
        .rasterizer_discard_enable(cfg.rasterizer_discard)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(cfg.samples);
    let color_blending =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(&cfg.blend_attachments);
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(cfg.dynamic_states);

    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(cfg.color_formats)
        .depth_attachment_format(cfg.depth_format)
        .stencil_attachment_format(cfg.stencil_format);

    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&cfg.depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .render_pass(cfg.render_pass)
        .subpass(0);
    if cfg.render_pass == vk::RenderPass::null() {
        gp_ci = gp_ci.push_next(&mut rendering_ci);
    }

    // SAFETY: All pipeline state structs and shader modules remain valid through creation.
    let res = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_ci], None)
    };
    unsafe {
        if let Some(fm) = frag_mod {
            ctx.device.destroy_shader_module(fm, None);
        }
        ctx.device.destroy_shader_module(vert_mod, None);
    }
    match res {
        Ok(pipes) => Ok((layout, pipes[0])),
        Err((_, e)) => {
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            Err(format!("vkCreateGraphicsPipelines(modern) failed: {e}"))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_img_barrier2(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    dst_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_access: vk::AccessFlags2,
) {
    let ib = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&ib);
    // SAFETY: Caller is inside an active command buffer recording with sync2 enabled.
    unsafe { dev.cmd_pipeline_barrier2(cb, &dep) };
}

fn pick_stencil_depth_format(fix: &VkFixture) -> Option<(vk::Format, vk::ImageAspectFlags)> {
    let req = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT;
    if fix.format_supports(vk::Format::D24_UNORM_S8_UINT, req) {
        Some((
            vk::Format::D24_UNORM_S8_UINT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        ))
    } else if fix.format_supports(vk::Format::D32_SFLOAT_S8_UINT, req) {
        Some((
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        ))
    } else {
        None
    }
}

// ===========================================================================
// 1. Vulkan 1.3 Synchronization2 (11 tests)
// ===========================================================================

fn test_sync2_buffer_barrier_raw(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_buf_raw", 0);
    finish(fix, (|| {
        let count = 4096usize;
        let bytes = (count * 4) as u64;
        let mut src_data = vec![0u32; count];
        fill_prng_u32(&mut src_data, 0x51C2_0001);

        let stage = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let dev_in = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let dev_out = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let (rb, _) = fix
            .ctx
            .create_readback_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&stage, &src_data)?;
            fix.update_desc_ssbos(set, &[(0, dev_in.buffer, bytes), (1, dev_out.buffer, bytes)]);
            let pc: [u32; 4] = [count as u32, 7, 13, 0];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_copy_buffer(
                    cb,
                    stage.buffer,
                    dev_in.buffer,
                    &[vk::BufferCopy::default().size(bytes)],
                );
                let bmb1 = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                    .buffer(dev_in.buffer)
                    .size(vk::WHOLE_SIZE)];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&bmb1),
                );
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    fix.affine_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc),
                );
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);

                let bmb2 = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .buffer(dev_out.buffer)
                    .size(vk::WHOLE_SIZE)];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&bmb2),
                );
                dev.cmd_copy_buffer(
                    cb,
                    dev_out.buffer,
                    rb.buffer,
                    &[vk::BufferCopy::default().size(bytes)],
                );
                let bmb3 = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)
                    .buffer(rb.buffer)
                    .size(vk::WHOLE_SIZE)];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&bmb3),
                );
            })?;
            let got = fix.ctx.read_buffer_u32(&rb, count)?;
            for (i, (&x, &g)) in src_data.iter().zip(got.iter()).enumerate() {
                let exp = x.wrapping_mul(7).wrapping_add(13);
                if g != exp {
                    return Err(format!("sync2 RAW mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "sync2 BufferMemoryBarrier2 RAW 4096 u32"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(rb);
        fix.ctx.destroy_buffer(dev_out);
        fix.ctx.destroy_buffer(dev_in);
        fix.ctx.destroy_buffer(stage);
        res
    })())
}

fn test_sync2_buffer_barrier_war(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_buf_war", 0);
    finish(fix, (|| {
        let count = 4096usize;
        let bytes = (count * 4) as u64;
        let mut init = vec![0u32; count];
        fill_prng_u32(&mut init, 0x51C2_0002);

        let shared = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let out = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&shared, &init)?;
            fix.update_desc_ssbos(set, &[(0, shared.buffer, bytes), (1, out.buffer, bytes)]);
            let pc: [u32; 4] = [count as u32, 3, 5, 0];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    fix.affine_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc),
                );
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);

                // WAR barrier: compute MUST finish reading `shared` before cmd_fill_buffer overwrites it!
                let war = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::CLEAR)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .buffer(shared.buffer)
                    .size(vk::WHOLE_SIZE)];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&war),
                );
                dev.cmd_fill_buffer(cb, shared.buffer, 0, vk::WHOLE_SIZE, 0xDEAD_BEEF);

                let host_b = [vk::MemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::CLEAR,
                    )
                    .src_access_mask(
                        vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                dev.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&host_b),
                );
            })?;
            let got_out = fix.ctx.read_buffer_u32(&out, count)?;
            let got_shared = fix.ctx.read_buffer_u32(&shared, count)?;
            for i in 0..count {
                let exp = init[i].wrapping_mul(3).wrapping_add(5);
                if got_out[i] != exp {
                    return Err(format!(
                        "sync2 WAR hazard corrupted read at [{i}]: got 0x{:08X} exp 0x{exp:08X}",
                        got_out[i]
                    ));
                }
                if got_shared[i] != 0xDEAD_BEEF {
                    return Err(format!(
                        "sync2 WAR fill mismatch at [{i}]: got 0x{:08X}",
                        got_shared[i]
                    ));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got_out), "sync2 BufferMemoryBarrier2 WAR"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(out);
        fix.ctx.destroy_buffer(shared);
        res
    })())
}

fn test_sync2_buffer_barrier_waw(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_buf_waw", 0);
    finish(fix, (|| {
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let data = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let trace = fix.ctx.create_buffer(
            64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;

        let res = (|| {
            let init: Vec<u32> = (0..count as u32).map(|i| i + 1).collect();
            fix.ctx.write_buffer_u32(&data, &init)?;
            fix.ctx.write_buffer_u32(&trace, &[0u32; 16])?;
            fix.update_desc_ssbos(set, &[(0, data.buffer, bytes), (1, trace.buffer, 64)]);

            // 6 sequential non-commutative inplace affine steps separated by sync2 WAW barriers
            let steps: [(u32, u32); 6] = [(3, 1), (5, 7), (2, 11), (7, 3), (3, 19), (11, 5)];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.inplace_pipe.pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.inplace_pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                for (si, &(mul, add)) in steps.iter().enumerate() {
                    let pc: [u32; 6] = [count as u32, mul, add, 0, si as u32, (si + 100) as u32];
                    dev.cmd_push_constants(
                        cb,
                        fix.inplace_pipe.pipe_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::cast_slice(&pc),
                    );
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                    let waw = [vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(
                            vk::AccessFlags2::SHADER_STORAGE_READ
                                | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        )
                        .buffer(data.buffer)
                        .size(vk::WHOLE_SIZE)];
                    dev.cmd_pipeline_barrier2(
                        cb,
                        &vk::DependencyInfo::default().buffer_memory_barriers(&waw),
                    );
                }
            })?;

            let got = fix.ctx.read_buffer_u32(&data, count)?;
            for (i, &g) in got.iter().enumerate() {
                let mut exp = (i as u32) + 1;
                for &(mul, add) in &steps {
                    exp = exp.wrapping_mul(mul).wrapping_add(add);
                }
                if g != exp {
                    return Err(format!("sync2 WAW mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "sync2 BufferMemoryBarrier2 WAW 6 steps"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(data);
        res
    })())
}

fn test_sync2_image_layout_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_img_chain", 0);
    finish(fix, (|| {
        let (w, h) = (32u32, 32u32);
        let bytes = (w * h * 4) as u64;
        let img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let dst_img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let src = fix.ctx.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;
        let (rb, _) = fix
            .ctx
            .create_readback_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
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
            let mut pixels = vec![0u8; bytes as usize];
            for (i, b) in pixels.iter_mut().enumerate() {
                *b = ((i * 37 + 19) & 0xFF) as u8;
            }
            fix.ctx.write_buffer(&src, &pixels)?;
            let ii0 = [vk::DescriptorImageInfo::default()
                .image_view(img.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let ii1 = [vk::DescriptorImageInfo::default()
                .image_view(dst_img.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let wr = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ii0),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ii1),
            ];
            unsafe { fix.ctx.device.update_descriptor_sets(&wr, &[]) };

            let pc: [u32; 2] = [w, h];
            fix.run_oneshot(|dev, cb| unsafe {
                // UNDEFINED -> TRANSFER_DST (src image) & UNDEFINED -> GENERAL (dst image)
                cmd_img_barrier2(
                    dev,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                cmd_img_barrier2(
                    dev,
                    cb,
                    dst_img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::NONE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                );
                let reg = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })];
                dev.cmd_copy_buffer_to_image(
                    cb,
                    src.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &reg,
                );
                // TRANSFER_DST -> GENERAL (compute invert src -> dst)
                cmd_img_barrier2(
                    dev,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COPY,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::AccessFlags2::SHADER_STORAGE_READ,
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc),
                );
                dev.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
                // GENERAL -> TRANSFER_SRC
                cmd_img_barrier2(
                    dev,
                    cb,
                    dst_img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::PipelineStageFlags2::COPY,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                dev.cmd_copy_image_to_buffer(
                    cb,
                    dst_img.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb.buffer,
                    &reg,
                );
            })?;

            let got = fix.ctx.read_buffer(&rb, bytes as usize)?;
            for i in 0..(w * h) as usize {
                let base = i * 4;
                for ch in 0..3 {
                    let exp = 255u8 - pixels[base + ch];
                    if !near_u8(got[base + ch], exp, 1) {
                        return Err(format!(
                            "sync2 image chain mismatch px {i} ch {ch}: got {} exp {exp}",
                            got[base + ch]
                        ));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&got), "sync2 ImageMemoryBarrier2 UNDEF->DST->GEN->SRC"))
        })();

        fix.free_desc_set(set);
        pipe.destroy(&fix.ctx.device);
        fix.ctx.destroy_buffer(rb);
        fix.ctx.destroy_buffer(src);
        fix.destroy_image(dst_img);
        fix.destroy_image(img);
        res
    })())
}

fn test_sync2_global_memory_barrier(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_global_mb", 0);
    finish(fix, (|| {
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let b0 = fix
            .ctx
            .create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b1 = fix
            .ctx
            .create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b2 = fix
            .ctx
            .create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set_fill = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let set_a = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let set_b = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            fix.update_desc_ssbos(set_fill, &[(0, b0.buffer, bytes)]);
            fix.update_desc_ssbos(set_a, &[(0, b0.buffer, bytes), (1, b1.buffer, bytes)]);
            fix.update_desc_ssbos(set_b, &[(0, b1.buffer, bytes), (1, b2.buffer, bytes)]);

            let seed = 0x1357_9BDFu32;
            let pc_fill: [u32; 2] = [count as u32, seed];
            let pc1: [u32; 4] = [count as u32, 5, 17, 0];
            let pc2: [u32; 4] = [count as u32, 9, 31, 0];
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);

            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.xor_fill_pipe.pipe_layout,
                    0,
                    &[set_fill],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    fix.xor_fill_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc_fill),
                );
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                dev.cmd_pipeline_barrier2(cb, &dep);

                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipe_layout,
                    0,
                    &[set_a],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    fix.affine_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc1),
                );
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                dev.cmd_pipeline_barrier2(cb, &dep);

                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    fix.affine_pipe.pipe_layout,
                    0,
                    &[set_b],
                    &[],
                );
                dev.cmd_push_constants(
                    cb,
                    fix.affine_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc2),
                );
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
            })?;

            let got = fix.ctx.read_buffer_u32(&b2, count)?;
            for (i, &g) in got.iter().enumerate() {
                let v0 = (i as u32) ^ seed;
                let v1 = v0.wrapping_mul(5).wrapping_add(17);
                let exp = v1.wrapping_mul(9).wrapping_add(31);
                if g != exp {
                    return Err(format!(
                        "sync2 global MemoryBarrier2 mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"
                    ));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "sync2 global MemoryBarrier2 3-stage"))
        })();

        fix.free_desc_set(set_b);
        fix.free_desc_set(set_a);
        fix.free_desc_set(set_fill);
        fix.ctx.destroy_buffer(b2);
        fix.ctx.destroy_buffer(b1);
        fix.ctx.destroy_buffer(b0);
        res
    })())
}

fn test_sync2_queue_submit2_compute(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_submit2_comp", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let buf = fix
            .ctx
            .create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, buf.buffer, bytes)]);
            let seed = 0xCAFE_4321u32;
            let pc: [u32; 2] = [count as u32, seed];
            unsafe {
                dev.begin_command_buffer(
                    cbs[0],
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin cb: {e}"))?;
                dev.cmd_bind_pipeline(cbs[0], vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(
                    cbs[0],
                    vk::PipelineBindPoint::COMPUTE,
                    fix.xor_fill_pipe.pipe_layout,
                    0,
                    &[set],
                    &[],
                );
                dev.cmd_push_constants(
                    cbs[0],
                    fix.xor_fill_pipe.pipe_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&pc),
                );
                dev.cmd_dispatch(cbs[0], (count as u32).div_ceil(256), 1, 1);
                dev.end_command_buffer(cbs[0])
                    .map_err(|e| format!("end cb: {e}"))?;

                let cb_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[0])];
                let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cb_infos)];
                dev.queue_submit2(fix.ctx.queue, &submits, fence)
                    .map_err(|e| format!("vkQueueSubmit2 failed: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait fence: {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&buf, count)?;
            for (i, &g) in got.iter().enumerate() {
                let exp = (i as u32) ^ seed;
                if g != exp {
                    return Err(format!("queue_submit2 mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkQueueSubmit2 basic compute"))
        })();

        unsafe {
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(buf);
        res
    })())
}

fn test_sync2_queue_submit2_binsem_chain(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_submit2_binsem", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let b0 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b1 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b2 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set_fill = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let set_a = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let set_b = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(3)?;
        let s0 = fix.ctx.create_binary_semaphore()?;
        let s1 = fix.ctx.create_binary_semaphore()?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            fix.update_desc_ssbos(set_fill, &[(0, b0.buffer, bytes)]);
            fix.update_desc_ssbos(set_a, &[(0, b0.buffer, bytes), (1, b1.buffer, bytes)]);
            fix.update_desc_ssbos(set_b, &[(0, b1.buffer, bytes), (1, b2.buffer, bytes)]);
            let seed = 0xAA55_1234u32;
            let pc_fill: [u32; 2] = [count as u32, seed];
            let pc1: [u32; 4] = [count as u32, 3, 11, 0];
            let pc2: [u32; 4] = [count as u32, 7, 29, 0];

            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                dev.begin_command_buffer(cbs[0], &bi).map_err(|e| e.to_string())?;
                dev.cmd_bind_pipeline(cbs[0], vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cbs[0], vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set_fill], &[]);
                dev.cmd_push_constants(cbs[0], fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc_fill));
                dev.cmd_dispatch(cbs[0], (count as u32).div_ceil(256), 1, 1);
                dev.end_command_buffer(cbs[0]).map_err(|e| e.to_string())?;

                dev.begin_command_buffer(cbs[1], &bi).map_err(|e| e.to_string())?;
                dev.cmd_bind_pipeline(cbs[1], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cbs[1], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set_a], &[]);
                dev.cmd_push_constants(cbs[1], fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc1));
                dev.cmd_dispatch(cbs[1], (count as u32).div_ceil(256), 1, 1);
                dev.end_command_buffer(cbs[1]).map_err(|e| e.to_string())?;

                dev.begin_command_buffer(cbs[2], &bi).map_err(|e| e.to_string())?;
                dev.cmd_bind_pipeline(cbs[2], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cbs[2], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set_b], &[]);
                dev.cmd_push_constants(cbs[2], fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc2));
                dev.cmd_dispatch(cbs[2], (count as u32).div_ceil(256), 1, 1);
                dev.end_command_buffer(cbs[2]).map_err(|e| e.to_string())?;

                let cb0 = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[0])];
                let sig0 = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(s0)
                    .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                dev.queue_submit2(
                    fix.ctx.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cb0).signal_semaphore_infos(&sig0)],
                    vk::Fence::null(),
                ).map_err(|e| format!("submit2[0]: {e}"))?;

                let cb1 = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[1])];
                let wait0 = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(s0)
                    .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                let sig1 = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(s1)
                    .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                dev.queue_submit2(
                    fix.ctx.queue,
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait0)
                        .command_buffer_infos(&cb1)
                        .signal_semaphore_infos(&sig1)],
                    vk::Fence::null(),
                ).map_err(|e| format!("submit2[1]: {e}"))?;

                let cb2 = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[2])];
                let wait1 = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(s1)
                    .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                dev.queue_submit2(
                    fix.ctx.queue,
                    &[vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait1)
                        .command_buffer_infos(&cb2)],
                    fence,
                ).map_err(|e| format!("submit2[2]: {e}"))?;

                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait fence: {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&b2, count)?;
            for (i, &g) in got.iter().enumerate() {
                let exp = (((i as u32) ^ seed).wrapping_mul(3).wrapping_add(11))
                    .wrapping_mul(7)
                    .wrapping_add(29);
                if g != exp {
                    return Err(format!("submit2 binsem mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkQueueSubmit2 3-stage binary semaphore chain"))
        })();

        unsafe {
            dev.destroy_fence(fence, None);
            dev.destroy_semaphore(s1, None);
            dev.destroy_semaphore(s0, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set_b);
        fix.free_desc_set(set_a);
        fix.free_desc_set(set_fill);
        fix.ctx.destroy_buffer(b2);
        fix.ctx.destroy_buffer(b1);
        fix.ctx.destroy_buffer(b0);
        res
    })())
}

fn test_sync2_queue_submit2_timeline(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled || !fix.ctx.info.timeline_semaphore {
        return CaseOutcome::Skip("requires Vulkan 1.3 sync2 + timeline_semaphore".into());
    }
    wd.beat("sync2_submit2_tl", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let data = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let trace = fix.ctx.create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(3)?;
        let tl = fix.ctx.create_timeline_semaphore(0)?;

        let res = (|| {
            let init: Vec<u32> = (0..count as u32).collect();
            fix.ctx.write_buffer_u32(&data, &init)?;
            fix.ctx.write_buffer_u32(&trace, &[0u32; 16])?;
            fix.update_desc_ssbos(set, &[(0, data.buffer, bytes), (1, trace.buffer, 64)]);

            let steps: [(u32, u32); 3] = [(3, 2), (5, 9), (7, 13)];
            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                for (si, &(mul, add)) in steps.iter().enumerate() {
                    dev.begin_command_buffer(cbs[si], &bi).map_err(|e| e.to_string())?;
                    dev.cmd_bind_pipeline(cbs[si], vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(cbs[si], vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipe_layout, 0, &[set], &[]);
                    let pc: [u32; 6] = [count as u32, mul, add, 0, si as u32, (si + 1) as u32];
                    dev.cmd_push_constants(cbs[si], fix.inplace_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_dispatch(cbs[si], (count as u32).div_ceil(256), 1, 1);
                    dev.end_command_buffer(cbs[si]).map_err(|e| e.to_string())?;
                }
                // Submit step 0 (0->1), step 1 (1->2), step 2 (2->3) via VkSemaphoreSubmitInfo::value!
                for si in 0..3u64 {
                    let cb_i = [vk::CommandBufferSubmitInfo::default().command_buffer(cbs[si as usize])];
                    let wait_i = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(tl)
                        .value(si)
                        .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                    let sig_i = [vk::SemaphoreSubmitInfo::default()
                        .semaphore(tl)
                        .value(si + 1)
                        .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
                    let si2 = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait_i)
                        .command_buffer_infos(&cb_i)
                        .signal_semaphore_infos(&sig_i);
                    dev.queue_submit2(fix.ctx.queue, &[si2], vk::Fence::null())
                        .map_err(|e| format!("submit2 timeline[{si}]: {e}"))?;
                }
                let sems = [tl];
                let vals = [3u64];
                dev.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals),
                    FENCE_TIMEOUT_NS,
                )
                .map_err(|e| format!("wait timeline 3: {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&data, count)?;
            for (i, &g) in got.iter().enumerate() {
                let mut exp = i as u32;
                for &(mul, add) in &steps {
                    exp = exp.wrapping_mul(mul).wrapping_add(add);
                }
                if g != exp {
                    return Err(format!("submit2 timeline mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkQueueSubmit2 timeline 0->1->2->3"))
        })();

        unsafe {
            dev.destroy_semaphore(tl, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(data);
        res
    })())
}

fn test_sync2_queue_submit2_multi_cb(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_multi_cb", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let seg = 512usize;
        let total = seg * 4;
        let bytes = (total * 4) as u64;
        let data = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let trace = fix.ctx.create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let cbs = fix.ctx.alloc_cmd_buffers(4)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let init: Vec<u32> = (0..total as u32).map(|i| i + 10).collect();
            fix.ctx.write_buffer_u32(&data, &init)?;
            fix.ctx.write_buffer_u32(&trace, &[0u32; 16])?;
            fix.update_desc_ssbos(set, &[(0, data.buffer, bytes), (1, trace.buffer, 64)]);

            let bi = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            unsafe {
                for (si, &cb) in cbs.iter().enumerate() {
                    dev.begin_command_buffer(cb, &bi).map_err(|e| e.to_string())?;
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipe_layout, 0, &[set], &[]);
                    let pc: [u32; 6] = [
                        seg as u32,
                        (si as u32) + 2,
                        (si as u32) * 10 + 1,
                        (si * seg) as u32,
                        si as u32,
                        (si + 50) as u32,
                    ];
                    dev.cmd_push_constants(cb, fix.inplace_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_dispatch(cb, (seg as u32).div_ceil(256), 1, 1);
                    dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
                }
                let cb_infos: Vec<vk::CommandBufferSubmitInfo> = cbs
                    .iter()
                    .map(|&cb| vk::CommandBufferSubmitInfo::default().command_buffer(cb))
                    .collect();
                dev.queue_submit2(
                    fix.ctx.queue,
                    &[vk::SubmitInfo2::default().command_buffer_infos(&cb_infos)],
                    fence,
                )
                .map_err(|e| format!("submit2 multi_cb: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait fence: {e}"))?;
            }
            let got = fix.ctx.read_buffer_u32(&data, total)?;
            for si in 0..4usize {
                let mul = (si as u32) + 2;
                let add = (si as u32) * 10 + 1;
                for j in 0..seg {
                    let idx = si * seg + j;
                    let exp = ((idx as u32) + 10).wrapping_mul(mul).wrapping_add(add);
                    if got[idx] != exp {
                        return Err(format!(
                            "submit2 multi_cb seg {si} idx {idx}: got 0x{:08X} exp 0x{exp:08X}",
                            got[idx]
                        ));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkQueueSubmit2 4-cmdbuf batch"))
        })();

        unsafe {
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
        }
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(data);
        res
    })())
}

fn test_sync2_event2_set_wait(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_event2", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 2048usize;
        let bytes = (count * 4) as u64;
        let b0 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b1 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set_fill = fix.alloc_desc_set(fix.xor_fill_pipe.desc_layout)?;
        let set_aff = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;
        let ev = unsafe {
            dev.create_event(
                &vk::EventCreateInfo::default().flags(vk::EventCreateFlags::DEVICE_ONLY),
                None,
            )
        }
        .map_err(|e| format!("create_event: {e}"))?;

        let res = (|| {
            fix.update_desc_ssbos(set_fill, &[(0, b0.buffer, bytes)]);
            fix.update_desc_ssbos(set_aff, &[(0, b0.buffer, bytes), (1, b1.buffer, bytes)]);
            let seed = 0x7777_1111u32;
            let pc_fill: [u32; 2] = [count as u32, seed];
            let pc_aff: [u32; 4] = [count as u32, 13, 41, 0];

            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.xor_fill_pipe.pipe_layout, 0, &[set_fill], &[]);
                dev.cmd_push_constants(cb, fix.xor_fill_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc_fill));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);

                let bmb = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                    .buffer(b0.buffer)
                    .size(vk::WHOLE_SIZE)];
                let dep = vk::DependencyInfo::default().buffer_memory_barriers(&bmb);
                dev.cmd_set_event2(cb, ev, &dep);
                dev.cmd_wait_events2(cb, &[ev], &[dep]);

                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set_aff], &[]);
                dev.cmd_push_constants(cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc_aff));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
            })?;

            let got = fix.ctx.read_buffer_u32(&b1, count)?;
            for (i, &g) in got.iter().enumerate() {
                let exp = ((i as u32) ^ seed).wrapping_mul(13).wrapping_add(41);
                if g != exp {
                    return Err(format!("event2 set/wait mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkCmdSetEvent2 + vkCmdWaitEvents2"))
        })();

        unsafe { dev.destroy_event(ev, None) };
        fix.free_desc_set(set_aff);
        fix.free_desc_set(set_fill);
        fix.ctx.destroy_buffer(b1);
        fix.ctx.destroy_buffer(b0);
        res
    })())
}

fn test_sync2_event2_reset_reuse(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.sync2_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 synchronization2 not supported".into());
    }
    wd.beat("sync2_event2_reset", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let data = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let trace = fix.ctx.create_buffer(64, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.inplace_pipe.desc_layout)?;
        let ev = unsafe {
            dev.create_event(
                &vk::EventCreateInfo::default().flags(vk::EventCreateFlags::DEVICE_ONLY),
                None,
            )
        }
        .map_err(|e| format!("create_event: {e}"))?;

        let res = (|| {
            let init: Vec<u32> = (0..count as u32).map(|i| i + 3).collect();
            fix.ctx.write_buffer_u32(&data, &init)?;
            fix.ctx.write_buffer_u32(&trace, &[0u32; 16])?;
            fix.update_desc_ssbos(set, &[(0, data.buffer, bytes), (1, trace.buffer, 64)]);

            let steps: [(u32, u32); 3] = [(3, 5), (7, 11), (5, 19)];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.inplace_pipe.pipe_layout, 0, &[set], &[]);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    )];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);

                for (si, &(mul, add)) in steps.iter().enumerate() {
                    let pc: [u32; 6] = [count as u32, mul, add, 0, si as u32, (si + 10) as u32];
                    dev.cmd_push_constants(cb, fix.inplace_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                    if si + 1 < steps.len() {
                        dev.cmd_set_event2(cb, ev, &dep);
                        dev.cmd_wait_events2(cb, &[ev], &[dep]);
                        dev.cmd_reset_event2(cb, ev, vk::PipelineStageFlags2::COMPUTE_SHADER);
                    }
                }
            })?;

            let got = fix.ctx.read_buffer_u32(&data, count)?;
            for (i, &g) in got.iter().enumerate() {
                let mut exp = (i as u32) + 3;
                for &(mul, add) in &steps {
                    exp = exp.wrapping_mul(mul).wrapping_add(add);
                }
                if g != exp {
                    return Err(format!("event2 reset/reuse mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkCmdSetEvent2/WaitEvents2/ResetEvent2 reuse"))
        })();

        unsafe { dev.destroy_event(ev, None) };
        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(trace);
        fix.ctx.destroy_buffer(data);
        res
    })())
}

// ===========================================================================
// 2. Vulkan 1.3 Dynamic Rendering (8 tests)
// ===========================================================================

fn test_dynrender_color_clear_draw(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_color", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM,
            w,
            h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // Clear to blue, draw green rect over right half (x in [0.0, 1.0])
            let pc: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] },
                    })];
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D { width: w, height: h },
                    })
                    .layer_count(1)
                    .color_attachments(&ca);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(
                    cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0, bytemuck::cast_slice(&pc),
                );
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(
                &col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            )?;
            let left = px_rgba(&data, w, 4, 16);
            let right = px_rgba(&data, w, 24, 16);
            if !near_u8(left[0], 0, 2) || !near_u8(left[1], 0, 2) || !near_u8(left[2], 255, 2) {
                return Err(format!("dynrender left clear expected blue, got {left:?}"));
            }
            if !near_u8(right[0], 0, 2) || !near_u8(right[1], 255, 2) || !near_u8(right[2], 0, 2) {
                return Err(format!("dynrender right draw expected green, got {right:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBeginRendering clear+draw (0 RenderPass/FB)"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_dynrender_depth_less(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_depth", 0);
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
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.depth_format = vk::Format::D32_SFLOAT;
        cfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // Draw 1: near red at z=0.3 on left half; Draw 2: far green at z=0.7 fullscreen -> left stays red, right becomes green!
            let pc_near: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_far: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.7, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                cmd_img_barrier(
                    dev, cb, dep.image, vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let da = vk::RenderingAttachmentInfo::default()
                    .image_view(dep.view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1)
                    .color_attachments(&ca)
                    .depth_attachment(&da);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_near));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_far));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let left = px_rgba(&data, w, 6, 16);
            let right = px_rgba(&data, w, 24, 16);
            if !near_u8(left[0], 255, 2) || !near_u8(left[1], 0, 2) {
                return Err(format!("dynrender depth left expected red (occluded far), got {left:?}"));
            }
            if !near_u8(right[0], 0, 2) || !near_u8(right[1], 255, 2) {
                return Err(format!("dynrender depth right expected green, got {right:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBeginRendering D32_SFLOAT LESS"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_dynrender_stencil_replace(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    let Some((ds_fmt, ds_aspect)) = pick_stencil_depth_format(fix) else {
        return CaseOutcome::Skip("no depth+stencil format supported".into());
    };
    wd.beat("dynrender_stencil", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(ds_fmt, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.aspect = ds_aspect;
        let ds = fix.create_image(&dspec)?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];

        let st_write = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::REPLACE)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xFF)
            .write_mask(0xFF)
            .reference(0x55);
        let st_test = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(0xFF)
            .write_mask(0x00)
            .reference(0x55);

        let mut cfg_w = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg_w.depth_format = ds_fmt;
        cfg_w.stencil_format = ds_fmt;
        cfg_w.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true)
            .front(st_write)
            .back(st_write);
        let (layout, pipe_w) = build_modern_gfx_pipeline(&fix.ctx, &cfg_w)?;

        let mut cfg_t = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg_t.depth_format = ds_fmt;
        cfg_t.stencil_format = ds_fmt;
        cfg_t.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .stencil_test_enable(true)
            .front(st_test)
            .back(st_test);
        let (layout_t, pipe_t) = build_modern_gfx_pipeline(&fix.ctx, &cfg_t)?;

        let res = (|| {
            // Write stencil=0x55 on left half (red), then draw fullscreen yellow only where stencil==0x55!
            let pc_left: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_full: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                cmd_img_barrier(
                    dev, cb, ds.image, ds_aspect,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                    vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] } })];
                let dsa = vk::RenderingAttachmentInfo::default()
                    .image_view(ds.view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1)
                    .color_attachments(&ca)
                    .depth_attachment(&dsa)
                    .stencil_attachment(&dsa);
                dev.cmd_begin_rendering(cb, &ri);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_w);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_left));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_t);
                dev.cmd_push_constants(cb, layout_t, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_full));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let left = px_rgba(&data, w, 6, 16);
            let right = px_rgba(&data, w, 24, 16);
            if !near_u8(left[0], 255, 2) || !near_u8(left[1], 255, 2) || !near_u8(left[2], 0, 2) {
                return Err(format!("dynrender stencil left expected yellow, got {left:?}"));
            }
            if !near_u8(right[0], 0, 2) || !near_u8(right[1], 0, 2) || !near_u8(right[2], 255, 2) {
                return Err(format!("dynrender stencil right expected blue clear, got {right:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBeginRendering stencil REPLACE+EQUAL"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe_t, None);
            dev.destroy_pipeline_layout(layout_t, None);
            dev.destroy_pipeline(pipe_w, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(ds);
        fix.destroy_image(col);
        res
    })())
}

fn test_dynrender_mrt_4(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_mrt4", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (16u32, 16u32);
        let mut imgs = Vec::with_capacity(4);
        for _ in 0..4 {
            imgs.push(fix.create_image(&ImageSpec::color_2d(
                vk::Format::R8G8B8A8_UNORM, w, h,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            ))?);
        }
        let fmts = [vk::Format::R8G8B8A8_UNORM; 4];
        let cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_MRT4_SPV, &fmts);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            fix.run_oneshot(|dev, cb| unsafe {
                for img in &imgs {
                    cmd_img_barrier(
                        dev, cb, img.image, vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                    );
                }
                let cas: Vec<vk::RenderingAttachmentInfo> = imgs
                    .iter()
                    .map(|img| {
                        vk::RenderingAttachmentInfo::default()
                            .image_view(img.view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::CLEAR)
                            .store_op(vk::AttachmentStoreOp::STORE)
                            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })
                    })
                    .collect();
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1)
                    .color_attachments(&cas);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            // FRAG_MRT4_SPV outputs: RT0=Red, RT1=Green, RT2=Blue, RT3=Yellow
            let expected: [[u8; 4]; 4] = [
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 0, 255],
            ];
            let mut combined_crc = 0u32;
            for (i, img) in imgs.iter().enumerate() {
                let data = fix.readback_image_2d(img, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
                combined_crc ^= crc32(&data);
                let p = px_rgba(&data, w, 8, 8);
                for ch in 0..4 {
                    if !near_u8(p[ch], expected[i][ch], 2) {
                        return Err(format!("dynrender MRT4 RT{i} got {p:?}, exp {:?}", expected[i]));
                    }
                }
            }
            Ok(fix.metrics_crc(combined_crc, "vkCmdBeginRendering MRT 4 attachments"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        for img in imgs {
            fix.destroy_image(img);
        }
        res
    })())
}

fn test_dynrender_msaa_4x_resolve(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_msaa4x", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let mut msaa_spec = ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        );
        msaa_spec.samples = vk::SampleCountFlags::TYPE_4;
        let msaa = fix.create_image(&msaa_spec)?;
        let resolve = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;

        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.samples = vk::SampleCountFlags::TYPE_4;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 0;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        // Diagonal triangle covering top-left half -> diagonal pixels get ~50% MSAA coverage!
        let verts = [
            PosColVtx { pos: [-1.0, -1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [1.0, -1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [-1.0, 1.0, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, msaa.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                cmd_img_barrier(
                    dev, cb, resolve.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(msaa.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                    .resolve_image_view(resolve.view)
                    .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let ri = vk::RenderingInfo::default()
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1)
                    .color_attachments(&ca);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&resolve, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let tl = px_rgba(&data, w, 2, 2);
            let br = px_rgba(&data, w, 29, 29);
            if !near_u8(tl[0], 255, 2) || !near_u8(br[0], 0, 2) {
                return Err(format!("dynrender MSAA4x corners bad: tl={tl:?} br={br:?}"));
            }
            // Check that at least 8 pixels along the diagonal have intermediate AA values (32..224)
            let mut aa_count = 0usize;
            for i in 0..w {
                let y = h - 1 - i;
                let p = px_rgba(&data, w, i, y);
                if p[0] >= 32 && p[0] <= 224 {
                    aa_count += 1;
                }
            }
            if aa_count < 8 {
                return Err(format!("dynrender MSAA4x inline resolve produced only {aa_count} AA diagonal pixels"));
            }
            Ok(fix.metrics_crc(crc32(&data), format!("dynrender MSAA 4x AVERAGE resolve ({aa_count} AA pixels)")))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(resolve);
        fix.destroy_image(msaa);
        res
    })())
}

fn test_dynrender_load_op_preserve(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_loadop", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            let pc_left: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_right: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };
                // Pass 1: CLEAR + draw left half red
                let ca1 = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca1));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_left));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);

                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                );

                // Pass 2: LOAD_OP_LOAD + draw right half green
                let ca2 = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca2));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_right));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let left = px_rgba(&data, w, 6, 16);
            let right = px_rgba(&data, w, 24, 16);
            if !near_u8(left[0], 255, 2) || !near_u8(left[1], 0, 2) {
                return Err(format!("dynrender LOAD_OP_LOAD lost pass 1 left red: got {left:?}"));
            }
            if !near_u8(right[0], 0, 2) || !near_u8(right[1], 255, 2) {
                return Err(format!("dynrender LOAD_OP_LOAD pass 2 right green bad: got {right:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBeginRendering LOAD_OP_LOAD multi-pass"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_dynrender_secondary_cmdbuf(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_sec_cb", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let sec_ai = vk::CommandBufferAllocateInfo::default()
            .command_pool(fix.ctx.cmd_pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        let sec_cbs = unsafe { dev.allocate_command_buffers(&sec_ai) }
            .map_err(|e| format!("alloc secondary cb: {e}"))?;
        let sec_cb = sec_cbs[0];

        let res = (|| {
            let pc: [f32; 12] = [0.0; 8]
                .into_iter()
                .chain([0.25f32, 0.75, 1.0, 1.0])
                .collect::<Vec<_>>()
                .try_into()
                .expect("12 floats");
            unsafe {
                let mut inh_render = vk::CommandBufferInheritanceRenderingInfo::default()
                    .color_attachment_formats(&fmts)
                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let inh = vk::CommandBufferInheritanceInfo::default().push_next(&mut inh_render);
                let sbi = vk::CommandBufferBeginInfo::default()
                    .flags(
                        vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
                            | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
                    )
                    .inheritance_info(&inh);
                dev.begin_command_buffer(sec_cb, &sbi)
                    .map_err(|e| format!("begin secondary cb: {e}"))?;
                dev.cmd_bind_pipeline(sec_cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, sec_cb, w, h);
                dev.cmd_push_constants(
                    sec_cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0, bytemuck::cast_slice(&pc),
                );
                dev.cmd_draw(sec_cb, 3, 1, 0, 0);
                dev.end_command_buffer(sec_cb)
                    .map_err(|e| format!("end secondary cb: {e}"))?;
            }

            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let ri = vk::RenderingInfo::default()
                    .flags(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS)
                    .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                    .layer_count(1)
                    .color_attachments(&ca);
                dev.cmd_begin_rendering(cb, &ri);
                dev.cmd_execute_commands(cb, &[sec_cb]);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let p = px_rgba(&data, w, 16, 16);
            if !near_u8(p[0], 64, 3) || !near_u8(p[1], 191, 3) || !near_u8(p[2], 255, 2) {
                return Err(format!("dynrender secondary cb expected ~(64,191,255), got {p:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "dynrender secondary CB InheritanceRenderingInfo"))
        })();

        unsafe {
            dev.free_command_buffers(fix.ctx.cmd_pool, &sec_cbs);
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_dynrender_render_area_scissor(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("Vulkan 1.3 dynamic_rendering not supported".into());
    }
    wd.beat("dynrender_area", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            let pc_mag: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                // Pass 1: Clear full image to blue
                let ca1 = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 1.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca1),
                );
                dev.cmd_end_rendering(cb);

                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE, vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                );

                // Pass 2: Sub-rect renderArea (8,8,16x16) with LOAD + scissor matching renderArea
                let sub = vk::Rect2D { offset: vk::Offset2D { x: 8, y: 8 }, extent: vk::Extent2D { width: 16, height: 16 } };
                let ca2 = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(sub)
                        .layer_count(1)
                        .color_attachments(&ca2),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_set_scissor(cb, 0, &[sub]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_mag));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let out_p = px_rgba(&data, w, 2, 2);
            let in_p = px_rgba(&data, w, 16, 16);
            if !near_u8(out_p[2], 255, 2) || !near_u8(out_p[0], 0, 2) {
                return Err(format!("dynrender outside renderArea expected blue, got {out_p:?}"));
            }
            if !near_u8(in_p[0], 255, 2) || !near_u8(in_p[1], 0, 2) || !near_u8(in_p[2], 255, 2) {
                return Err(format!("dynrender inside renderArea expected magenta, got {in_p:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBeginRendering sub-rect renderArea preservation"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

// ===========================================================================
// 3. Extended Dynamic State / Vulkan 1.3 Dynamic State (10 tests)
// ===========================================================================

fn make_tri_verts(x0: f32, x1: f32, ccw: bool, col: [f32; 4]) -> [PosColVtx; 3] {
    // In Vulkan NDC (y down): (-1,-1) is top-left, (1,-1) top-right, (-1,1) bottom-left.
    // Screen-space signed area of (x0,-1)->(x0,1)->(x1,1) is positive (CCW in Vulkan screen coords? Wait:
    // Let's keep explicit opposite windings: winding A vs winding B reversed!)
    if ccw {
        [
            PosColVtx { pos: [x0, -1.0, 0.5, 1.0], col },
            PosColVtx { pos: [x0, 1.0, 0.5, 1.0], col },
            PosColVtx { pos: [x1, 1.0, 0.5, 1.0], col },
        ]
    } else {
        [
            PosColVtx { pos: [x0, -1.0, 0.5, 1.0], col },
            PosColVtx { pos: [x1, 1.0, 0.5, 1.0], col },
            PosColVtx { pos: [x0, 1.0, 0.5, 1.0], col },
        ]
    }
}

fn test_eds_cull_mode_dynamic(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_cull", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (48u32, 16u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::CULL_MODE,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 0;
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        // 3 triangles in 3 horizontal strips: left ([-1,-0.33]), mid ([-0.33,0.33]), right ([0.33,1])
        // All same winding! With NONE -> visible, FRONT -> one visible/one culled, BACK -> opposite!
        let mut verts = Vec::new();
        verts.extend_from_slice(&make_tri_verts(-1.0, -0.34, true, [1.0, 0.0, 0.0, 1.0]));
        verts.extend_from_slice(&make_tri_verts(-0.33, 0.33, true, [0.0, 1.0, 0.0, 1.0]));
        verts.extend_from_slice(&make_tri_verts(0.34, 1.0, true, [0.0, 0.0, 1.0, 1.0]));
        let vbo = fix.ctx.create_buffer(
            (verts.len() * std::mem::size_of::<PosColVtx>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);

                dev.cmd_set_cull_mode(cb, vk::CullModeFlags::NONE);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_set_cull_mode(cb, vk::CullModeFlags::FRONT);
                dev.cmd_draw(cb, 3, 1, 3, 0);
                dev.cmd_set_cull_mode(cb, vk::CullModeFlags::BACK);
                dev.cmd_draw(cb, 3, 1, 6, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            // Sample near bottom-left of each triangle (guaranteed interior!)
            let p_none = px_rgba(&data, w, 3, 13);
            let p_front = px_rgba(&data, w, 19, 13);
            let p_back = px_rgba(&data, w, 35, 13);
            if !near_u8(p_none[0], 255, 2) {
                return Err(format!("eds cull NONE should draw red, got {p_none:?}"));
            }
            let front_lit = p_front[1] > 200;
            let back_lit = p_back[2] > 200;
            if front_lit == back_lit {
                return Err(format!(
                    "eds dynamic cull FRONT vs BACK did not toggle! front={p_front:?} back={p_back:?}"
                ));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetCullMode NONE/FRONT/BACK on 1 pipeline"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_front_face_dynamic(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_frontface", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 16u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::FRONT_FACE,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.cull_mode = vk::CullModeFlags::BACK;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 0;
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let mut verts = Vec::new();
        verts.extend_from_slice(&make_tri_verts(-1.0, 0.0, true, [1.0, 0.0, 0.0, 1.0]));
        verts.extend_from_slice(&make_tri_verts(0.0, 1.0, true, [0.0, 1.0, 0.0, 1.0]));
        let vbo = fix.ctx.create_buffer(
            (verts.len() * std::mem::size_of::<PosColVtx>()) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);

                dev.cmd_set_front_face(cb, vk::FrontFace::COUNTER_CLOCKWISE);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_set_front_face(cb, vk::FrontFace::CLOCKWISE);
                dev.cmd_draw(cb, 3, 1, 3, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let left = px_rgba(&data, w, 4, 13);
            let right = px_rgba(&data, w, 20, 13);
            let left_lit = left[0] > 200;
            let right_lit = right[1] > 200;
            if left_lit == right_lit {
                return Err(format!("eds front face CCW vs CW did not toggle: left={left:?} right={right:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetFrontFace CCW vs CW"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_primitive_topology_dynamic(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_topology", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 0;
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        // Vertices 0..3: single red triangle on left half (TRIANGLE_LIST)
        // Vertices 3..7: 4-vertex green quad on right half (TRIANGLE_STRIP -> covers BOTH halves of right side!)
        let red = [1.0f32, 0.0, 0.0, 1.0];
        let grn = [0.0f32, 1.0, 0.0, 1.0];
        let verts = [
            PosColVtx { pos: [-1.0, -1.0, 0.5, 1.0], col: red },
            PosColVtx { pos: [0.0, -1.0, 0.5, 1.0], col: red },
            PosColVtx { pos: [-1.0, 1.0, 0.5, 1.0], col: red },
            // Triangle strip quad on right half x in [0, 1], y in [-1, 1]
            PosColVtx { pos: [0.0, -1.0, 0.5, 1.0], col: grn },
            PosColVtx { pos: [1.0, -1.0, 0.5, 1.0], col: grn },
            PosColVtx { pos: [0.0, 1.0, 0.5, 1.0], col: grn },
            PosColVtx { pos: [1.0, 1.0, 0.5, 1.0], col: grn },
        ];
        let vbo = fix.ctx.create_buffer(
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&verts))?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);

                dev.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_STRIP);
                dev.cmd_draw(cb, 4, 1, 3, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let left_tl = px_rgba(&data, w, 3, 3);
            let right_tl = px_rgba(&data, w, 20, 4);
            let right_br = px_rgba(&data, w, 29, 29);
            if !near_u8(left_tl[0], 255, 2) {
                return Err(format!("eds TRIANGLE_LIST left_tl expected red, got {left_tl:?}"));
            }
            if !near_u8(right_tl[1], 255, 2) || !near_u8(right_br[1], 255, 2) {
                return Err(format!(
                    "eds TRIANGLE_STRIP right quad expected green at both tris, got tl={right_tl:?} br={right_br:?}"
                ));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetPrimitiveTopology LIST vs STRIP"))
        })();

        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_viewport_with_count(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_vp_count", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            let pc_r: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_b: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                dev.cmd_set_scissor_with_count(
                    cb,
                    &[vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }],
                );
                // Left viewport -> Red
                dev.cmd_set_viewport_with_count(
                    cb,
                    &[vk::Viewport { x: 0.0, y: 0.0, width: 16.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 }],
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_r));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                // Right viewport -> Blue
                dev.cmd_set_viewport_with_count(
                    cb,
                    &[vk::Viewport { x: 16.0, y: 0.0, width: 16.0, height: 32.0, min_depth: 0.0, max_depth: 1.0 }],
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_b));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[0], 255, 2) || !near_u8(l[2], 0, 2) {
                return Err(format!("eds viewport_with_count left expected red, got {l:?}"));
            }
            if !near_u8(r[2], 255, 2) || !near_u8(r[0], 0, 2) {
                return Err(format!("eds viewport_with_count right expected blue, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetViewportWithCount left/right"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_scissor_with_count(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_sc_count", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            let pc_g: [f32; 12] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(
                    dev, cb, col.image, vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1,
                );
                let ca = [vk::RenderingAttachmentInfo::default()
                    .image_view(col.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(
                    cb,
                    &vk::RenderingInfo::default()
                        .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } })
                        .layer_count(1)
                        .color_attachments(&ca),
                );
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                dev.cmd_set_viewport_with_count(
                    cb,
                    &[vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }],
                );
                dev.cmd_set_scissor_with_count(
                    cb,
                    &[vk::Rect2D { offset: vk::Offset2D { x: 10, y: 10 }, extent: vk::Extent2D { width: 12, height: 12 } }],
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_g));
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let outside = px_rgba(&data, w, 4, 4);
            let inside = px_rgba(&data, w, 16, 16);
            if !near_u8(outside[1], 0, 2) {
                return Err(format!("eds scissor_with_count leaked outside: {outside:?}"));
            }
            if !near_u8(inside[1], 255, 2) {
                return Err(format!("eds scissor_with_count missed inside: {inside:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetScissorWithCount 12x12 clip"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_depth_test_enable(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_depth_test", 0);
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
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_TEST_ENABLE,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.depth_format = vk::Format::D32_SFLOAT;
        cfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // 1) DepthTest=TRUE: draw red fullscreen at z=0.2 (writes depth=0.2)
            // 2) DepthTest=TRUE: draw green left half at z=0.8 -> FAILS (left stays red)
            // 3) DepthTest=FALSE: draw blue right half at z=0.8 -> PASSES (right becomes blue!)
            let pc1: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc2: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            let pc3: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, col.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                cmd_img_barrier(dev, cb, dep.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS, vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(col.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                let da = vk::RenderingAttachmentInfo::default().image_view(dep.view).image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca).depth_attachment(&da));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                dev.cmd_set_depth_test_enable(cb, true);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc1));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc2));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                dev.cmd_set_depth_test_enable(cb, false);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc3));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[0], 255, 2) || !near_u8(l[1], 0, 2) {
                return Err(format!("eds depth_test TRUE left should stay red, got {l:?}"));
            }
            if !near_u8(r[2], 255, 2) || !near_u8(r[0], 0, 2) {
                return Err(format!("eds depth_test FALSE right should overwrite blue, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetDepthTestEnable TRUE vs FALSE"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_depth_write_enable(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_depth_write", 0);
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
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.depth_format = vk::Format::D32_SFLOAT;
        cfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // Left half: depthWrite=FALSE, draw red at z=0.2 (depth stays 1.0!)
            // Right half: depthWrite=TRUE, draw red at z=0.2 (depth becomes 0.2!)
            // Fullscreen: draw green at z=0.5 -> left becomes green (since depth=1.0), right stays red (since depth=0.2)!
            let pc_l: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_r: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_g: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, col.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                cmd_img_barrier(dev, cb, dep.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS, vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(col.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                let da = vk::RenderingAttachmentInfo::default().image_view(dep.view).image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca).depth_attachment(&da));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                dev.cmd_set_depth_write_enable(cb, false);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_l));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                dev.cmd_set_depth_write_enable(cb, true);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_r));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_g));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[1], 255, 2) {
                return Err(format!("eds depth_write FALSE left expected green, got {l:?}"));
            }
            if !near_u8(r[0], 255, 2) {
                return Err(format!("eds depth_write TRUE right expected red, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetDepthWriteEnable FALSE vs TRUE"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_depth_compare_op(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_depth_op", 0);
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
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_COMPARE_OP,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.depth_format = vk::Format::D32_SFLOAT;
        cfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // Clear depth = 0.5!
            // Left half: compareOp=LESS, draw green at z=0.3 (0.3 < 0.5 -> PASS) and red at z=0.7 (0.7 < 0.3 -> FAIL) => GREEN
            // Right half: compareOp=GREATER, draw blue at z=0.8 (0.8 > 0.5 -> PASS) and red at z=0.3 (0.3 > 0.8 -> FAIL) => BLUE
            let pc_l1: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0];
            let pc_l2: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.7, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_r1: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
            let pc_r2: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, col.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                cmd_img_barrier(dev, cb, dep.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS, vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(col.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                let da = vk::RenderingAttachmentInfo::default().image_view(dep.view).image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.5, stencil: 0 } });
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca).depth_attachment(&da));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                dev.cmd_set_depth_compare_op(cb, vk::CompareOp::LESS);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_l1));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_l2));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                dev.cmd_set_depth_compare_op(cb, vk::CompareOp::GREATER);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_r1));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_r2));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[1], 255, 2) || !near_u8(l[0], 0, 2) {
                return Err(format!("eds depth_compare_op LESS left expected green, got {l:?}"));
            }
            if !near_u8(r[2], 255, 2) || !near_u8(r[0], 0, 2) {
                return Err(format!("eds depth_compare_op GREATER right expected blue, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetDepthCompareOp LESS vs GREATER"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dep);
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_stencil_test_and_op(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    let Some((ds_fmt, ds_aspect)) = pick_stencil_depth_format(fix) else {
        return CaseOutcome::Skip("no depth+stencil format supported".into());
    };
    wd.beat("eds_stencil_op", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let mut dspec = ImageSpec::depth_2d(ds_fmt, w, h, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        dspec.aspect = ds_aspect;
        let ds = fix.create_image(&dspec)?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        let base_st = vk::StencilOpState::default().compare_mask(0xFF).write_mask(0xFF);
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_SOLID_PC_SPV, &fmts);
        cfg.depth_format = ds_fmt;
        cfg.stencil_format = ds_fmt;
        cfg.depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .front(base_st)
            .back(base_st);
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            let pc_left: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
            let pc_full: [f32; 12] = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, col.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                cmd_img_barrier(dev, cb, ds.image, ds_aspect, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS, vk::AccessFlags::empty(), vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(col.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                let dsa = vk::RenderingAttachmentInfo::default().image_view(ds.view).image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca).depth_attachment(&dsa).stencil_attachment(&dsa));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                // Write stencil = 0x33 on left half
                dev.cmd_set_stencil_test_enable(cb, true);
                dev.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0x33);
                dev.cmd_set_stencil_op(
                    cb, vk::StencilFaceFlags::FRONT_AND_BACK,
                    vk::StencilOp::KEEP, vk::StencilOp::REPLACE, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS,
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_left));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                // Switch stencil op to EQUAL 0x33, draw cyan fullscreen -> only left becomes cyan!
                dev.cmd_set_stencil_op(
                    cb, vk::StencilFaceFlags::FRONT_AND_BACK,
                    vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::EQUAL,
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_full));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[0], 0, 2) || !near_u8(l[1], 255, 2) || !near_u8(l[2], 255, 2) {
                return Err(format!("eds stencil_op left expected cyan, got {l:?}"));
            }
            if !near_u8(r[0], 0, 2) || !near_u8(r[1], 0, 2) || !near_u8(r[2], 0, 2) {
                return Err(format!("eds stencil_op right expected black, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdSetStencilTestEnable + vkCmdSetStencilOp"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(ds);
        fix.destroy_image(col);
        res
    })())
}

fn test_eds_bind_vertex_buffers2_stride(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.extended_dynamic_state_enabled || !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 EDS + dynamic_rendering".into());
    }
    wd.beat("eds_vb2_stride", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let col = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let dyn_s = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
        ];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 0;
        cfg.dynamic_states = &dyn_s;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        // Buffer 1: tight 32-byte stride red triangle on left half
        let tight = make_tri_verts(-1.0, 0.0, true, [1.0, 0.0, 0.0, 1.0]);
        let vbo_tight = fix.ctx.create_buffer(
            std::mem::size_of_val(&tight) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        // Buffer 2: 64-byte padded stride (32B vertex + 32B poison padding) green triangle on right half!
        #[repr(C)]
        #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
        struct PaddedVtx {
            v: PosColVtx,
            pad: [f32; 8],
        }
        let grn_tris = make_tri_verts(0.0, 1.0, true, [0.0, 1.0, 0.0, 1.0]);
        let padded: [PaddedVtx; 3] = [
            PaddedVtx { v: grn_tris[0], pad: [999.0; 8] },
            PaddedVtx { v: grn_tris[1], pad: [999.0; 8] },
            PaddedVtx { v: grn_tris[2], pad: [999.0; 8] },
        ];
        let vbo_pad = fix.ctx.create_buffer(
            std::mem::size_of_val(&padded) as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo_tight, bytemuck::cast_slice(&tight))?;
            fix.ctx.write_buffer(&vbo_pad, bytemuck::cast_slice(&padded))?;
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, col.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(col.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                dev.cmd_bind_vertex_buffers2(
                    cb, 0, &[vbo_tight.buffer], &[0], Some(&[vbo_tight.size]), Some(&[32]),
                );
                dev.cmd_draw(cb, 3, 1, 0, 0);

                dev.cmd_bind_vertex_buffers2(
                    cb, 0, &[vbo_pad.buffer], &[0], Some(&[vbo_pad.size]), Some(&[64]),
                );
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&col, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 4, 26);
            let r = px_rgba(&data, w, 20, 26);
            if !near_u8(l[0], 255, 2) {
                return Err(format!("eds vb2 stride=32 left expected red, got {l:?}"));
            }
            if !near_u8(r[1], 255, 2) {
                return Err(format!("eds vb2 stride=64 right expected green, got {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdBindVertexBuffers2 dynamic stride 32B vs 64B"))
        })();

        fix.ctx.destroy_buffer(vbo_pad);
        fix.ctx.destroy_buffer(vbo_tight);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(col);
        res
    })())
}

// ===========================================================================
// 4. Bindless / Descriptor Indexing, Push Descriptor & Robustness2 (9 tests)
// ===========================================================================

fn build_bindless_ssbo_pipe(
    ctx: &VkContext,
    array_len: u32,
    b0_flags: vk::DescriptorBindingFlags,
    update_after_bind_layout: bool,
) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::Pipeline), String> {
    let dev = &ctx.device;
    let shader = ctx.create_shader_module(spirv::COMPUTE_BINDLESS_SSBO_SPV)?;
    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(array_len)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let bflags = [b0_flags, vk::DescriptorBindingFlags::empty()];
    let mut bflags_ci =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags);
    let mut dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
        .bindings(&bindings)
        .push_next(&mut bflags_ci);
    if update_after_bind_layout {
        dsl_ci = dsl_ci.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
    }
    let dsl = match unsafe { dev.create_descriptor_set_layout(&dsl_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { dev.destroy_shader_module(shader, None) };
            return Err(format!("bindless ssbo dsl: {e}"));
        }
    };
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let set_layouts = [dsl];
    let pl = match unsafe {
        dev.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&push_ranges),
            None,
        )
    } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                dev.destroy_descriptor_set_layout(dsl, None);
                dev.destroy_shader_module(shader, None);
            }
            return Err(format!("bindless ssbo pl: {e}"));
        }
    };
    let entry = CString::new("main").expect("valid cstr");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(&entry);
    let pipe_res = unsafe {
        dev.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl)],
            None,
        )
    };
    unsafe { dev.destroy_shader_module(shader, None) };
    match pipe_res {
        Ok(pipes) => Ok((dsl, pl, pipes[0])),
        Err((_, e)) => {
            unsafe {
                dev.destroy_pipeline_layout(pl, None);
                dev.destroy_descriptor_set_layout(dsl, None);
            }
            Err(format!("bindless ssbo pipeline: {e}"))
        }
    }
}

fn test_bindless_partially_bound_ssbo(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.descriptor_indexing
        || !fix.ctx.info.desc_partially_bound
        || !fix.ctx.info.runtime_descriptor_array
        || !fix.ctx.info.shader_ssbo_nonuniform
    {
        return CaseOutcome::Skip("requires descriptor_indexing + partially_bound + runtime_array + ssbo_nonuniform".into());
    }
    wd.beat("bindless_pb_ssbo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let (dsl, pl, pipe) = build_bindless_ssbo_pipe(
            &fix.ctx,
            128,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            false,
        )?;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(132)];
        let pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("pool: {e}"))?;

        let b3 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b17 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let b63 = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;

        let res = (|| {
            let d3: Vec<u32> = (0..count as u32).map(|i| i * 3 + 0x100).collect();
            let d17: Vec<u32> = (0..count as u32).map(|i| i * 7 + 0x55AA).collect();
            let d63: Vec<u32> = (0..count as u32).map(|i| i * 11 + 42).collect();
            fix.ctx.write_buffer_u32(&b3, &d3)?;
            fix.ctx.write_buffer_u32(&b17, &d17)?;
            fix.ctx.write_buffer_u32(&b63, &d63)?;

            let set = unsafe {
                dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[dsl]),
                )
            }
            .map_err(|e| format!("alloc set: {e}"))?[0];

            // ONLY populate sparse slots 3, 17, 63 out of 128!
            let bi3 = [vk::DescriptorBufferInfo::default().buffer(b3.buffer).range(bytes)];
            let bi17 = [vk::DescriptorBufferInfo::default().buffer(b17.buffer).range(bytes)];
            let bi63 = [vk::DescriptorBufferInfo::default().buffer(b63.buffer).range(bytes)];
            let bi_out = [vk::DescriptorBufferInfo::default().buffer(out.buffer).range(bytes)];
            let writes = [
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).dst_array_element(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi3),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).dst_array_element(17).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi17),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).dst_array_element(63).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi63),
                vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_out),
            ];
            unsafe { dev.update_descriptor_sets(&writes, &[]) };

            let pc: [u32; 4] = [3, 17, 63, count as u32];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
                dev.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(64), 1, 1);
            })?;

            let got = fix.ctx.read_buffer_u32(&out, count)?;
            for i in 0..count {
                let exp = (d3[i] ^ d17[i]).wrapping_add(d63[i]);
                if got[i] != exp {
                    return Err(format!("partially_bound SSBO mismatch at [{i}]: got 0x{:08X} exp 0x{exp:08X}", got[i]));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "PARTIALLY_BOUND 128-slot SSBO (slots 3,17,63)"))
        })();

        fix.ctx.destroy_buffer(out);
        fix.ctx.destroy_buffer(b63);
        fix.ctx.destroy_buffer(b17);
        fix.ctx.destroy_buffer(b3);
        unsafe {
            dev.destroy_descriptor_pool(pool, None);
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(pl, None);
            dev.destroy_descriptor_set_layout(dsl, None);
        }
        res
    })())
}

fn test_bindless_update_after_bind_ssbo(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.info.descriptor_indexing
        || !fix.ctx.info.desc_ssbo_update_after_bind
        || !fix.ctx.info.desc_partially_bound
        || !fix.ctx.info.runtime_descriptor_array
        || !fix.ctx.info.shader_ssbo_nonuniform
    {
        return CaseOutcome::Skip("requires descriptor_indexing + SSBO UPDATE_AFTER_BIND".into());
    }
    wd.beat("bindless_uab_ssbo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let (dsl, pl, pipe) = build_bindless_ssbo_pipe(
            &fix.ctx,
            32,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            true,
        )?;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(36)];
        let pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("uab pool: {e}"))?;

        let buf_old = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let buf_new = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let old_vals: Vec<u32> = vec![0x1111_1111; count];
            let new_vals: Vec<u32> = (0..count as u32).map(|i| 0xABCD_0000 + i).collect();
            fix.ctx.write_buffer_u32(&buf_old, &old_vals)?;
            fix.ctx.write_buffer_u32(&buf_new, &new_vals)?;

            let set = unsafe {
                dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[dsl]),
                )
            }
            .map_err(|e| format!("alloc set: {e}"))?[0];

            // 1. Bind buf_old to slot 10 BEFORE recording command buffer
            let bi_old = [vk::DescriptorBufferInfo::default().buffer(buf_old.buffer).range(bytes)];
            let bi_out = [vk::DescriptorBufferInfo::default().buffer(out.buffer).range(bytes)];
            unsafe {
                dev.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).dst_array_element(10).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_old),
                        vk::WriteDescriptorSet::default().dst_set(set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_out),
                    ],
                    &[],
                );
            }

            // 2. Record & END command buffer referencing slot 10
            let pc: [u32; 4] = [10, 10, 10, count as u32];
            unsafe {
                dev.begin_command_buffer(
                    cbs[0],
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ).map_err(|e| e.to_string())?;
                dev.cmd_bind_pipeline(cbs[0], vk::PipelineBindPoint::COMPUTE, pipe);
                dev.cmd_bind_descriptor_sets(cbs[0], vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
                dev.cmd_push_constants(cbs[0], pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cbs[0], (count as u32).div_ceil(64), 1, 1);
                dev.end_command_buffer(cbs[0]).map_err(|e| e.to_string())?;
            }

            // 3. UPDATE_AFTER_BIND: replace slot 10 with buf_new AFTER recording, BEFORE submit!
            let bi_new = [vk::DescriptorBufferInfo::default().buffer(buf_new.buffer).range(bytes)];
            unsafe {
                dev.update_descriptor_sets(
                    &[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).dst_array_element(10).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi_new)],
                    &[],
                );
                let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
                dev.queue_submit(fix.ctx.queue, &submit, fence).map_err(|e| format!("submit: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS).map_err(|e| format!("wait: {e}"))?;
            }

            let got = fix.ctx.read_buffer_u32(&out, count)?;
            // Shader computes (a ^ b) + c; with a=b=c=new_vals[i], (x ^ x) + x == x!
            for (i, &g) in got.iter().enumerate() {
                if g != new_vals[i] {
                    return Err(format!(
                        "UPDATE_AFTER_BIND SSBO stale at [{i}]: got 0x{g:08X} exp 0x{:08X}",
                        new_vals[i]
                    ));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "UPDATE_AFTER_BIND SSBO (record->update->submit)"))
        })();

        unsafe {
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_descriptor_pool(pool, None);
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(pl, None);
            dev.destroy_descriptor_set_layout(dsl, None);
        }
        fix.ctx.destroy_buffer(out);
        fix.ctx.destroy_buffer(buf_new);
        fix.ctx.destroy_buffer(buf_old);
        res
    })())
}

fn run_bindless_tex_array_case(
    fix: &VkFixture,
    wd: &WatchdogHandle,
    array_len: u32,
    slots: [u32; 4],
    populate_all: bool,
    update_slot0_after_bind: bool,
    label: &str,
) -> CaseOutcome {
    if !fix.ctx.dynamic_rendering_enabled
        || !fix.ctx.info.descriptor_indexing
        || !fix.ctx.info.desc_partially_bound
        || !fix.ctx.info.runtime_descriptor_array
        || !fix.ctx.info.shader_sampled_img_nonuniform
        || (update_slot0_after_bind && !fix.ctx.info.desc_sampled_img_update_after_bind)
        || fix.ctx.info.limits.max_per_stage_descriptor_sampled_images < array_len
    {
        return CaseOutcome::Skip(format!("device lacks bindless sampled texture array ({array_len}) features"));
    }
    wd.beat("bindless_tex", u64::from(array_len));
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;

        let mut tex_colors: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 0, 255],
        ];
        let mut imgs = Vec::new();
        for c in tex_colors {
            let img = fix.create_image(&ImageSpec::color_2d(
                vk::Format::R8G8B8A8_UNORM, 4, 4,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            ))?;
            fix.upload_image_2d(
                &img,
                &c.repeat(16),
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::AccessFlags::SHADER_READ,
            )?;
            imgs.push(img);
        }
        // Extra cyan image for UPDATE_AFTER_BIND replacement or dummy gray for full-256 population
        let extra_color = if update_slot0_after_bind {
            [0u8, 255, 255, 255]
        } else {
            [128u8, 128, 128, 255]
        };
        let extra_img = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 4, 4,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        fix.upload_image_2d(
            &extra_img,
            &extra_color.repeat(16),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
        )?;

        let sampler = unsafe { dev.create_sampler(&vk::SamplerCreateInfo::default(), None) }
            .map_err(|e| format!("sampler: {e}"))?;

        let mut bflags = vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        if update_slot0_after_bind {
            bflags |= vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        }
        let bflags_arr = [bflags];
        let mut bflags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&bflags_arr);
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(array_len)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let mut dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&dsl_b)
            .push_next(&mut bflags_ci);
        if update_slot0_after_bind {
            dsl_ci = dsl_ci.flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL);
        }
        let dsl = unsafe { dev.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| format!("bindless tex dsl: {e}"))?;

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(array_len)];
        let mut dp_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        if update_slot0_after_bind {
            dp_ci = dp_ci.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
        }
        let pool = unsafe { dev.create_descriptor_pool(&dp_ci, None) }
            .map_err(|e| format!("bindless tex pool: {e}"))?;

        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let set_layouts = [dsl];
        let mut cfg = ModernGfxPipeCfg::dynrender(
            spirv::FULLSCREEN_VERT_SPV,
            spirv::FRAG_BINDLESS_TEX_ARRAY_SPV,
            &fmts,
        );
        cfg.set_layouts = &set_layouts;
        cfg.push_const_size = 16;
        cfg.push_const_stages = vk::ShaderStageFlags::FRAGMENT;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;
        let cbs = fix.ctx.alloc_cmd_buffers(1)?;
        let fence = fix.ctx.create_fence(false)?;

        let res = (|| {
            let set = unsafe {
                dev.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[dsl]),
                )
            }
            .map_err(|e| format!("alloc set: {e}"))?[0];

            if populate_all {
                let mut infos = vec![
                    vk::DescriptorImageInfo::default()
                        .sampler(sampler)
                        .image_view(extra_img.view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                    array_len as usize
                ];
                for (qi, &slot) in slots.iter().enumerate() {
                    infos[slot as usize].image_view = imgs[qi].view;
                }
                let wr = [vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&infos)];
                unsafe { dev.update_descriptor_sets(&wr, &[]) };
            } else {
                let infos: Vec<vk::DescriptorImageInfo> = imgs
                    .iter()
                    .map(|img| {
                        vk::DescriptorImageInfo::default()
                            .sampler(sampler)
                            .image_view(img.view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    })
                    .collect();
                let writes: Vec<vk::WriteDescriptorSet> = slots
                    .iter()
                    .enumerate()
                    .map(|(qi, &slot)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .dst_array_element(slot)
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(std::slice::from_ref(&infos[qi]))
                    })
                    .collect();
                unsafe { dev.update_descriptor_sets(&writes, &[]) };
            }

            // Record command buffer
            unsafe {
                dev.begin_command_buffer(
                    cbs[0],
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                ).map_err(|e| e.to_string())?;
                cmd_img_barrier(dev, cbs[0], rt.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(rt.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                dev.cmd_begin_rendering(cbs[0], &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cbs[0], vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cbs[0], w, h);
                dev.cmd_bind_descriptor_sets(cbs[0], vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
                dev.cmd_push_constants(cbs[0], layout, vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&slots));
                dev.cmd_draw(cbs[0], 3, 1, 0, 0);
                dev.cmd_end_rendering(cbs[0]);
                dev.end_command_buffer(cbs[0]).map_err(|e| e.to_string())?;
            }

            if update_slot0_after_bind {
                let ii = [vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(extra_img.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                unsafe {
                    dev.update_descriptor_sets(
                        &[vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .dst_array_element(slots[0])
                            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                            .image_info(&ii)],
                        &[],
                    );
                }
                tex_colors[0] = extra_color;
            }

            unsafe {
                dev.queue_submit(fix.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)
                    .map_err(|e| format!("submit: {e}"))?;
                dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|e| format!("wait: {e}"))?;
            }

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let sample_pts = [(8, 8), (24, 8), (8, 24), (24, 24)];
            for (qi, &(x, y)) in sample_pts.iter().enumerate() {
                let p = px_rgba(&data, w, x, y);
                let exp = tex_colors[qi];
                for ch in 0..3 {
                    if !near_u8(p[ch], exp[ch], 2) {
                        return Err(format!(
                            "{label} quadrant {qi} (slot {}) got {p:?}, exp {exp:?}",
                            slots[qi]
                        ));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&data), label))
        })();

        unsafe {
            dev.destroy_fence(fence, None);
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_descriptor_pool(pool, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.destroy_image(extra_img);
        for img in imgs {
            fix.destroy_image(img);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_bindless_256_textures(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_bindless_tex_array_case(
        fix, wd, 256, [0, 85, 170, 255], true, false,
        "bindless 256-texture nonuniformEXT (slots 0,85,170,255)",
    )
}

fn test_bindless_partially_bound_textures(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_bindless_tex_array_case(
        fix, wd, 128, [5, 42, 99, 127], false, false,
        "PARTIALLY_BOUND 128-texture array (slots 5,42,99,127)",
    )
}

fn test_bindless_update_after_bind_textures(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    run_bindless_tex_array_case(
        fix, wd, 32, [7, 12, 19, 28], false, true,
        "UPDATE_AFTER_BIND texture array (slot 7 red->cyan)",
    )
}

fn test_push_descriptor_gfx_ubo(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(pd) = &fix.ctx.push_descriptor_fn else {
        return CaseOutcome::Skip("VK_KHR_push_descriptor not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("push_desc_ubo", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let ubo_a = fix.ctx.create_buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER, fix.host_coherent_flags())?;
        let ubo_b = fix.ctx.create_buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER, fix.host_coherent_flags())?;
        let dsl_b = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&dsl_b),
                None,
            )
        }
        .map_err(|e| format!("push dsl: {e}"))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let set_layouts = [dsl];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_PC_RECT_SPV, spirv::FRAG_UBO_COLOR_SPV, &fmts);
        cfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            // FRAG_UBO_COLOR_SPV multiplies vec4 color * vec4 scale (32B total)
            let col_a: [f32; 8] = [1.0, 0.25, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
            let col_b: [f32; 8] = [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
            fix.ctx.write_buffer(&ubo_a, bytemuck::cast_slice(&col_a))?;
            fix.ctx.write_buffer(&ubo_b, bytemuck::cast_slice(&col_b))?;
            let pc_l: [f32; 12] = [-1.0, -1.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            let pc_r: [f32; 12] = [0.0, -1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, rt.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(rt.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);

                let bi_a = [vk::DescriptorBufferInfo::default().buffer(ubo_a.buffer).range(32)];
                pd.cmd_push_descriptor_set(
                    cb, vk::PipelineBindPoint::GRAPHICS, layout, 0,
                    &[vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&bi_a)],
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_l));
                dev.cmd_draw(cb, 6, 1, 0, 0);

                let bi_b = [vk::DescriptorBufferInfo::default().buffer(ubo_b.buffer).range(32)];
                pd.cmd_push_descriptor_set(
                    cb, vk::PipelineBindPoint::GRAPHICS, layout, 0,
                    &[vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&bi_b)],
                );
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc_r));
                dev.cmd_draw(cb, 6, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[0], 255, 2) || !near_u8(l[1], 64, 3) || !near_u8(l[2], 0, 2) {
                return Err(format!("push_descriptor UBO left bad: {l:?}"));
            }
            if !near_u8(r[0], 0, 2) || !near_u8(r[1], 128, 3) || !near_u8(r[2], 255, 2) {
                return Err(format!("push_descriptor UBO right bad: {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdPushDescriptorSetKHR graphics UBO swap"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_descriptor_set_layout(dsl, None);
        }
        fix.ctx.destroy_buffer(ubo_b);
        fix.ctx.destroy_buffer(ubo_a);
        fix.destroy_image(rt);
        res
    })())
}

fn test_push_descriptor_gfx_sampled_img(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(pd) = &fix.ctx.push_descriptor_fn else {
        return CaseOutcome::Skip("VK_KHR_push_descriptor not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("push_desc_img", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let tex_a = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 4, 4,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        ))?;
        let tex_b = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 4, 4,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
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
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&dsl_b),
                None,
            )
        }
        .map_err(|e| format!("push img dsl: {e}"))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let set_layouts = [dsl];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::FULLSCREEN_VERT_SPV, spirv::FRAG_SAMPLE_TEX_SPV, &fmts);
        cfg.set_layouts = &set_layouts;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let res = (|| {
            fix.upload_image_2d(&tex_a, &[200u8, 40, 20, 255].repeat(16), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ)?;
            fix.upload_image_2d(&tex_b, &[20u8, 220, 180, 255].repeat(16), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::FRAGMENT_SHADER, vk::AccessFlags::SHADER_READ)?;

            let pc = [0.0f32; 12];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, rt.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(rt.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, bytemuck::cast_slice(&pc));

                // Left scissor -> tex_a
                dev.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 16, height: 32 } }]);
                let iia = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(tex_a.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                pd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&iia)]);
                dev.cmd_draw(cb, 3, 1, 0, 0);

                // Right scissor -> tex_b
                dev.cmd_set_scissor(cb, 0, &[vk::Rect2D { offset: vk::Offset2D { x: 16, y: 0 }, extent: vk::Extent2D { width: 16, height: 32 } }]);
                let iib = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(tex_b.view).image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
                pd.cmd_push_descriptor_set(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&iib)]);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                dev.cmd_end_rendering(cb);
            })?;

            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let l = px_rgba(&data, w, 6, 16);
            let r = px_rgba(&data, w, 24, 16);
            if !near_u8(l[0], 200, 2) || !near_u8(l[1], 40, 2) || !near_u8(l[2], 20, 2) {
                return Err(format!("push_descriptor sampled img left bad: {l:?}"));
            }
            if !near_u8(r[0], 20, 2) || !near_u8(r[1], 220, 2) || !near_u8(r[2], 180, 2) {
                return Err(format!("push_descriptor sampled img right bad: {r:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "vkCmdPushDescriptorSetKHR sampled image swap"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
            dev.destroy_descriptor_set_layout(dsl, None);
            dev.destroy_sampler(sampler, None);
        }
        fix.destroy_image(tex_b);
        fix.destroy_image(tex_a);
        fix.destroy_image(rt);
        res
    })())
}

fn test_push_descriptor_compute_ssbo(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(pd) = &fix.ctx.push_descriptor_fn else {
        return CaseOutcome::Skip("VK_KHR_push_descriptor not supported".into());
    };
    wd.beat("push_desc_comp", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let in_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;

        let dsl_b = [
            vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                    .bindings(&dsl_b),
                None,
            )
        }
        .map_err(|e| format!("push comp dsl: {e}"))?;
        let push_r = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(16)];
        let pl = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&push_r),
                None,
            )
        }
        .map_err(|e| format!("push comp pl: {e}"))?;
        let shader = fix.ctx.create_shader_module(spirv::COMPUTE_AFFINE_SPV)?;
        let entry = CString::new("main").expect("valid cstr");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(&entry);
        let pipe = match unsafe {
            dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl)], None)
        } {
            Ok(p) => {
                unsafe { dev.destroy_shader_module(shader, None) };
                p[0]
            }
            Err((_, e)) => {
                unsafe {
                    dev.destroy_shader_module(shader, None);
                    dev.destroy_pipeline_layout(pl, None);
                    dev.destroy_descriptor_set_layout(dsl, None);
                }
                fix.ctx.destroy_buffer(out_b);
                fix.ctx.destroy_buffer(in_b);
                return Err(format!("push comp pipe: {e}"));
            }
        };

        let res = (|| {
            let mut src = vec![0u32; count];
            fill_prng_u32(&mut src, 0x9988_7766);
            fix.ctx.write_buffer_u32(&in_b, &src)?;
            let pc: [u32; 4] = [count as u32, 11, 23, 0];

            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                let bi0 = [vk::DescriptorBufferInfo::default().buffer(in_b.buffer).range(bytes)];
                let bi1 = [vk::DescriptorBufferInfo::default().buffer(out_b.buffer).range(bytes)];
                pd.cmd_push_descriptor_set(
                    cb, vk::PipelineBindPoint::COMPUTE, pl, 0,
                    &[
                        vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi0),
                        vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi1),
                    ],
                );
                dev.cmd_push_constants(cb, pl, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
            })?;

            let got = fix.ctx.read_buffer_u32(&out_b, count)?;
            for (i, (&s, &g)) in src.iter().zip(got.iter()).enumerate() {
                let exp = s.wrapping_mul(11).wrapping_add(23);
                if g != exp {
                    return Err(format!("push_descriptor compute mismatch at [{i}]: got 0x{g:08X} exp 0x{exp:08X}"));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "vkCmdPushDescriptorSetKHR compute SSBO"))
        })();

        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(pl, None);
            dev.destroy_descriptor_set_layout(dsl, None);
        }
        fix.ctx.destroy_buffer(out_b);
        fix.ctx.destroy_buffer(in_b);
        res
    })())
}

fn test_robustness2_null_descriptor(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    if !fix.ctx.robustness2_null_descriptor_enabled {
        return CaseOutcome::Skip("VK_EXT_robustness2 nullDescriptor not supported".into());
    }
    wd.beat("robust2_null_desc", 0);
    finish(fix, (|| {
        let count = 256usize;
        let bytes = (count * 4) as u64;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let pipe = build_compute_pipeline(
            &fix.ctx,
            spirv::COMPUTE_ROBUST_NULL_DESC_SPV,
            &[
                (0, vk::DescriptorType::STORAGE_BUFFER),
                (1, vk::DescriptorType::STORAGE_BUFFER),
            ],
            8,
            None,
            vk::PipelineCache::null(),
        )?;
        let set = fix.alloc_desc_set(pipe.desc_layout)?;

        let res = (|| {
            fix.ctx.write_buffer_u32(&out_b, &vec![0xDEAD_DEAD; count])?;
            let bi_null = [vk::DescriptorBufferInfo::default()
                .buffer(vk::Buffer::null())
                .offset(0)
                .range(vk::WHOLE_SIZE)];
            let bi_out = [vk::DescriptorBufferInfo::default()
                .buffer(out_b.buffer)
                .offset(0)
                .range(bytes)];
            unsafe {
                fix.ctx.device.update_descriptor_sets(
                    &[
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bi_null),
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(&bi_out),
                    ],
                    &[],
                );
            }
            let magic = 0x5A5A_1234u32;
            let pc: [u32; 2] = [count as u32, magic];
            fix.run_oneshot(|dev, cb| unsafe {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
                dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipe_layout, 0, &[set], &[]);
                dev.cmd_push_constants(cb, pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                dev.cmd_dispatch(cb, (count as u32).div_ceil(64), 1, 1);
            })?;
            let got = fix.ctx.read_buffer_u32(&out_b, count)?;
            for (i, &g) in got.iter().enumerate() {
                if g != magic {
                    return Err(format!(
                        "robustness2 nullDescriptor read non-zero at [{i}]: got 0x{g:08X} exp 0x{magic:08X}"
                    ));
                }
            }
            Ok(fix.metrics_crc(crc32_u32(&got), "VK_EXT_robustness2 nullDescriptor returns 0"))
        })();

        fix.free_desc_set(set);
        pipe.destroy(&fix.ctx.device);
        fix.ctx.destroy_buffer(out_b);
        res
    })())
}

// ===========================================================================
// 5. Transform Feedback (4 tests)
// ===========================================================================

unsafe fn xfb_bind_buffers(
    xfb: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    first_binding: u32,
    buffers: &[vk::Buffer],
    offsets: &[vk::DeviceSize],
    sizes: &[vk::DeviceSize],
) {
    // SAFETY: Caller is inside an active command buffer recording with valid slices of equal len.
    unsafe {
        (xfb.fp().cmd_bind_transform_feedback_buffers_ext)(
            cb,
            first_binding,
            buffers.len() as u32,
            buffers.as_ptr(),
            offsets.as_ptr(),
            if sizes.is_empty() {
                std::ptr::null()
            } else {
                sizes.as_ptr()
            },
        );
    }
}

unsafe fn xfb_begin(
    xfb: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    first_counter: u32,
    counter_buffers: &[vk::Buffer],
    counter_offsets: &[vk::DeviceSize],
) {
    // SAFETY: Caller is inside an active render pass with valid counter slices (or empty).
    unsafe {
        (xfb.fp().cmd_begin_transform_feedback_ext)(
            cb,
            first_counter,
            counter_buffers.len() as u32,
            if counter_buffers.is_empty() {
                std::ptr::null()
            } else {
                counter_buffers.as_ptr()
            },
            if counter_offsets.is_empty() {
                std::ptr::null()
            } else {
                counter_offsets.as_ptr()
            },
        );
    }
}

unsafe fn xfb_end(
    xfb: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    first_counter: u32,
    counter_buffers: &[vk::Buffer],
    counter_offsets: &[vk::DeviceSize],
) {
    // SAFETY: Caller matches an active `xfb_begin` inside the same render pass.
    unsafe {
        (xfb.fp().cmd_end_transform_feedback_ext)(
            cb,
            first_counter,
            counter_buffers.len() as u32,
            if counter_buffers.is_empty() {
                std::ptr::null()
            } else {
                counter_buffers.as_ptr()
            },
            if counter_offsets.is_empty() {
                std::ptr::null()
            } else {
                counter_offsets.as_ptr()
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn xfb_draw_indirect_byte_count(
    xfb: &ash::ext::transform_feedback::Device,
    cb: vk::CommandBuffer,
    instance_count: u32,
    first_instance: u32,
    counter_buffer: vk::Buffer,
    counter_buffer_offset: vk::DeviceSize,
    counter_offset: u32,
    vertex_stride: u32,
) {
    // SAFETY: Caller is inside an active render pass with a valid counter buffer.
    unsafe {
        (xfb.fp().cmd_draw_indirect_byte_count_ext)(
            cb,
            instance_count,
            first_instance,
            counter_buffer,
            counter_buffer_offset,
            counter_offset,
            vertex_stride,
        );
    }
}

fn test_xfb_capture_vertices(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(xfb) = &fix.ctx.transform_feedback_fn else {
        return CaseOutcome::Skip("VK_EXT_transform_feedback not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("xfb_capture", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (vbinds, vattrs) = pos_col_input_desc();
        let dummy = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_XFB_SINGLE_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.frag_spv = None;
        cfg.rasterizer_discard = true;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 16;
        cfg.push_const_stages = vk::ShaderStageFlags::VERTEX;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let in_verts = [
            PosColVtx { pos: [-0.5, -0.5, 0.2, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.5, -0.5, 0.2, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [0.0, 0.5, 0.2, 1.0], col: [0.0, 0.0, 1.0, 1.0] },
        ];
        let vbytes = std::mem::size_of_val(&in_verts) as u64;
        let vbo = fix.ctx.create_buffer(vbytes, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let xfb_buf = fix.ctx.create_buffer(
            vbytes,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT | vk::BufferUsageFlags::TRANSFER_SRC,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&in_verts))?;
            fix.ctx.write_buffer(&xfb_buf, &vec![0u8; vbytes as usize])?;
            let pc: [f32; 4] = [2.0, 0.5, 0.25, -0.1]; // scale=(2.0, 0.5), bias=(0.25, -0.1)

            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, dummy.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(dummy.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::DONT_CARE)];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, 8, 8);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::cast_slice(&pc));
                xfb_bind_buffers(xfb, cb, 0, &[xfb_buf.buffer], &[0], &[vbytes]);
                xfb_begin(xfb, cb, 0, &[], &[]);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                xfb_end(xfb, cb, 0, &[], &[]);
                dev.cmd_end_rendering(cb);
                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT, vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT, vk::AccessFlags::HOST_READ,
                );
            })?;

            let raw = fix.ctx.read_buffer(&xfb_buf, vbytes as usize)?;
            let captured: &[PosColVtx] = bytemuck::cast_slice(&raw);
            for (i, (src, got)) in in_verts.iter().zip(captured.iter()).enumerate() {
                let ex = src.pos[0] * pc[0] + pc[2];
                let ey = src.pos[1] * pc[1] + pc[3];
                if (got.pos[0] - ex).abs() > 1e-4 || (got.pos[1] - ey).abs() > 1e-4 || (got.pos[2] - src.pos[2]).abs() > 1e-4 {
                    return Err(format!("xfb vtx[{i}] pos got {:?}, exp ({ex}, {ey}, {})", got.pos, src.pos[2]));
                }
                for ch in 0..4 {
                    if (got.col[ch] - src.col[ch]).abs() > 1e-4 {
                        return Err(format!("xfb vtx[{i}] col got {:?}, exp {:?}", got.col, src.col));
                    }
                }
            }
            Ok(fix.metrics_crc(crc32(&raw), "VK_EXT_transform_feedback capture 3 vertices"))
        })();

        fix.ctx.destroy_buffer(xfb_buf);
        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dummy);
        res
    })())
}

fn test_xfb_multiple_buffers(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(xfb) = &fix.ctx.transform_feedback_fn else {
        return CaseOutcome::Skip("VK_EXT_transform_feedback not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("xfb_dual_buf", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (vbinds, vattrs) = pos_col_input_desc();
        let dummy = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_XFB_DUAL_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.frag_spv = None;
        cfg.rasterizer_discard = true;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 16;
        cfg.push_const_stages = vk::ShaderStageFlags::VERTEX;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let in_verts = [
            PosColVtx { pos: [-0.25, 0.25, 0.1, 1.0], col: [1.0, 0.5, 0.8, 1.0] },
            PosColVtx { pos: [0.75, -0.5, 0.3, 1.0], col: [0.4, 0.9, 0.4, 1.0] },
            PosColVtx { pos: [0.0, 0.75, 0.6, 1.0], col: [0.8, 0.2, 1.0, 1.0] },
        ];
        let vbo = fix.ctx.create_buffer(std::mem::size_of_val(&in_verts) as u64, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let out_bytes = (3 * 16) as u64;
        let xfb_pos = fix.ctx.create_buffer(out_bytes, vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT, fix.host_coherent_flags())?;
        let xfb_col = fix.ctx.create_buffer(out_bytes, vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&in_verts))?;
            let pc: [f32; 4] = [1.5, -1.0, 0.1, 0.2];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, dummy.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(dummy.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::DONT_CARE)];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } }).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, 8, 8);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::cast_slice(&pc));
                xfb_bind_buffers(
                    xfb, cb, 0, &[xfb_pos.buffer, xfb_col.buffer], &[0, 0], &[out_bytes, out_bytes],
                );
                xfb_begin(xfb, cb, 0, &[], &[]);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                xfb_end(xfb, cb, 0, &[], &[]);
                dev.cmd_end_rendering(cb);
                cmd_mem_barrier(dev, cb, vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT, vk::PipelineStageFlags::HOST, vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT, vk::AccessFlags::HOST_READ);
            })?;

            let raw_p = fix.ctx.read_buffer(&xfb_pos, out_bytes as usize)?;
            let raw_c = fix.ctx.read_buffer(&xfb_col, out_bytes as usize)?;
            let got_p: &[[f32; 4]] = bytemuck::cast_slice(&raw_p);
            let got_c: &[[f32; 4]] = bytemuck::cast_slice(&raw_c);
            for (i, src) in in_verts.iter().enumerate() {
                let ex = src.pos[0] * pc[0] + pc[2];
                let ey = src.pos[1] * pc[1] + pc[3];
                if (got_p[i][0] - ex).abs() > 1e-4 || (got_p[i][1] - ey).abs() > 1e-4 {
                    return Err(format!("xfb dual pos[{i}] got {:?} exp ({ex},{ey})", got_p[i]));
                }
                let er = src.col[0] * 0.5;
                let eg = src.col[1];
                let eb = src.col[2] * 0.25;
                if (got_c[i][0] - er).abs() > 1e-4 || (got_c[i][1] - eg).abs() > 1e-4 || (got_c[i][2] - eb).abs() > 1e-4 {
                    return Err(format!("xfb dual col[{i}] got {:?} exp ({er},{eg},{eb})", got_c[i]));
                }
            }
            Ok(fix.metrics_crc(crc32(&raw_p) ^ crc32(&raw_c), "VK_EXT_transform_feedback dual output buffers"))
        })();

        fix.ctx.destroy_buffer(xfb_col);
        fix.ctx.destroy_buffer(xfb_pos);
        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dummy);
        res
    })())
}

fn test_xfb_counter_draw_indirect_byte_count(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(xfb) = &fix.ctx.transform_feedback_fn else {
        return CaseOutcome::Skip("VK_EXT_transform_feedback not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("xfb_indirect_byte_cnt", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (w, h) = (32u32, 32u32);
        let rt = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, w, h,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ))?;
        let (vbinds, vattrs) = pos_col_input_desc();
        let fmts = [vk::Format::R8G8B8A8_UNORM];

        // Pass 1 pipeline: XFB capture (scale 2x so [-0.5..0.5] quad expands to [-1..1] fullscreen!)
        let mut cfg_xfb = ModernGfxPipeCfg::dynrender(spirv::VERT_XFB_SINGLE_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg_xfb.frag_spv = None;
        cfg_xfb.rasterizer_discard = true;
        cfg_xfb.vertex_bindings = &vbinds;
        cfg_xfb.vertex_attrs = &vattrs;
        cfg_xfb.push_const_size = 16;
        cfg_xfb.push_const_stages = vk::ShaderStageFlags::VERTEX;
        let (layout_xfb, pipe_xfb) = build_modern_gfx_pipeline(&fix.ctx, &cfg_xfb)?;

        // Pass 2 pipeline: Rasterize captured XFB buffer via vkCmdDrawIndirectByteCountEXT!
        let mut cfg_draw = ModernGfxPipeCfg::dynrender(spirv::VERT_POS_COLOR_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg_draw.vertex_bindings = &vbinds;
        cfg_draw.vertex_attrs = &vattrs;
        cfg_draw.push_const_size = 0;
        let (layout_draw, pipe_draw) = build_modern_gfx_pipeline(&fix.ctx, &cfg_draw)?;

        let c = [0.0f32, 1.0, 0.5, 1.0];
        let in_verts = [
            PosColVtx { pos: [-0.5, -0.5, 0.0, 1.0], col: c },
            PosColVtx { pos: [0.5, -0.5, 0.0, 1.0], col: c },
            PosColVtx { pos: [-0.5, 0.5, 0.0, 1.0], col: c },
            PosColVtx { pos: [0.5, -0.5, 0.0, 1.0], col: c },
            PosColVtx { pos: [0.5, 0.5, 0.0, 1.0], col: c },
            PosColVtx { pos: [-0.5, 0.5, 0.0, 1.0], col: c },
        ];
        let vbytes = std::mem::size_of_val(&in_verts) as u64; // 6 * 32 = 192 bytes
        let vbo = fix.ctx.create_buffer(vbytes, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let xfb_buf = fix.ctx.create_buffer(
            vbytes,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT | vk::BufferUsageFlags::VERTEX_BUFFER,
            fix.host_coherent_flags(),
        )?;
        let counter_buf = fix.ctx.create_buffer(
            16,
            vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            fix.host_coherent_flags(),
        )?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&in_verts))?;
            fix.ctx.write_buffer_u32(&counter_buf, &[0, 0, 0, 0])?;
            let pc_scale: [f32; 4] = [2.0, 2.0, 0.0, 0.0];

            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, rt.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: w, height: h } };

                // Pass 1: XFB capture + write byte count into counter_buf
                let ca1 = [vk::RenderingAttachmentInfo::default().image_view(rt.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca1));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_xfb);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout_xfb, vk::ShaderStageFlags::VERTEX, 0, bytemuck::cast_slice(&pc_scale));
                xfb_bind_buffers(xfb, cb, 0, &[xfb_buf.buffer], &[0], &[vbytes]);
                xfb_begin(xfb, cb, 0, &[], &[]);
                dev.cmd_draw(cb, 6, 1, 0, 0);
                xfb_end(xfb, cb, 0, &[counter_buf.buffer], &[0]);
                dev.cmd_end_rendering(cb);

                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                    vk::PipelineStageFlags::VERTEX_INPUT | vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT,
                    vk::AccessFlags::VERTEX_ATTRIBUTE_READ | vk::AccessFlags::INDIRECT_COMMAND_READ,
                );

                // Pass 2: Draw directly from xfb_buf using counter_buf byte count!
                let ca2 = [vk::RenderingAttachmentInfo::default().image_view(rt.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca2));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe_draw);
                cmd_set_full_vp_scissor(dev, cb, w, h);
                dev.cmd_bind_vertex_buffers(cb, 0, &[xfb_buf.buffer], &[0]);
                xfb_draw_indirect_byte_count(xfb, cb, 1, 0, counter_buf.buffer, 0, 0, 32);
                dev.cmd_end_rendering(cb);
            })?;

            let cnt = fix.ctx.read_buffer_u32(&counter_buf, 1)?[0];
            if cnt != 192 {
                return Err(format!("xfb counter expected 192 bytes (6*32), got {cnt}"));
            }
            let data = fix.readback_image_2d(&rt, vk::ImageAspectFlags::COLOR, 4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
            let center = px_rgba(&data, w, 16, 16);
            if !near_u8(center[0], 0, 2) || !near_u8(center[1], 255, 2) || !near_u8(center[2], 128, 3) {
                return Err(format!("xfb DrawIndirectByteCount pixel expected (0,255,128), got {center:?}"));
            }
            Ok(fix.metrics_crc(crc32(&data), "xfb counter (192B) + vkCmdDrawIndirectByteCountEXT"))
        })();

        fix.ctx.destroy_buffer(counter_buf);
        fix.ctx.destroy_buffer(xfb_buf);
        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe_draw, None);
            dev.destroy_pipeline_layout(layout_draw, None);
            dev.destroy_pipeline(pipe_xfb, None);
            dev.destroy_pipeline_layout(layout_xfb, None);
        }
        fix.destroy_image(rt);
        res
    })())
}

fn test_xfb_pause_resume(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    let Some(xfb) = &fix.ctx.transform_feedback_fn else {
        return CaseOutcome::Skip("VK_EXT_transform_feedback not supported".into());
    };
    if !fix.ctx.dynamic_rendering_enabled {
        return CaseOutcome::Skip("requires Vulkan 1.3 dynamic_rendering".into());
    }
    wd.beat("xfb_pause_resume", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let (vbinds, vattrs) = pos_col_input_desc();
        let dummy = fix.create_image(&ImageSpec::color_2d(
            vk::Format::R8G8B8A8_UNORM, 8, 8, vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ))?;
        let fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut cfg = ModernGfxPipeCfg::dynrender(spirv::VERT_XFB_SINGLE_SPV, spirv::FRAG_VTX_COLOR_SPV, &fmts);
        cfg.frag_spv = None;
        cfg.rasterizer_discard = true;
        cfg.vertex_bindings = &vbinds;
        cfg.vertex_attrs = &vattrs;
        cfg.push_const_size = 16;
        cfg.push_const_stages = vk::ShaderStageFlags::VERTEX;
        let (layout, pipe) = build_modern_gfx_pipeline(&fix.ctx, &cfg)?;

        let in_verts = [
            // Batch 1 (verts 0..3)
            PosColVtx { pos: [0.1, 0.2, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.3, 0.4, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            PosColVtx { pos: [0.5, 0.6, 0.0, 1.0], col: [1.0, 0.0, 0.0, 1.0] },
            // Batch 2 (verts 3..6)
            PosColVtx { pos: [-0.1, -0.2, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-0.3, -0.4, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
            PosColVtx { pos: [-0.5, -0.6, 0.0, 1.0], col: [0.0, 1.0, 0.0, 1.0] },
        ];
        let vbytes = std::mem::size_of_val(&in_verts) as u64; // 6 * 32 = 192B
        let vbo = fix.ctx.create_buffer(vbytes, vk::BufferUsageFlags::VERTEX_BUFFER, fix.host_coherent_flags())?;
        let xfb_buf = fix.ctx.create_buffer(vbytes, vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT, fix.host_coherent_flags())?;
        let cnt_buf = fix.ctx.create_buffer(16, vk::BufferUsageFlags::TRANSFORM_FEEDBACK_COUNTER_BUFFER_EXT, fix.host_coherent_flags())?;

        let res = (|| {
            fix.ctx.write_buffer(&vbo, bytemuck::cast_slice(&in_verts))?;
            let pc: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
            fix.run_oneshot(|dev, cb| unsafe {
                cmd_img_barrier(dev, cb, dummy.image, vk::ImageAspectFlags::COLOR, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::empty(), vk::AccessFlags::COLOR_ATTACHMENT_WRITE, 0, 1, 0, 1);
                let ca = [vk::RenderingAttachmentInfo::default().image_view(dummy.view).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::DONT_CARE)];
                let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } };

                // Pass 1: capture 3 verts, pause into cnt_buf (96B)
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, 8, 8);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::cast_slice(&pc));
                xfb_bind_buffers(xfb, cb, 0, &[xfb_buf.buffer], &[0], &[vbytes]);
                xfb_begin(xfb, cb, 0, &[], &[]);
                dev.cmd_draw(cb, 3, 1, 0, 0);
                xfb_end(xfb, cb, 0, &[cnt_buf.buffer], &[0]);
                dev.cmd_end_rendering(cb);

                cmd_mem_barrier(
                    dev, cb,
                    vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT, vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
                    vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT | vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT,
                    vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_READ_EXT | vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT,
                );

                // Pass 2: resume from cnt_buf, capture next 3 verts -> total 192B!
                dev.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&ca));
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipe);
                cmd_set_full_vp_scissor(dev, cb, 8, 8);
                dev.cmd_bind_vertex_buffers(cb, 0, &[vbo.buffer], &[0]);
                dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::cast_slice(&pc));
                xfb_bind_buffers(xfb, cb, 0, &[xfb_buf.buffer], &[0], &[vbytes]);
                xfb_begin(xfb, cb, 0, &[cnt_buf.buffer], &[0]);
                dev.cmd_draw(cb, 3, 1, 3, 0);
                xfb_end(xfb, cb, 0, &[cnt_buf.buffer], &[0]);
                dev.cmd_end_rendering(cb);

                cmd_mem_barrier(dev, cb, vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT, vk::PipelineStageFlags::HOST, vk::AccessFlags::TRANSFORM_FEEDBACK_WRITE_EXT | vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT, vk::AccessFlags::HOST_READ);
            })?;

            let cnt = fix.ctx.read_buffer_u32(&cnt_buf, 1)?[0];
            if cnt != 192 {
                return Err(format!("xfb pause/resume counter expected 192, got {cnt}"));
            }
            let raw = fix.ctx.read_buffer(&xfb_buf, vbytes as usize)?;
            let got: &[PosColVtx] = bytemuck::cast_slice(&raw);
            for (i, (src, g)) in in_verts.iter().zip(got.iter()).enumerate() {
                if (g.pos[0] - src.pos[0]).abs() > 1e-4 || (g.col[0] - src.col[0]).abs() > 1e-4 || (g.col[1] - src.col[1]).abs() > 1e-4 {
                    return Err(format!("xfb pause/resume vtx[{i}] mismatch: got {:?} exp {:?}", g.pos, src.pos));
                }
            }
            Ok(fix.metrics_crc(crc32(&raw), "VK_EXT_transform_feedback pause+resume counter 192B"))
        })();

        fix.ctx.destroy_buffer(cnt_buf);
        fix.ctx.destroy_buffer(xfb_buf);
        fix.ctx.destroy_buffer(vbo);
        unsafe {
            dev.destroy_pipeline(pipe, None);
            dev.destroy_pipeline_layout(layout, None);
        }
        fix.destroy_image(dummy);
        res
    })())
}

// ===========================================================================
// 6. HostShadow rapid map/unmap + submit interleaving (2 tests)
// ===========================================================================

fn test_hostshadow_rapid_map_unmap_64x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("hostshadow_64x", 0);
    finish(fix, (|| {
        let count = 1024usize;
        let bytes = (count * 4) as u64;
        let in_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let out_b = fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?;
        let set = fix.alloc_desc_set(fix.affine_pipe.desc_layout)?;

        let res = (|| {
            fix.update_desc_ssbos(set, &[(0, in_b.buffer, bytes), (1, out_b.buffer, bytes)]);
            let mut acc_crc = 0u32;
            let mut src = vec![0u32; count];
            for cycle in 0..64u32 {
                if cycle % 16 == 0 {
                    wd.beat("hostshadow_64x", u64::from(cycle));
                }
                let mul = (cycle % 7) + 3;
                let add = cycle * 19 + 5;
                for (i, slot) in src.iter_mut().enumerate() {
                    *slot = (i as u32).wrapping_mul(0x9E37_79B9) ^ (cycle << 16);
                }
                // Explicit map -> write -> unmap every single cycle!
                fix.ctx.write_buffer_u32(&in_b, &src)?;
                let pc: [u32; 4] = [count as u32, mul, add, 0];
                fix.run_oneshot(|dev, cb| unsafe {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[set], &[]);
                    dev.cmd_push_constants(cb, fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_dispatch(cb, (count as u32).div_ceil(256), 1, 1);
                    cmd_mem_barrier(dev, cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ);
                })?;
                // Explicit map -> read -> unmap every single cycle!
                let got = fix.ctx.read_buffer_u32(&out_b, count)?;
                acc_crc ^= crc32_u32(&got);
                for (i, (&s, &g)) in src.iter().zip(got.iter()).enumerate() {
                    let exp = s.wrapping_mul(mul).wrapping_add(add);
                    if g != exp {
                        return Err(format!(
                            "HostShadow rapid map/unmap cycle {cycle} idx {i}: got 0x{g:08X} exp 0x{exp:08X}"
                        ));
                    }
                }
            }
            Ok(fix.metrics_crc(acc_crc, "HostShadow 64x rapid map/unmap + submit cycles"))
        })();

        fix.free_desc_set(set);
        fix.ctx.destroy_buffer(out_b);
        fix.ctx.destroy_buffer(in_b);
        res
    })())
}

fn test_hostshadow_interleaved_ring_64x(fix: &VkFixture, wd: &WatchdogHandle) -> CaseOutcome {
    wd.beat("hostshadow_ring_64x", 0);
    finish(fix, (|| {
        let dev = &fix.ctx.device;
        let ring_n = 4usize;
        let count = 512usize;
        let bytes = (count * 4) as u64;

        let mut in_bufs = Vec::with_capacity(ring_n);
        let mut out_bufs = Vec::with_capacity(ring_n);
        let mut sets = Vec::with_capacity(ring_n);
        let mut fences = Vec::with_capacity(ring_n);
        for _ in 0..ring_n {
            in_bufs.push(fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?);
            out_bufs.push(fix.ctx.create_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, fix.host_coherent_flags())?);
            sets.push(fix.alloc_desc_set(fix.affine_pipe.desc_layout)?);
            fences.push(fix.ctx.create_fence(true)?);
        }
        let cbs = fix.ctx.alloc_cmd_buffers(ring_n as u32)?;

        let res = (|| {
            for r in 0..ring_n {
                fix.update_desc_ssbos(sets[r], &[(0, in_bufs[r].buffer, bytes), (1, out_bufs[r].buffer, bytes)]);
            }
            let mut pending: [Option<(u32, u32, u32)>; 4] = [None; 4];
            let mut acc_crc = 0u32;
            let mut src = vec![0u32; count];

            let verify_slot = |slot: usize, (cyc, mul, add): (u32, u32, u32), acc: &mut u32| -> Result<(), String> {
                let got = fix.ctx.read_buffer_u32(&out_bufs[slot], count)?;
                *acc ^= crc32_u32(&got);
                for (i, &g) in got.iter().enumerate() {
                    let s = ((i as u32) ^ (cyc * 0x10101)).wrapping_add(cyc);
                    let exp = s.wrapping_mul(mul).wrapping_add(add);
                    if g != exp {
                        return Err(format!("HostShadow ring slot {slot} cyc {cyc} idx {i}: got 0x{g:08X} exp 0x{exp:08X}"));
                    }
                }
                Ok(())
            };

            for cyc in 0..64u32 {
                let slot = (cyc as usize) % ring_n;
                unsafe {
                    dev.wait_for_fences(&[fences[slot]], true, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("wait slot {slot}: {e}"))?;
                }
                if let Some(prev) = pending[slot].take() {
                    verify_slot(slot, prev, &mut acc_crc)?;
                }
                let mul = (cyc % 5) + 3;
                let add = cyc * 13 + 7;
                for (i, v) in src.iter_mut().enumerate() {
                    *v = ((i as u32) ^ (cyc * 0x10101)).wrapping_add(cyc);
                }
                fix.ctx.write_buffer_u32(&in_bufs[slot], &src)?;
                let pc: [u32; 4] = [count as u32, mul, add, 0];
                unsafe {
                    dev.reset_fences(&[fences[slot]]).map_err(|e| e.to_string())?;
                    dev.reset_command_buffer(cbs[slot], vk::CommandBufferResetFlags::empty()).map_err(|e| e.to_string())?;
                    dev.begin_command_buffer(cbs[slot], &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
                    dev.cmd_bind_pipeline(cbs[slot], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipeline);
                    dev.cmd_bind_descriptor_sets(cbs[slot], vk::PipelineBindPoint::COMPUTE, fix.affine_pipe.pipe_layout, 0, &[sets[slot]], &[]);
                    dev.cmd_push_constants(cbs[slot], fix.affine_pipe.pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&pc));
                    dev.cmd_dispatch(cbs[slot], (count as u32).div_ceil(256), 1, 1);
                    cmd_mem_barrier(dev, cbs[slot], vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::HOST_READ);
                    dev.end_command_buffer(cbs[slot]).map_err(|e| e.to_string())?;
                    let cb_arr = [cbs[slot]];
                    dev.queue_submit(fix.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cb_arr)], fences[slot])
                        .map_err(|e| format!("submit ring {cyc}: {e}"))?;
                }
                pending[slot] = Some((cyc, mul, add));
            }
            // Drain remaining in-flight slots
            for slot in 0..ring_n {
                unsafe {
                    dev.wait_for_fences(&[fences[slot]], true, FENCE_TIMEOUT_NS)
                        .map_err(|e| format!("drain slot {slot}: {e}"))?;
                }
                if let Some(prev) = pending[slot].take() {
                    verify_slot(slot, prev, &mut acc_crc)?;
                }
            }
            Ok(fix.metrics_crc(acc_crc, "HostShadow 4-slot interleaved ring 64 cycles"))
        })();

        unsafe {
            let _ = dev.device_wait_idle();
            dev.free_command_buffers(fix.ctx.cmd_pool, &cbs);
            for f in fences {
                dev.destroy_fence(f, None);
            }
        }
        for s in sets {
            fix.free_desc_set(s);
        }
        for b in out_bufs {
            fix.ctx.destroy_buffer(b);
        }
        for b in in_bufs {
            fix.ctx.destroy_buffer(b);
        }
        res
    })())
}
