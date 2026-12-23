//! Live Vulkan 1.3 graphics render-pass, triangle draw, and `ReadbackShm` golden-pixel benchmark.

use super::shaders::{frag_solid_green_spirv, vert_centered_triangle_spirv};
use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_graphics_readback_bench(
    dev: &mut VmVkDevice,
    status: StatusBlockRef<'_>,
    seq: &mut u64,
    heap_ptr: *mut u8,
    gfx_slab_offset: u64,
    gfx_w: u32,
    gfx_h: u32,
    frame_bytes: u64,
    gfx_frames: usize,
) -> Result<(Vec<u64>, f64), String> {
    let qf = dev.primary_queue_family();
    // --- 6. Real Vulkan 1.3 Graphics Render-Pass + Triangle Draw + ReadbackShm Golden-Pixel Bench ---
    let rb_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 2);
    let rb_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 2);
    let mut w = BinWriter::new();
    RegisterShmMemoryReq {
        memory_handle: rb_mem_h,
        super_slab_id: 0,
        slab_offset: gfx_slab_offset,
        size: frame_bytes,
    }
    .encode(&mut w);
    *seq += 1;
    dev.dispatch_packet(
        op::OP_VK_REGISTER_SHM_MEMORY,
        FLAG_SYNC_REPLY,
        *seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: rb_buf_h,
        flags: 0,
        size: frame_bytes,
        usage: VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        usage2: 0,
        sharing_mode: 0,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w);
    *seq += 1;
    dev.dispatch_packet(
        op::OP_VK_CREATE_BUFFER,
        FLAG_SYNC_REPLY,
        *seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let mut w = BinWriter::new();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: rb_buf_h,
            memory_handle: rb_mem_h,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode bind readback buf: {e}"))?;
    *seq += 1;
    dev.dispatch_packet(
        op::OP_VK_BIND_BUFFER_MEMORY2,
        FLAG_SYNC_REPLY,
        *seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );

    let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
    let sc_img_h = HeliosHandle::pack(HandleType::Image, 1, 1, 0);
    let mut w = BinWriter::new();
    WsiCreateSwapchainReq {
        swapchain_handle: sc_h,
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![sc_img_h],
        width: gfx_w,
        height: gfx_h,
        vk_format: VK_FORMAT_R8G8B8A8_UNORM,
        image_usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        present_mode_vk: VK_PRESENT_MODE_FIFO_KHR,
        helios_present_mode: PresentMode::ReadbackShm,
        view_formats: Vec::new(),
        allow_direct_export: false,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode WsiCreateSwapchainReq: {e}"))?;
    *seq += 1;
    let sc_out = dev.dispatch_packet(
        op::OP_WSI_CREATE_SWAPCHAIN,
        FLAG_SYNC_REPLY,
        *seq,
        0,
        &w.into_vec(),
        None,
        Some(status),
    );
    let sc_resp = WsiCreateSwapchainResp::decode(&mut BinReader::new(
        &sc_out
            .reply
            .ok_or_else(|| "missing swapchain reply".to_string())?
            .1,
    ))
    .map_err(|e| format!("decode WsiCreateSwapchainResp: {e}"))?;
    if sc_resp.vk_result != 0 {
        return Err(format!("WsiCreateSwapchain failed: {}", sc_resp.vk_result));
    }

    let view_h = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateImageViewReq {
        view_handle: view_h,
        flags: 0,
        image_handle: sc_img_h,
        view_type: VK_IMAGE_VIEW_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        components: [0, 0, 0, 0],
        aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        ..Default::default()
    }
    .encode(&mut w);
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_IMAGE_VIEW,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreateImageView failed".into());
    }

    let rp_h = HeliosHandle::pack(HandleType::RenderPass, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateRenderPassReq {
        render_pass_handle: rp_h,
        flags: 0,
        attachments: vec![AttachmentDescriptionDesc {
            flags: 0,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            samples: VK_SAMPLE_COUNT_1_BIT,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            final_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        }],
        subpasses: vec![SubpassDescriptionDesc {
            flags: 0,
            pipeline_bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS as i32,
            view_mask: 0,
            input_attachments: vec![],
            color_attachments: vec![AttachmentReferenceDesc {
                attachment: 0,
                layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
            }],
            resolve_attachments: vec![],
            depth_stencil_attachment: None,
            preserve_attachments: vec![],
            depth_resolve_mode: 0,
            stencil_resolve_mode: 0,
            depth_stencil_resolve_attachment: None,
            fsr_attachment: None,
            shading_rate_attachment_texel_size: [0, 0],
        }],
        dependencies: vec![],
        correlated_view_masks: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateRenderPassReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_RENDER_PASS2,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreateRenderPass2 failed".into());
    }

    let fb_h = HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateFramebufferReq {
        framebuffer_handle: fb_h,
        flags: 0,
        render_pass: rp_h,
        attachments: vec![view_h],
        width: gfx_w,
        height: gfx_h,
        layers: 1,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateFramebufferReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_FRAMEBUFFER,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreateFramebuffer failed".into());
    }

    let vs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 1);
    let fs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 2);
    for (sh_h, bytes) in [
        (vs_h, vert_centered_triangle_spirv()),
        (fs_h, frag_solid_green_spirv()),
    ] {
        let mut w = BinWriter::new();
        CreateShaderModuleReq {
            shader_handle: sh_h,
            blake3_hash: blake3_hash(&bytes),
            spirv_bytes: bytes,
        }
        .encode(&mut w)
        .map_err(|e| format!("encode gfx shader: {e}"))?;
        *seq += 1;
        if dev
            .dispatch_packet(
                op::OP_VK_CREATE_SHADER_MODULE,
                FLAG_SYNC_REPLY,
                *seq,
                0,
                &w.into_vec(),
                None,
                Some(status),
            )
            .reply
            .as_ref()
            .map(|r| r.0)
            != Some(0)
        {
            return Err("CreateShaderModule (graphics) failed".into());
        }
    }

    let gfx_pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 2);
    let mut w = BinWriter::new();
    CreatePipelineLayoutReq {
        layout_handle: gfx_pl_h,
        flags: 0,
        set_layouts: vec![],
        push_constant_ranges: vec![],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode gfx pipeline layout: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_PIPELINE_LAYOUT,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreatePipelineLayout (graphics) failed".into());
    }

    let gfx_pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 2);
    let mut w = BinWriter::new();
    CreateGraphicsPipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![GraphicsPipelineDesc {
            pipeline_handle: gfx_pipe_h,
            flags: 0,
            stages: vec![
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: VK_SHADER_STAGE_VERTEX_BIT,
                    module: vs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                    required_subgroup_size: 0,
                },
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: VK_SHADER_STAGE_FRAGMENT_BIT,
                    module: fs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                    required_subgroup_size: 0,
                },
            ],
            vertex_bindings: vec![],
            vertex_attributes: vec![],
            topology: VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            primitive_restart_enable: false,
            patch_control_points: 0,
            viewports: vec![],
            viewport_count: 1,
            scissors: vec![],
            scissor_count: 1,
            depth_clamp_enable: false,
            rasterizer_discard_enable: false,
            polygon_mode: VK_POLYGON_MODE_FILL,
            cull_mode: VK_CULL_MODE_NONE,
            front_face: VK_FRONT_FACE_COUNTER_CLOCKWISE,
            depth_bias_enable: false,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
            rasterization_samples: VK_SAMPLE_COUNT_1_BIT,
            sample_shading_enable: false,
            min_sample_shading: 0.0,
            sample_mask: vec![],
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: VK_COMPARE_OP_ALWAYS,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            front_stencil: Default::default(),
            back_stencil: Default::default(),
            min_depth_bounds: 0.0,
            max_depth_bounds: 1.0,
            logic_op_enable: false,
            logic_op: 0,
            color_blend_attachments: vec![PipelineColorBlendAttachmentDesc {
                blend_enable: false,
                src_color_blend_factor: VK_BLEND_FACTOR_ONE,
                dst_color_blend_factor: VK_BLEND_FACTOR_ZERO,
                color_blend_op: VK_BLEND_OP_ADD,
                src_alpha_blend_factor: VK_BLEND_FACTOR_ONE,
                dst_alpha_blend_factor: VK_BLEND_FACTOR_ZERO,
                alpha_blend_op: VK_BLEND_OP_ADD,
                color_write_mask: VK_COLOR_COMPONENT_RGBA_BITS,
            }],
            blend_constants: [0.0; 4],
            dynamic_states: vec![VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR],
            layout: gfx_pl_h,
            render_pass: rp_h,
            subpass: 0,
            rendering_view_mask: 0,
            rendering_color_formats: vec![],
            rendering_depth_format: 0,
            rendering_stencil_format: 0,
            ..Default::default()
        }],
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateGraphicsPipelinesReq: {e}"))?;
    *seq += 1;
    if dev
        .dispatch_packet(
            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &w.into_vec(),
            None,
            Some(status),
        )
        .reply
        .as_ref()
        .map(|r| r.0)
        != Some(0)
    {
        return Err("CreateGraphicsPipelines failed".into());
    }

    let mut cw = CmdStreamWriter::new(0);
    cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rec| {
        rec.write_pod(&CmdBeginRenderPassHeader {
            render_pass: rp_h,
            framebuffer: fb_h,
            render_area: CmdRect2DPod {
                x: 0,
                y: 0,
                width: gfx_w,
                height: gfx_h,
            },
            contents: VK_SUBPASS_CONTENTS_INLINE,
            _pad: 0,
        });
        rec.write_pod_slice(&[CmdClearValuePod::color_f32(1.0, 0.0, 0.0, 1.0)]);
    });
    cw.push_pod(
        cmd_op::BIND_PIPELINE,
        0,
        &CmdBindPipelineArgs {
            pipeline: gfx_pipe_h,
            bind_point: VK_PIPELINE_BIND_POINT_GRAPHICS,
            _pad: 0,
        },
    );
    cw.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdViewportPod {
            x: 0.0,
            y: 0.0,
            width: gfx_w as f32,
            height: gfx_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
    });
    cw.push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdRect2DPod {
            x: 0,
            y: 0,
            width: gfx_w,
            height: gfx_h,
        }]);
    });
    cw.push_pod(
        cmd_op::DRAW,
        0,
        &CmdDrawArgs {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        },
    );
    cw.push_raw_record(cmd_op::END_RENDER_PASS2, 0, &[]);
    let gfx_hcmd = cw.finish().to_vec();

    // SAFETY: `gfx_slab_offset + frame_bytes <= heap_len` verified above.
    let gfx_frame_ptr = unsafe { heap_ptr.add(gfx_slab_offset as usize) };
    let mut gfx_samples = Vec::with_capacity(gfx_frames);
    let gfx_warmup = 4usize;

    let t_gfx_total = Instant::now();
    for frame in 0..(gfx_warmup + gfx_frames) {
        let t0 = Instant::now();

        let mut sw = BinWriter::new();
        QueueSubmit2Req {
            queue_family_index: qf,
            queue_index: 0,
            fence_handle: HeliosHandle::NULL,
            fence_signal_epoch: 0,
            wait_semaphores: vec![],
            signal_semaphores: vec![],
            cmd_streams: vec![gfx_hcmd.clone()],
        }
        .encode(&mut sw)
        .map_err(|e| format!("encode gfx submit: {e}"))?;
        *seq += 1;
        if dev
            .dispatch_packet(
                op::OP_VK_QUEUE_SUBMIT2,
                0,
                *seq,
                0,
                &sw.into_vec(),
                None,
                Some(status),
            )
            .async_event
            .is_some()
        {
            return Err("graphics QueueSubmit2 emitted async error".into());
        }

        let mut pw = BinWriter::new();
        WsiPresentReq {
            swapchain_handle: sc_h,
            queue_family_index: qf,
            queue_index: 0,
            image_index: 0,
            mode: PresentMode::ReadbackShm,
            flags: 0,
            present_id: (frame + 1) as u64,
            guest_submit_ns: 0,
            readback_buffer_handle: rb_buf_h,
            wait_semaphores: vec![],
        }
        .encode(&mut pw)
        .map_err(|e| format!("encode WsiPresentReq: {e}"))?;
        *seq += 1;
        let pres_out = dev.dispatch_packet(
            op::OP_WSI_PRESENT,
            FLAG_SYNC_REPLY,
            *seq,
            0,
            &pw.into_vec(),
            None,
            Some(status),
        );
        let pres_resp = WsiPresentResp::decode(&mut BinReader::new(
            &pres_out
                .reply
                .ok_or_else(|| "missing WsiPresent reply".to_string())?
                .1,
        ))
        .map_err(|e| format!("decode WsiPresentResp: {e}"))?;
        if pres_resp.vk_result != 0 {
            return Err(format!("WsiPresent failed: {}", pres_resp.vk_result));
        }

        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `ReadbackShm` present completed; pixels `(0,0)` & `(32,24)` are inside 64x64 frame.
        let corner = unsafe { read_coherent_rgba(gfx_frame_ptr, gfx_w, 0, 0) };
        let center = unsafe { read_coherent_rgba(gfx_frame_ptr, gfx_w, 32, 24) };
        let dt_ns = t0.elapsed().as_nanos() as u64;

        if corner != [255, 0, 0, 255] || center != [0, 255, 0, 255] {
            return Err(format!(
                "Graphics golden-pixel mismatch on frame {frame}: corner={corner:?} (exp RED), center={center:?} (exp GREEN)"
            ));
        }
        if frame >= gfx_warmup {
            gfx_samples.push(dt_ns);
        }
    }
    let gfx_elapsed_s = t_gfx_total.elapsed().as_secs_f64().max(1e-9);
    let gfx_fps = ((gfx_warmup + gfx_frames) as f64) / gfx_elapsed_s;

    Ok((gfx_samples, gfx_fps))
}
