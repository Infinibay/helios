use super::*;

fn vert_centered_triangle_spirv() -> Vec<u8> {
    #[inline]
    fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + words.len());
        out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
        out.extend_from_slice(words);
        out
    }
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 38, 0];
    w.extend(inst(17, &[1])); // OpCapability Shader
    w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
                                 // OpEntryPoint Vertex(0) %27 "main" %7 %10
    w.extend(inst(15, &[0, 27, 0x6E69_616D, 0, 7, 10]));
    // OpDecorate %5 Block(2)
    w.extend(inst(71, &[5, 2]));
    // OpMemberDecorate %5 0 BuiltIn(11) Position(0)
    w.extend(inst(72, &[5, 0, 11, 0]));
    // OpDecorate %10 BuiltIn(11) VertexIndex(42)
    w.extend(inst(71, &[10, 11, 42]));

    w.extend(inst(19, &[1])); // %1 = void
    w.extend(inst(33, &[2, 1])); // %2 = func() -> void
    w.extend(inst(22, &[3, 32])); // %3 = f32
    w.extend(inst(23, &[4, 3, 4])); // %4 = v4f32
    w.extend(inst(30, &[5, 4])); // %5 = struct { v4f32 } (gl_PerVertex)
    w.extend(inst(32, &[6, 3, 5])); // %6 = Output ptr %5
    w.extend(inst(59, &[6, 7, 3])); // %7 = gl_PerVertex
    w.extend(inst(21, &[8, 32, 1])); // %8 = i32
    w.extend(inst(32, &[9, 1, 8])); // %9 = Input ptr %8
    w.extend(inst(59, &[9, 10, 1])); // %10 = gl_VertexIndex
    w.extend(inst(21, &[11, 32, 0])); // %11 = u32
    w.extend(inst(43, &[11, 12, 3])); // %12 = 3u
    w.extend(inst(23, &[13, 3, 2])); // %13 = v2f32
    w.extend(inst(28, &[14, 13, 12])); // %14 = v2f32[3]
    w.extend(inst(32, &[15, 7, 14])); // %15 = Function ptr v2f32[3]
    w.extend(inst(32, &[16, 7, 13])); // %16 = Function ptr v2f32
    w.extend(inst(32, &[17, 3, 4])); // %17 = Output ptr v4f32
    w.extend(inst(43, &[8, 18, 0])); // %18 = 0i
    w.extend(inst(43, &[3, 19, (-0.5f32).to_bits()])); // %19 = -0.5f
    w.extend(inst(43, &[3, 20, 0.5f32.to_bits()])); // %20 = 0.5f
    w.extend(inst(43, &[3, 21, 0.0f32.to_bits()])); // %21 = 0.0f
    w.extend(inst(43, &[3, 22, 1.0f32.to_bits()])); // %22 = 1.0f
    w.extend(inst(44, &[13, 23, 19, 19])); // %23 = (-0.5, -0.5)
    w.extend(inst(44, &[13, 24, 20, 19])); // %24 = (0.5, -0.5)
    w.extend(inst(44, &[13, 25, 21, 20])); // %25 = (0.0, 0.5)
    w.extend(inst(44, &[14, 26, 23, 24, 25])); // %26 = [v0, v1, v2]

    w.extend(inst(54, &[1, 27, 0, 2])); // %27 = OpFunction
    w.extend(inst(248, &[28])); // %28 = OpLabel
    w.extend(inst(59, &[15, 29, 7])); // %29 = OpVariable Function v2f32[3]
    w.extend(inst(62, &[29, 26])); // OpStore %29 %26
    w.extend(inst(61, &[8, 30, 10])); // %30 = OpLoad i32 %10
    w.extend(inst(65, &[16, 31, 29, 30])); // %31 = &arr[idx]
    w.extend(inst(61, &[13, 32, 31])); // %32 = arr[idx]
    w.extend(inst(81, &[3, 33, 32, 0])); // %33 = pos.x
    w.extend(inst(81, &[3, 34, 32, 1])); // %34 = pos.y
    w.extend(inst(80, &[4, 35, 33, 34, 21, 22])); // %35 = vec4(x, y, 0.0, 1.0)
    w.extend(inst(65, &[17, 36, 7, 18])); // %36 = &gl_PerVertex.gl_Position
    w.extend(inst(62, &[36, 35])); // OpStore gl_Position %35
    w.extend(inst(253, &[])); // OpReturn
    w.extend(inst(56, &[])); // OpFunctionEnd

    let mut bytes = Vec::with_capacity(w.len() * 4);
    for word in w {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Minimal valid SPIR-V 1.0 fragment shader writing solid green `(0.0, 1.0, 0.0, 1.0)` to `location=0`.
fn frag_solid_green_spirv() -> Vec<u8> {
    #[inline]
    fn inst(opcode: u16, words: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + words.len());
        out.push((((1 + words.len()) as u32) << 16) | (opcode as u32));
        out.extend_from_slice(words);
        out
    }
    let mut w: Vec<u32> = vec![0x0723_0203, 0x0001_0000, 0, 13, 0];
    w.extend(inst(17, &[1])); // OpCapability Shader
    w.extend(inst(14, &[0, 1])); // OpMemoryModel Logical GLSL450
    w.extend(inst(15, &[4, 10, 0x6E69_616D, 0, 6])); // OpEntryPoint Fragment(4) %10 "main" %6
    w.extend(inst(16, &[10, 7])); // OpExecutionMode %10 OriginUpperLeft(7)
    w.extend(inst(71, &[6, 30, 0])); // OpDecorate %6 Location(30) 0

    w.extend(inst(19, &[1])); // %1 = void
    w.extend(inst(33, &[2, 1])); // %2 = func() -> void
    w.extend(inst(22, &[3, 32])); // %3 = f32
    w.extend(inst(23, &[4, 3, 4])); // %4 = v4f32
    w.extend(inst(32, &[5, 3, 4])); // %5 = Output ptr v4f32
    w.extend(inst(59, &[5, 6, 3])); // %6 = out_color
    w.extend(inst(43, &[3, 7, 0.0f32.to_bits()])); // %7 = 0.0
    w.extend(inst(43, &[3, 8, 1.0f32.to_bits()])); // %8 = 1.0
    w.extend(inst(44, &[4, 9, 7, 8, 7, 8])); // %9 = vec4(0, 1, 0, 1)

    w.extend(inst(54, &[1, 10, 0, 2])); // %10 = OpFunction
    w.extend(inst(248, &[11])); // %11 = OpLabel
    w.extend(inst(62, &[6, 9])); // OpStore %6 %9
    w.extend(inst(253, &[])); // OpReturn
    w.extend(inst(56, &[])); // OpFunctionEnd

    let mut bytes = Vec::with_capacity(w.len() * 4);
    for word in w {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[test]
fn live_gpu_graphics_render_pass_triangle_golden_pixels_readback_shm() {
    let vk_inst = Arc::new(HostVulkanInstance::new().expect("Vulkan host"));
    let gpu = vk_inst.select_gpu(0);
    let shm_size = 64 * 1024 * 1024u64;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-gfx-triangle", shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_anonymous(shm_size).unwrap();

    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
    let (heap_ptr, heap_off, heap_len) = shm_host.coherent_heap_raw().expect("non-empty heap");

    let vram_ledger = Arc::new(HeliosVramLedger::new(gpu.device_local_vram_bytes));
    vram_ledger.register_vm("gfx-tri", 2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024);
    let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
    scheduler.register_vm("gfx-tri", 1);
    let spirv_cas = Arc::new(SpirvCas::new(16 * 1024 * 1024));
    let pipeline_cas = Arc::new(PipelineCas::new(
        &partition_for_caps(gpu),
        None,
        16 * 1024 * 1024,
    ));

    let mut dev = VmVkDevice::new(
        "gfx-tri",
        1,
        Arc::clone(&vk_inst),
        0,
        SandboxMode::ProcessPerVm,
        false,
        false,
        Arc::clone(&vram_ledger),
        Arc::clone(&scheduler),
        Arc::clone(&spirv_cas),
        Arc::clone(&pipeline_cas),
        PresentIpcClient::connect_optional(None),
        Some((region.clone(), heap_off, heap_len as u64)),
    )
    .expect("VmVkDevice creation");
    assert!(dev.coherent_shm_active());

    let (width, height) = (64u32, 64u32);
    let frame_bytes = (width * height * 4) as u64; // 16 KiB

    // 1. Bind COHERENT_SHM readback buffer for ReadbackShm golden pixel verification.
    let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let rb_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 0);
    let mut w = BinWriter::new();
    RegisterShmMemoryReq {
        memory_handle: mem_h,
        super_slab_id: 0,
        slab_offset: 0,
        size: frame_bytes,
    }
    .encode(&mut w);
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_REGISTER_SHM_MEMORY,
            FLAG_SYNC_REPLY,
            1,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );
    let mut w = BinWriter::new();
    CreateBufferReq {
        buffer_handle: rb_buf_h,
        flags: 0,
        size: frame_bytes,
        usage: vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
        usage2: 0,
        sharing_mode: 0,
        queue_family_indices: Vec::new(),
    }
    .encode(&mut w);
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_BUFFER,
            FLAG_SYNC_REPLY,
            2,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );
    let mut w = BinWriter::new();
    BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: rb_buf_h,
            memory_handle: mem_h,
            memory_offset: 0,
        }],
    }
    .encode(&mut w)
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_BIND_BUFFER_MEMORY2,
            FLAG_SYNC_REPLY,
            3,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    // 2. Create 64x64 swapchain + ImageView + RenderPass2 + Framebuffer.
    let sc_h = HeliosHandle::pack(HandleType::Swapchain, 1, 1, 0);
    let img_h = HeliosHandle::pack(HandleType::Image, 1, 1, 0);
    let mut w = BinWriter::new();
    WsiCreateSwapchainReq {
        swapchain_handle: sc_h,
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![img_h],
        width,
        height,
        vk_format: vk::Format::R8G8B8A8_UNORM.as_raw(),
        image_usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
        present_mode_vk: vk::PresentModeKHR::FIFO.as_raw(),
        helios_present_mode: PresentMode::ReadbackShm,
        view_formats: Vec::new(),
        allow_direct_export: false,
    }
    .encode(&mut w)
    .unwrap();
    let sc_out = dev.dispatch_packet(
        op::OP_WSI_CREATE_SWAPCHAIN,
        FLAG_SYNC_REPLY,
        4,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );
    assert_eq!(sc_out.reply.unwrap().0, 0);

    let view_h = HeliosHandle::pack(HandleType::ImageView, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateImageViewReq {
        view_handle: view_h,
        flags: 0,
        image_handle: img_h,
        view_type: vk::ImageViewType::TYPE_2D.as_raw(),
        format: vk::Format::R8G8B8A8_UNORM.as_raw(),
        components: [0, 0, 0, 0],
        aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        ..Default::default()
    }
    .encode(&mut w);
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_IMAGE_VIEW,
            FLAG_SYNC_REPLY,
            5,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    let rp_h = HeliosHandle::pack(HandleType::RenderPass, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateRenderPassReq {
        render_pass_handle: rp_h,
        flags: 0,
        attachments: vec![AttachmentDescriptionDesc {
            flags: 0,
            format: vk::Format::R8G8B8A8_UNORM.as_raw(),
            samples: vk::SampleCountFlags::TYPE_1.as_raw(),
            load_op: vk::AttachmentLoadOp::CLEAR.as_raw(),
            store_op: vk::AttachmentStoreOp::STORE.as_raw(),
            stencil_load_op: vk::AttachmentLoadOp::DONT_CARE.as_raw(),
            stencil_store_op: vk::AttachmentStoreOp::DONT_CARE.as_raw(),
            initial_layout: vk::ImageLayout::UNDEFINED.as_raw(),
            final_layout: vk::ImageLayout::PRESENT_SRC_KHR.as_raw(),
        }],
        subpasses: vec![SubpassDescriptionDesc {
            flags: 0,
            pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw(),
            view_mask: 0,
            input_attachments: vec![],
            color_attachments: vec![AttachmentReferenceDesc {
                attachment: 0,
                layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw(),
                aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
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
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_RENDER_PASS2,
            FLAG_SYNC_REPLY,
            6,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    let fb_h = HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateFramebufferReq {
        framebuffer_handle: fb_h,
        flags: 0,
        render_pass: rp_h,
        attachments: vec![view_h],
        width,
        height,
        layers: 1,
    }
    .encode(&mut w)
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_FRAMEBUFFER,
            FLAG_SYNC_REPLY,
            7,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    // 3. Upload vertex + fragment shaders and build Graphics Pipeline via real RPCs.
    let vs_bytes = vert_centered_triangle_spirv();
    let fs_bytes = frag_solid_green_spirv();
    let vs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 0);
    let fs_h = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 1);
    for (seq, h, bytes) in [(8u64, vs_h, vs_bytes), (9u64, fs_h, fs_bytes)] {
        let mut w = BinWriter::new();
        CreateShaderModuleReq {
            shader_handle: h,
            blake3_hash: blake3_hash(&bytes),
            spirv_bytes: bytes,
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_SHADER_MODULE,
                FLAG_SYNC_REPLY,
                seq,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block())
            )
            .reply
            .unwrap()
            .0,
            0
        );
    }

    let pl_h = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 0);
    let mut w = BinWriter::new();
    CreatePipelineLayoutReq {
        layout_handle: pl_h,
        flags: 0,
        set_layouts: vec![],
        push_constant_ranges: vec![],
    }
    .encode(&mut w)
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_PIPELINE_LAYOUT,
            FLAG_SYNC_REPLY,
            10,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    let pipe_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 0);
    let base_pipe_desc = GraphicsPipelineDesc {
            pipeline_handle: pipe_h,
            flags: 0,
            stages: vec![
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: vk::ShaderStageFlags::VERTEX.as_raw(),
                    module: vs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                    required_subgroup_size: 0,
                },
                PipelineShaderStageDesc {
                    flags: 0,
                    stage: vk::ShaderStageFlags::FRAGMENT.as_raw(),
                    module: fs_h,
                    entry_name: "main".to_owned(),
                    spec_map_entries: vec![],
                    spec_data: vec![],
                    required_subgroup_size: 0,
                },
            ],
            vertex_bindings: vec![],
            vertex_attributes: vec![],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
            primitive_restart_enable: false,
            patch_control_points: 0,
            viewports: vec![],
            scissors: vec![],
            viewport_count: 1,
            scissor_count: 1,
            depth_clamp_enable: false,
            rasterizer_discard_enable: false,
            polygon_mode: vk::PolygonMode::FILL.as_raw(),
            cull_mode: vk::CullModeFlags::NONE.as_raw(),
            front_face: vk::FrontFace::COUNTER_CLOCKWISE.as_raw(),
            depth_bias_enable: false,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
            line_width: 1.0,
            rasterization_samples: vk::SampleCountFlags::TYPE_1.as_raw(),
            sample_shading_enable: false,
            min_sample_shading: 0.0,
            sample_mask: vec![],
            alpha_to_coverage_enable: false,
            alpha_to_one_enable: false,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::ALWAYS.as_raw(),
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
                src_color_blend_factor: vk::BlendFactor::ONE.as_raw(),
                dst_color_blend_factor: vk::BlendFactor::ZERO.as_raw(),
                color_blend_op: vk::BlendOp::ADD.as_raw(),
                src_alpha_blend_factor: vk::BlendFactor::ONE.as_raw(),
                dst_alpha_blend_factor: vk::BlendFactor::ZERO.as_raw(),
                alpha_blend_op: vk::BlendOp::ADD.as_raw(),
                color_write_mask: vk::ColorComponentFlags::RGBA.as_raw(),
            }],
            blend_constants: [0.0; 4],
            dynamic_states: vec![
                vk::DynamicState::VIEWPORT.as_raw(),
                vk::DynamicState::SCISSOR.as_raw(),
            ],
            layout: pl_h,
            render_pass: rp_h,
            subpass: 0,
            rendering_view_mask: 0,
            rendering_color_formats: vec![],
            rendering_depth_format: 0,
            rendering_stencil_format: 0,
            ..Default::default()
        };
    let mut w = BinWriter::new();
    CreateGraphicsPipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![base_pipe_desc.clone()],
    }
    .encode(&mut w)
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_CREATE_GRAPHICS_PIPELINES,
            FLAG_SYNC_REPLY,
            11,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    // 4. Record HCMD render pass: clear RED (1,0,0,1), draw GREEN triangle, submit, present via ReadbackShm!
    let mut cw = CmdStreamWriter::new(0);
    cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rec| {
        rec.write_pod(&CmdBeginRenderPassHeader {
            render_pass: rp_h,
            framebuffer: fb_h,
            render_area: CmdRect2DPod {
                x: 0,
                y: 0,
                width,
                height,
            },
            contents: vk::SubpassContents::INLINE.as_raw(),
            _pad: 0,
        });
        rec.write_pod_slice(&[CmdClearValuePod::color_f32(1.0, 0.0, 0.0, 1.0)]);
    });
    cw.push_pod(
        cmd_op::BIND_PIPELINE,
        0,
        &CmdBindPipelineArgs {
            pipeline: pipe_h,
            bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw() as u32,
            _pad: 0,
        },
    );
    cw.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdViewportPod {
            x: 0.0,
            y: 0.0,
            width: width as f32,
            height: height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
    });
    cw.push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, 0, |rec| {
        rec.write_pod_slice(&[CmdRect2DPod {
            x: 0,
            y: 0,
            width,
            height,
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
    let hcmd = cw.finish().to_vec();

    let mut w = BinWriter::new();
    QueueSubmit2Req {
        queue_family_index: dev.primary_queue_family(),
        queue_index: 0,
        fence_handle: HeliosHandle::NULL,
        fence_signal_epoch: 0,
        wait_semaphores: vec![],
        signal_semaphores: vec![],
        cmd_streams: vec![hcmd],
    }
    .encode(&mut w)
    .unwrap();
    assert_eq!(
        dev.dispatch_packet(
            op::OP_VK_QUEUE_SUBMIT2,
            FLAG_SYNC_REPLY,
            12,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block())
        )
        .reply
        .unwrap()
        .0,
        0
    );

    let mut w = BinWriter::new();
    WsiPresentReq {
        swapchain_handle: sc_h,
        queue_family_index: dev.primary_queue_family(),
        queue_index: 0,
        image_index: 0,
        mode: PresentMode::ReadbackShm,
        flags: 0,
        present_id: 1,
        guest_submit_ns: 0,
        readback_buffer_handle: rb_buf_h,
        wait_semaphores: vec![],
    }
    .encode(&mut w)
    .unwrap();
    let pres_out = dev.dispatch_packet(
        op::OP_WSI_PRESENT,
        FLAG_SYNC_REPLY,
        13,
        0,
        &w.into_vec(),
        None,
        Some(region.status_block()),
    );
    let pres_resp =
        WsiPresentResp::decode(&mut BinReader::new(&pres_out.reply.unwrap().1)).unwrap();
    assert_eq!(pres_resp.vk_result, 0);

    // 5. Golden pixel verification directly out of COHERENT_SHM (ZERO host memcpy)!
    std::sync::atomic::fence(Ordering::SeqCst);
    // SAFETY: `heap_ptr` holds the 64x64 RGBA8 frame written by `vkCmdCopyImageToBuffer`.
    let pixels = unsafe { std::slice::from_raw_parts(heap_ptr, frame_bytes as usize) };
    let px = |x: u32, y: u32| -> [u8; 4] {
        let idx = ((y * width + x) * 4) as usize;
        [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ]
    };
    assert_eq!(px(0, 0), [255, 0, 0, 255], "corner pixel must be RED clear");
    assert_eq!(
        px(32, 24),
        [0, 255, 0, 255],
        "center pixel must be GREEN triangle"
    );

    // 6. Verify PipelineCache serialize/recreate (empty create -> compile -> size_only ->
    //    VK_INCOMPLETE truncation -> full read -> recreate via verified SHA-256 digest), even when
    //    cross-VM `PipelineCas` already contains a >1 MiB blob!
    {
        use helios_proto::vulkan::{
            CreatePipelineCacheReq, GetPipelineCacheDataReq, GetPipelineCacheDataResp,
        };
        let big_dummy = vec![0xABu8; 1024 * 1024 + 64];
        let _ = pipeline_cas.store_host_generated_blob(&big_dummy);

        let pc1_h = HeliosHandle::pack(HandleType::PipelineCache, 1, 1, 0);
        let mut w = BinWriter::new();
        CreatePipelineCacheReq {
            cache_handle: pc1_h,
            flags: 0,
            has_initial_data: false,
            initial_data_sha256: [0u8; 32],
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_PIPELINE_CACHE,
                FLAG_SYNC_REPLY,
                20,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let pipe2_h = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 1);
        let mut pipe2_desc = base_pipe_desc.clone();
        pipe2_desc.pipeline_handle = pipe2_h;
        let mut w = BinWriter::new();
        CreateGraphicsPipelinesReq {
            pipeline_cache: pc1_h,
            pipelines: vec![pipe2_desc],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_GRAPHICS_PIPELINES,
                FLAG_SYNC_REPLY,
                21,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        // Size-only query returns total_size > 0 with empty payload.
        let mut w = BinWriter::new();
        GetPipelineCacheDataReq {
            cache_handle: pc1_h,
            max_bytes: 0,
            size_only: true,
        }
        .encode(&mut w);
        let sz_out = dev.dispatch_packet(
            op::OP_VK_GET_PIPELINE_CACHE_DATA,
            FLAG_SYNC_REPLY,
            22,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let sz_resp =
            GetPipelineCacheDataResp::decode(&mut BinReader::new(&sz_out.reply.unwrap().1))
                .unwrap();
        assert_eq!(sz_resp.vk_result, vk::Result::SUCCESS.as_raw());
        assert!(sz_resp.data.is_empty());
        assert!(
            sz_resp.total_size >= 32,
            "expected valid Vulkan pipeline cache header (>=32 B), got {}",
            sz_resp.total_size
        );

        // Undersized buffer returns VK_INCOMPLETE.
        let mut w = BinWriter::new();
        GetPipelineCacheDataReq {
            cache_handle: pc1_h,
            max_bytes: 16,
            size_only: false,
        }
        .encode(&mut w);
        let inc_out = dev.dispatch_packet(
            op::OP_VK_GET_PIPELINE_CACHE_DATA,
            FLAG_SYNC_REPLY,
            23,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let inc_resp =
            GetPipelineCacheDataResp::decode(&mut BinReader::new(&inc_out.reply.unwrap().1))
                .unwrap();
        assert_eq!(inc_resp.vk_result, vk::Result::INCOMPLETE.as_raw());
        assert_eq!(inc_resp.data.len(), 16);

        // Full read returns VK_SUCCESS and full cache bytes.
        let mut w = BinWriter::new();
        GetPipelineCacheDataReq {
            cache_handle: pc1_h,
            max_bytes: sz_resp.total_size as u32,
            size_only: false,
        }
        .encode(&mut w);
        let full_out = dev.dispatch_packet(
            op::OP_VK_GET_PIPELINE_CACHE_DATA,
            FLAG_SYNC_REPLY,
            24,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let full_resp =
            GetPipelineCacheDataResp::decode(&mut BinReader::new(&full_out.reply.unwrap().1))
                .unwrap();
        assert_eq!(full_resp.vk_result, vk::Result::SUCCESS.as_raw());
        assert_eq!(full_resp.data.len(), sz_resp.total_size as usize);

        // Recreate cache2 from serialized SHA-256 digest.
        let pc2_h = HeliosHandle::pack(HandleType::PipelineCache, 1, 1, 1);
        let mut w = BinWriter::new();
        CreatePipelineCacheReq {
            cache_handle: pc2_h,
            flags: 0,
            has_initial_data: true,
            initial_data_sha256: helios_proto::sha256_bytes(&full_resp.data),
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_PIPELINE_CACHE,
                FLAG_SYNC_REPLY,
                25,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        // Regression test: an unmatched guest `initial_data_sha256` (e.g., Mesa Zink passing its
        // own stale disk cache after host restart) MUST NOT inherit the large cross-VM `PipelineCas`
        // blob (`big_dummy` >1 MiB), keeping per-app `vkGetPipelineCacheData` compact and isolated!
        let pc3_h = HeliosHandle::pack(HandleType::PipelineCache, 1, 1, 2);
        let mut w = BinWriter::new();
        CreatePipelineCacheReq {
            cache_handle: pc3_h,
            flags: 0,
            has_initial_data: true,
            initial_data_sha256: [0x5Au8; 32],
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_PIPELINE_CACHE,
                FLAG_SYNC_REPLY,
                26,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );
        let mut w = BinWriter::new();
        GetPipelineCacheDataReq {
            cache_handle: pc3_h,
            max_bytes: 0,
            size_only: true,
        }
        .encode(&mut w);
        let pc3_sz = GetPipelineCacheDataResp::decode(&mut BinReader::new(
            &dev.dispatch_packet(
                op::OP_VK_GET_PIPELINE_CACHE_DATA,
                FLAG_SYNC_REPLY,
                27,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .1,
        ))
        .unwrap();
        assert_eq!(pc3_sz.vk_result, vk::Result::SUCCESS.as_raw());
        assert!(
            pc3_sz.total_size < 1024 * 1024,
            "unmatched guest PipelineCache must stay compact/isolated, got {} bytes",
            pc3_sz.total_size
        );
    }

    // 7. Verify timeline semaphore wait(timeout=0) -> VK_TIMEOUT, then sync signal(5) ->
    //    status_block sync_slot == 5 immediately and wait(timeout=0) -> VK_SUCCESS.
    if gpu.supports_timeline_semaphore {
        use helios_proto::vulkan::{
            CreateSemaphoreReq, SignalSemaphoreReq, VkResultResp, WaitSemaphoresReq,
        };
        let sem_h = HeliosHandle::pack(HandleType::Semaphore, 1, 1, 0);
        let mut w = BinWriter::new();
        CreateSemaphoreReq {
            semaphore_handle: sem_h,
            is_timeline: true,
            initial_value: 0,
            sync_slot_idx: 7,
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_SEMAPHORE,
                FLAG_SYNC_REPLY,
                30,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );

        let mut w = BinWriter::new();
        WaitSemaphoresReq {
            flags: 0,
            semaphores: vec![sem_h],
            values: vec![5],
            timeout_ns: 0,
        }
        .encode(&mut w)
        .unwrap();
        let w0 = dev.dispatch_packet(
            op::OP_VK_WAIT_SEMAPHORES,
            FLAG_SYNC_REPLY,
            31,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let w0_res = VkResultResp::decode(&mut BinReader::new(&w0.reply.unwrap().1)).unwrap();
        assert_eq!(w0_res.vk_result, vk::Result::TIMEOUT.as_raw());

        let mut w = BinWriter::new();
        SignalSemaphoreReq {
            semaphore_handle: sem_h,
            value: 5,
        }
        .encode(&mut w);
        let s5 = dev.dispatch_packet(
            op::OP_VK_SIGNAL_SEMAPHORE,
            FLAG_SYNC_REPLY,
            32,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let s5_res = VkResultResp::decode(&mut BinReader::new(&s5.reply.unwrap().1)).unwrap();
        assert_eq!(s5_res.vk_result, vk::Result::SUCCESS.as_raw());
        assert_eq!(region.status_block().read_sync_slot(7), Some(5));

        let mut w = BinWriter::new();
        WaitSemaphoresReq {
            flags: 0,
            semaphores: vec![sem_h],
            values: vec![5],
            timeout_ns: 0,
        }
        .encode(&mut w)
        .unwrap();
        let w1 = dev.dispatch_packet(
            op::OP_VK_WAIT_SEMAPHORES,
            FLAG_SYNC_REPLY,
            33,
            0,
            &w.into_vec(),
            None,
            Some(region.status_block()),
        );
        let w1_res = VkResultResp::decode(&mut BinReader::new(&w1.reply.unwrap().1)).unwrap();
        assert_eq!(w1_res.vk_result, vk::Result::SUCCESS.as_raw());
    }

    // 8. Verify live VK_EXT_conditional_rendering (predicate=0 skip, predicate=1 pass, + INVERTED).
    if gpu.ext_features.conditional_rendering {
        use helios_proto::cmd_stream::CmdBeginConditionalRenderingArgs;
        let pred_off = 65536u64;
        let pred_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
        let pred_buf_h = HeliosHandle::pack(HandleType::Buffer, 1, 1, 1);
        let mut w = BinWriter::new();
        RegisterShmMemoryReq {
            memory_handle: pred_mem_h,
            super_slab_id: 0,
            slab_offset: pred_off,
            size: 256,
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_REGISTER_SHM_MEMORY,
                FLAG_SYNC_REPLY,
                40,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );
        let mut w = BinWriter::new();
        CreateBufferReq {
            buffer_handle: pred_buf_h,
            flags: 0,
            size: 256,
            usage: vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT.as_raw(),
            usage2: 0,
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut w);
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_CREATE_BUFFER,
                FLAG_SYNC_REPLY,
                41,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );
        let mut w = BinWriter::new();
        BindMemoryBatchReq {
            binds: vec![BindMemoryEntry {
                resource_handle: pred_buf_h,
                memory_handle: pred_mem_h,
                memory_offset: 0,
            }],
        }
        .encode(&mut w)
        .unwrap();
        assert_eq!(
            dev.dispatch_packet(
                op::OP_VK_BIND_BUFFER_MEMORY2,
                FLAG_SYNC_REPLY,
                42,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            )
            .reply
            .unwrap()
            .0,
            0
        );
        // Write [0u32, 1u32] into COHERENT_SHM predicate buffer (offset 0 = 0, offset 4 = 1).
        // SAFETY: `heap_ptr + pred_off` is within the 64 MiB COHERENT_SHM slab.
        unsafe {
            let p = heap_ptr.add(pred_off as usize).cast::<u32>();
            p.write_volatile(0);
            p.add(1).write_volatile(1);
        }
        std::sync::atomic::fence(Ordering::SeqCst);

        let cases = [
            (0u64, 0u32, [255u8, 0, 0, 255], "pred=0 normal must SKIP draw"),
            (4u64, 0u32, [0u8, 255, 0, 255], "pred=1 normal must DRAW"),
            (
                0u64,
                vk::ConditionalRenderingFlagsEXT::INVERTED.as_raw(),
                [0u8, 255, 0, 255],
                "pred=0 inverted must DRAW",
            ),
            (
                4u64,
                vk::ConditionalRenderingFlagsEXT::INVERTED.as_raw(),
                [255u8, 0, 0, 255],
                "pred=1 inverted must SKIP draw",
            ),
        ];
        for (i, &(offset, cr_flags, exp_center, label)) in cases.iter().enumerate() {
            let seq_base = 50 + (i as u64) * 2;
            let mut cw = CmdStreamWriter::new(0);
            let clear_red = CmdClearValuePod {
                words: [1.0f32.to_bits(), 0, 0, 1.0f32.to_bits()],
            };
            cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rec| {
                rec.write_pod(&CmdBeginRenderPassHeader {
                    render_pass: rp_h,
                    framebuffer: fb_h,
                    render_area: CmdRect2DPod {
                        x: 0,
                        y: 0,
                        width,
                        height,
                    },
                    contents: 0,
                    _pad: 0,
                });
                rec.write_pod_slice(&[clear_red]);
            });
            cw.push_pod(
                cmd_op::BIND_PIPELINE,
                0,
                &CmdBindPipelineArgs {
                    bind_point: vk::PipelineBindPoint::GRAPHICS.as_raw() as u32,
                    _pad: 0,
                    pipeline: pipe_h,
                },
            );
            cw.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rec| {
                rec.write_pod_slice(&[CmdViewportPod {
                    x: 0.0,
                    y: 0.0,
                    width: width as f32,
                    height: height as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                }]);
            });
            cw.push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, 0, |rec| {
                rec.write_pod_slice(&[CmdRect2DPod {
                    x: 0,
                    y: 0,
                    width,
                    height,
                }]);
            });
            cw.push_pod(
                cmd_op::BEGIN_CONDITIONAL_RENDERING,
                0,
                &CmdBeginConditionalRenderingArgs {
                    buffer: pred_buf_h,
                    offset,
                    flags: cr_flags,
                    _pad: 0,
                },
            );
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
            cw.push_raw_record(cmd_op::END_CONDITIONAL_RENDERING, 0, &[]);
            cw.push_raw_record(cmd_op::END_RENDER_PASS2, 0, &[]);
            let hcmd = cw.finish().to_vec();

            let mut w = BinWriter::new();
            QueueSubmit2Req {
                queue_family_index: dev.primary_queue_family(),
                queue_index: 0,
                fence_handle: HeliosHandle::NULL,
                fence_signal_epoch: 0,
                wait_semaphores: vec![],
                signal_semaphores: vec![],
                cmd_streams: vec![hcmd],
            }
            .encode(&mut w)
            .unwrap();
            assert_eq!(
                dev.dispatch_packet(
                    op::OP_VK_QUEUE_SUBMIT2,
                    FLAG_SYNC_REPLY,
                    seq_base,
                    0,
                    &w.into_vec(),
                    None,
                    Some(region.status_block()),
                )
                .reply
                .unwrap()
                .0,
                0
            );

            let mut w = BinWriter::new();
            WsiPresentReq {
                swapchain_handle: sc_h,
                queue_family_index: dev.primary_queue_family(),
                queue_index: 0,
                image_index: 0,
                mode: PresentMode::ReadbackShm,
                flags: 0,
                present_id: (i as u64) + 2,
                guest_submit_ns: 0,
                readback_buffer_handle: rb_buf_h,
                wait_semaphores: vec![],
            }
            .encode(&mut w)
            .unwrap();
            let pres_out = dev.dispatch_packet(
                op::OP_WSI_PRESENT,
                FLAG_SYNC_REPLY,
                seq_base + 1,
                0,
                &w.into_vec(),
                None,
                Some(region.status_block()),
            );
            let pres_resp =
                WsiPresentResp::decode(&mut BinReader::new(&pres_out.reply.unwrap().1)).unwrap();
            assert_eq!(pres_resp.vk_result, 0);
            std::sync::atomic::fence(Ordering::SeqCst);
            assert_eq!(px(32, 24), exp_center, "{label}");
        }
    }

    dev.destroy(Some(region.status_block()));
    drop(dev);
    assert_eq!(vram_ledger.unregister_vm("gfx-tri"), 0);
}
