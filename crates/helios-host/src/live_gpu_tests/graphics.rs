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
    let mut w = BinWriter::new();
    CreateGraphicsPipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![GraphicsPipelineDesc {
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
        }],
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

    dev.destroy(Some(region.status_block()));
    drop(dev);
    assert_eq!(vram_ledger.unregister_vm("gfx-tri"), 0);
}
