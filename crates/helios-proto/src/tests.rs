use crate::cmd_stream::*;
use crate::codec::*;
use crate::events::*;
use crate::handle::*;
use crate::opcodes::*;
use crate::present::*;
use crate::stream::*;
use crate::vulkan::*;
use std::io::Cursor;

#[test]
fn helios_handle_pack_unpack_and_validation() {
    assert!(HeliosHandle::NULL.is_null());
    assert!(HeliosHandle::NULL.validate(HandleType::Buffer, 0).is_err());

    let h = HeliosHandle::pack(HandleType::Buffer, 3, 42, 0x0001_ABCD);
    assert!(!h.is_null());
    assert_eq!(h.handle_type().unwrap(), HandleType::Buffer);
    assert_eq!(h.device_slot(), 3);
    assert_eq!(h.generation(), 42);
    assert_eq!(h.slot_index(), 0x0001_ABCD);
    assert_eq!(
        h.validate(HandleType::Buffer, 3).unwrap(),
        (0x0001_ABCD, 42)
    );
    assert!(h.validate(HandleType::Image, 3).is_err());
    assert!(h.validate(HandleType::Buffer, 2).is_err());

    assert_eq!(HeliosHandle::next_generation(1), 2);
    assert_eq!(HeliosHandle::next_generation(u16::MAX), 1);

    // Zero generation must be rejected even if type matches
    let bad_zero_gen = HeliosHandle((HandleType::Buffer as u64) << 56 | 7);
    assert!(bad_zero_gen.validate(HandleType::Buffer, 0).is_err());
}

#[test]
fn bin_codec_rejects_truncated_and_zip_bomb_counts() {
    // Forged Vec count of 100_000 on a 4-byte buffer must fail CapExceeded without OOM
    let forged = 100_000u32.to_le_bytes();
    let mut r = BinReader::new(&forged);
    assert!(matches!(
        r.read_vec_capped(MAX_CODEC_ARRAY_LEN, |r| r.read_u32()),
        Err(ProtoError::CapExceeded { .. })
    ));

    // Count under cap but buffer truncated: must return UnexpectedEof without big allocation
    let trunc = 500u32.to_le_bytes();
    let mut r2 = BinReader::new(&trunc);
    assert!(matches!(
        r2.read_vec_capped(1024, |r| r.read_u64()),
        Err(ProtoError::UnexpectedEof { .. })
    ));

    // Invalid UTF-8 rejected cleanly
    let mut w = BinWriter::new();
    w.write_bytes(&[0xFF, 0xFE, 0xFD]).unwrap();
    let mut r3 = BinReader::new(w.as_slice());
    assert_eq!(r3.read_str(), Err(ProtoError::InvalidUtf8));
}

#[test]
fn hcmd_record_splice_and_zero_copy_reader() {
    let mut secondary = CmdStreamWriter::new(HCMD_FLAG_SECONDARY | HCMD_FLAG_DYNAMIC_RENDERING);
    let draw = CmdDrawArgs {
        vertex_count: 36,
        instance_count: 2,
        first_vertex: 0,
        first_instance: 1,
    };
    secondary.push_pod(cmd_op::DRAW, 0, &draw);
    let sec_bytes = secondary.finish().to_vec();

    let mut primary = CmdStreamWriter::new(0);
    let pipe_h = HeliosHandle::pack(HandleType::Pipeline, 0, 1, 7);
    primary.push_pod(
        cmd_op::BIND_PIPELINE,
        0,
        &CmdBindPipelineArgs {
            pipeline: pipe_h,
            bind_point: 0,
            _pad: 0,
        },
    );
    let vps = [
        CmdViewportPod {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        CmdViewportPod {
            x: 0.0,
            y: 0.0,
            width: 960.0,
            height: 540.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    ];
    primary.push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, 0, |rb| {
        rb.write_pod_slice(&vps);
    });
    primary.splice_secondary(&sec_bytes).expect("splice");
    let finished = primary.finish().to_vec();

    // Copy into host-private AlignedBuf and decode zero-copy
    let mut host_buf = AlignedBuf::new();
    host_buf.copy_from_slice(&finished);
    let mut reader = CmdStreamReader::new(host_buf.as_bytes()).expect("reader");
    assert_eq!(reader.header().cmd_count, 3);
    assert_ne!(reader.header().flags & HCMD_FLAG_DYNAMIC_RENDERING, 0);

    let (h1, mut r1) = reader.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::BIND_PIPELINE);
    assert_eq!(
        r1.read_pod::<CmdBindPipelineArgs>().unwrap().pipeline,
        pipe_h
    );

    let (h2, mut r2) = reader.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::SET_VIEWPORT_WITH_COUNT);
    assert_eq!(r2.read_pod_slice::<CmdViewportPod>(16).unwrap(), &vps);

    let (h3, mut r3) = reader.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::DRAW);
    assert_eq!(*r3.read_pod::<CmdDrawArgs>().unwrap(), draw);

    assert!(reader.next_record().unwrap().is_none());
}

#[test]
fn auth_hmac_and_vulkan_snapshot_and_req_table_roundtrip() {
    let secret = b"super-secret-helios-key";
    let ticket = sign_auth_ticket(secret, "vm-alpha", "jti-001", 1_900_000_000);
    assert!(verify_auth_ticket(
        secret,
        "vm-alpha",
        "jti-001",
        1_900_000_000,
        &ticket
    ));
    assert!(!verify_auth_ticket(
        secret,
        "vm-beta",
        "jti-001",
        1_900_000_000,
        &ticket
    ));
    assert!(!verify_auth_ticket(
        secret,
        "vm-alpha",
        "jti-002",
        1_900_000_000,
        &ticket
    ));

    let auth = AuthHelloReq {
        client_kind: ClientKind::GpuGuest,
        protocol_version: helios_shm::HELIOS_PROTO_VERSION,
        vm_id: "vm-alpha".into(),
        jti: "jti-001".into(),
        expires_unix_s: 1_900_000_000,
        ticket_hmac_hex: ticket,
        requested_features: helios_shm::FEAT_COHERENT_SHM | helios_shm::FEAT_BULK_ARENA,
    };
    let mut w = BinWriter::new();
    auth.encode(&mut w).unwrap();
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(AuthHelloReq::decode(&mut r).unwrap(), auth);
    r.ensure_eof().unwrap();

    // BufferMemoryReqTable linear hit vs SyncFallback miss
    let table = BufferMemoryReqTable {
        entries: vec![
            BufferMemoryReqEntry {
                usage_mask: 0x0010, // UNIFORM_BUFFER
                alignment: 256,
                size_granularity: 256,
                memory_type_bits: 0b111,
                sync_fallback: false,
            },
            BufferMemoryReqEntry {
                usage_mask: 0x0020, // STORAGE_BUFFER
                alignment: 256,
                size_granularity: 64,
                memory_type_bits: 0b101,
                sync_fallback: false,
            },
            BufferMemoryReqEntry {
                usage_mask: 0x0080, // exotic
                alignment: 4096,
                size_granularity: 4096,
                memory_type_bits: 0b001,
                sync_fallback: true,
            },
        ],
        max_coherent_buffer_alignment: 256,
        min_memory_map_alignment: 64,
    };
    assert_eq!(table.lookup_local(0x0030, 300), Some((512, 256, 0b101)));
    assert_eq!(table.lookup_local(0x0080, 300), None); // SyncFallback
    assert_eq!(table.lookup_local(0x0100, 300), None); // unprobed bit

    let mut tw = BinWriter::new();
    table.encode(&mut tw).unwrap();
    let mut tr = BinReader::new(tw.as_slice());
    assert_eq!(BufferMemoryReqTable::decode(&mut tr).unwrap(), table);
    tr.ensure_eof().unwrap();
}

#[test]
fn wsi_queue_submit_and_stream_framing_roundtrip() {
    let sc_req = WsiCreateSwapchainReq {
        swapchain_handle: HeliosHandle::pack(HandleType::Swapchain, 0, 1, 0),
        old_swapchain: HeliosHandle::NULL,
        image_handles: vec![
            HeliosHandle::pack(HandleType::Image, 0, 1, 10),
            HeliosHandle::pack(HandleType::Image, 0, 1, 11),
            HeliosHandle::pack(HandleType::Image, 0, 1, 12),
        ],
        width: 1920,
        height: 1080,
        vk_format: 44,
        image_usage: 0x10,
        present_mode_vk: 2,
        helios_present_mode: PresentMode::DirectZeroCopy,
        view_formats: vec![],
        allow_direct_export: true,
    };
    let mut w = BinWriter::new();
    sc_req.encode(&mut w).unwrap();

    // Wrap in stream packet with CRC32C and verify read/write + rejection of invalid flags
    let mut wire = Vec::new();
    write_stream_packet(
        &mut wire,
        OP_WSI_CREATE_SWAPCHAIN,
        crate::FLAG_SYNC_REPLY,
        99,
        1,
        w.as_slice(),
        true,
    )
    .expect("write_stream_packet");

    let mut cur = Cursor::new(wire);
    let mut payload = Vec::new();
    let hdr = read_stream_packet(&mut cur, DEFAULT_POST_AUTH_LIMIT, true, &mut payload)
        .expect("read_stream_packet");
    assert_eq!(hdr.opcode, OP_WSI_CREATE_SWAPCHAIN);
    assert_eq!(hdr.seq_id, 99);
    let mut r = BinReader::new(&payload);
    assert_eq!(WsiCreateSwapchainReq::decode(&mut r).unwrap(), sc_req);
    r.ensure_eof().unwrap();

    // Stream framing must forbid OP_NOP_PAD and FLAG_BULK_REF
    let mut sink = Vec::new();
    assert!(write_stream_packet(&mut sink, OP_NOP_PAD, 0, 1, 0, &[], false).is_err());
    assert!(write_stream_packet(
        &mut sink,
        OP_CTRL_PING,
        crate::FLAG_BULK_REF,
        1,
        0,
        &[],
        false
    )
    .is_err());

    // Pre-auth limit rejects 20 KiB packet
    let big = vec![0xABu8; 20 * 1024];
    let mut big_wire = Vec::new();
    write_stream_packet(&mut big_wire, OP_CTRL_AUTH_HELLO, 0, 1, 0, &big, false).unwrap();
    let mut big_cur = Cursor::new(big_wire);
    assert!(read_stream_packet(&mut big_cur, DEFAULT_PRE_AUTH_LIMIT, false, &mut payload).is_err());

    // Verify 3-level VramPressureLevel
    assert_eq!(
        VramPressureLevel::try_from(0).unwrap(),
        VramPressureLevel::Normal
    );
    assert_eq!(
        VramPressureLevel::try_from(1).unwrap(),
        VramPressureLevel::Elevated
    );
    assert_eq!(
        VramPressureLevel::try_from(2).unwrap(),
        VramPressureLevel::Critical
    );
    assert!(VramPressureLevel::try_from(3).is_err());

    // C2 canonical BulkArenaRef 16-byte ring payload helpers
    let r = helios_shm::BulkArenaRef {
        offset: 4096,
        len: 300_000,
        arena_epoch: 2,
        flags: 0,
    };
    let enc = encode_bulk_ref(&r);
    assert_eq!(decode_bulk_ref(&enc).unwrap(), r);
    assert!(decode_bulk_ref(&enc[..12]).is_err());
    assert!(decode_bulk_ref(&[0u8; 24]).is_err());
    assert_eq!(handle_caps::MAX_DEVICE_MEMORY, 16_384);
}

#[test]
fn full_vulkan_1_3_graphics_descriptors_renderpass_and_cuda_roundtrip() {
    let h_img = HeliosHandle::pack(HandleType::Image, 1, 1, 1);
    let h_view = HeliosHandle::pack(HandleType::ImageView, 1, 1, 2);
    let h_samp = HeliosHandle::pack(HandleType::Sampler, 1, 1, 3);
    let h_dsl = HeliosHandle::pack(HandleType::DescriptorSetLayout, 1, 1, 4);
    let h_pl = HeliosHandle::pack(HandleType::PipelineLayout, 1, 1, 5);
    let h_rp = HeliosHandle::pack(HandleType::RenderPass, 1, 1, 6);
    let h_fb = HeliosHandle::pack(HandleType::Framebuffer, 1, 1, 7);
    let h_pipe = HeliosHandle::pack(HandleType::Pipeline, 1, 1, 8);
    let h_mod = HeliosHandle::pack(HandleType::ShaderModule, 1, 1, 9);

    // 1. ImageView + Sampler + RenderPass + Framebuffer + GraphicsPipeline roundtrip
    let rp = CreateRenderPassReq {
        render_pass_handle: h_rp,
        flags: 0,
        attachments: vec![AttachmentDescriptionDesc {
            format: 44,
            samples: 1,
            load_op: 1,
            store_op: 0,
            initial_layout: 0,
            final_layout: 1000001002,
            ..Default::default()
        }],
        subpasses: vec![SubpassDescriptionDesc {
            color_attachments: vec![AttachmentReferenceDesc {
                attachment: 0,
                layout: 2,
                aspect_mask: 1,
            }],
            ..Default::default()
        }],
        dependencies: vec![SubpassDependencyDesc {
            src_subpass: u32::MAX,
            dst_subpass: 0,
            src_stage_mask: 0x400,
            dst_stage_mask: 0x400,
            dst_access_mask: 0x100,
            ..Default::default()
        }],
        correlated_view_masks: vec![],
    };
    let mut w = BinWriter::new();
    rp.encode(&mut w).unwrap();
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(CreateRenderPassReq::decode(&mut r).unwrap(), rp);
    r.ensure_eof().unwrap();

    let gp = CreateGraphicsPipelinesReq {
        pipeline_cache: HeliosHandle::NULL,
        pipelines: vec![GraphicsPipelineDesc {
            pipeline_handle: h_pipe,
            stages: vec![PipelineShaderStageDesc {
                stage: 1,
                module: h_mod,
                entry_name: "main".into(),
                ..Default::default()
            }],
            vertex_bindings: vec![VertexInputBindingDesc {
                binding: 0,
                stride: 24,
                input_rate: 0,
            }],
            vertex_attributes: vec![VertexInputAttributeDesc {
                location: 0,
                binding: 0,
                format: 106,
                offset: 0,
            }],
            topology: 3,
            line_width: 1.0,
            rasterization_samples: 1,
            color_blend_attachments: vec![PipelineColorBlendAttachmentDesc {
                color_write_mask: 0xF,
                ..Default::default()
            }],
            dynamic_states: vec![0, 1],
            layout: h_pl,
            render_pass: h_rp,
            subpass: 0,
            rendering_color_formats: vec![44],
            ..Default::default()
        }],
    };
    w.clear();
    gp.encode(&mut w).unwrap();
    let mut r2 = BinReader::new(w.as_slice());
    assert_eq!(CreateGraphicsPipelinesReq::decode(&mut r2).unwrap(), gp);
    r2.ensure_eof().unwrap();

    // 2. UpdateDescriptorSets (buffer + image + inline uniform)
    let uds = UpdateDescriptorSetsReq {
        writes: vec![WriteDescriptorSetDesc {
            dst_set: HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, 10),
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: 1,
            image_infos: vec![DescriptorImageInfoDesc {
                sampler: h_samp,
                image_view: h_view,
                image_layout: 5,
            }],
            buffer_infos: vec![],
            texel_buffer_views: vec![],
            inline_uniform_block: vec![1, 2, 3, 4],
            acceleration_structures: vec![],
        }],
        copies: vec![],
    };
    w.clear();
    uds.encode(&mut w).unwrap();
    let mut r3 = BinReader::new(w.as_slice());
    assert_eq!(UpdateDescriptorSetsReq::decode(&mut r3).unwrap(), uds);
    r3.ensure_eof().unwrap();

    // 2b. Large UpdateDescriptorSets batch (>8,192 writes, e.g. Blender EEVEE 64-sample render graph)
    let large_uds = UpdateDescriptorSetsReq {
        writes: (0..9000u32)
            .map(|i| WriteDescriptorSetDesc {
                dst_set: HeliosHandle::pack(HandleType::DescriptorSet, 1, 1, i),
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: 1,
                image_infos: vec![DescriptorImageInfoDesc {
                    sampler: h_samp,
                    image_view: h_view,
                    image_layout: 5,
                }],
                buffer_infos: vec![],
                texel_buffer_views: vec![],
                inline_uniform_block: vec![],
                acceleration_structures: vec![],
            })
            .collect(),
        copies: vec![],
    };
    w.clear();
    large_uds.encode(&mut w).unwrap();
    let mut r3b = BinReader::new(w.as_slice());
    let decoded_large = UpdateDescriptorSetsReq::decode(&mut r3b).unwrap();
    assert_eq!(decoded_large.writes.len(), 9000);
    r3b.ensure_eof().unwrap();

    // 3. HCMD dynamic rendering + render pass + image copy POD roundtrip
    let mut cw = CmdStreamWriter::new(HCMD_FLAG_DYNAMIC_RENDERING);
    let begin_rend = CmdBeginRenderingHeader {
        flags: 0,
        layer_count: 1,
        view_mask: 0,
        has_depth: 0,
        has_stencil: 0,
        has_fsr: 0,
        _pad: 0,
        render_area: CmdRect2DPod {
            x: 0,
            y: 0,
            width: 500,
            height: 500,
        },
    };
    let color_att = CmdRenderingAttachmentPod {
        image_view: h_view,
        image_layout: 2,
        load_op: 1,
        store_op: 0,
        clear_value: CmdClearValuePod::color_f32(0.1, 0.2, 0.3, 1.0),
        ..Default::default()
    };
    cw.push_record_with(cmd_op::BEGIN_RENDERING, 0, |rb| {
        rb.write_pod(&begin_rend);
        rb.write_pod_slice(&[color_att]);
    });
    cw.push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rb| {
        rb.write_pod(&CmdBeginRenderPassHeader {
            render_pass: h_rp,
            framebuffer: h_fb,
            render_area: CmdRect2DPod {
                x: 0,
                y: 0,
                width: 500,
                height: 500,
            },
            contents: 0,
            _pad: 0,
        });
        rb.write_pod_slice(&[CmdClearValuePod::color_f32(0.0, 0.0, 0.0, 1.0)]);
    });
    cw.push_pod(
        cmd_op::SET_CULL_FRONT_TOPOLOGY,
        0,
        &CmdSetCullFrontTopologyArgs { field: 0, value: 2 },
    );
    let bytes = cw.finish().to_vec();
    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&bytes);
    let mut cr = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    let (rec1, mut rr1) = cr.next_record().unwrap().unwrap();
    assert_eq!(rec1.opcode, cmd_op::BEGIN_RENDERING);
    assert_eq!(
        *rr1.read_pod::<CmdBeginRenderingHeader>().unwrap(),
        begin_rend
    );
    assert_eq!(
        rr1.read_pod_slice::<CmdRenderingAttachmentPod>(8).unwrap(),
        &[color_att]
    );
    let (rec2, mut rr2) = cr.next_record().unwrap().unwrap();
    assert_eq!(rec2.opcode, cmd_op::BEGIN_RENDER_PASS2);
    assert_eq!(
        rr2.read_pod::<CmdBeginRenderPassHeader>()
            .unwrap()
            .framebuffer,
        h_fb
    );
    let (rec3, _) = cr.next_record().unwrap().unwrap();
    assert_eq!(rec3.opcode, cmd_op::SET_CULL_FRONT_TOPOLOGY);
    assert!(cr.next_record().unwrap().is_none());

    // 4. Unified CUDA RPC roundtrip
    let launch = crate::cuda::CudaRpcReq::LaunchKernel {
        ctx_id: 1,
        func_id: 7,
        grid_dim: [8, 1, 1],
        block_dim: [256, 1, 1],
        shared_mem_bytes: 1024,
        stream_id: 0,
        params: vec![
            0x1000u64.to_le_bytes().to_vec(),
            42u32.to_le_bytes().to_vec(),
        ],
        extra_buffer: Vec::new(),
    };
    w.clear();
    launch.encode(&mut w).unwrap();
    let mut rc = BinReader::new(w.as_slice());
    assert_eq!(
        crate::cuda::CudaRpcReq::decode(launch.opcode(), &mut rc).unwrap(),
        launch
    );
    rc.ensure_eof().unwrap();

    let resp = crate::cuda::CudaRpcResp::MemInfo {
        cu_result: crate::cuda::CUDA_SUCCESS,
        free_bytes: 20_000_000_000,
        total_bytes: 24_000_000_000,
    };
    w.clear();
    resp.encode(&mut w).unwrap();
    let mut rcr = BinReader::new(w.as_slice());
    assert_eq!(crate::cuda::CudaRpcResp::decode(&mut rcr).unwrap(), resp);
    rcr.ensure_eof().unwrap();

    // 5. VK_EXT_mutable_descriptor_type + DescriptorIndexingLimitsSnapshot roundtrip
    let dsl_mut = CreateDescriptorSetLayoutReq {
        layout_handle: h_dsl,
        flags: 0x2, // UPDATE_AFTER_BIND_POOL
        bindings: vec![DescriptorSetLayoutBindingDesc {
            binding: 0,
            descriptor_type: 1000351000, // VK_DESCRIPTOR_TYPE_MUTABLE_EXT
            descriptor_count: 1_000_000,
            stage_flags: 0x7FFF_FFFF,
            binding_flags: 0xF,
            immutable_samplers: vec![],
        }],
        mutable_descriptor_type_lists: vec![vec![1, 2, 3, 4, 5, 6, 7]],
    };
    w.clear();
    dsl_mut.encode(&mut w).unwrap();
    let mut r_dsl = BinReader::new(w.as_slice());
    assert_eq!(
        CreateDescriptorSetLayoutReq::decode(&mut r_dsl).unwrap(),
        dsl_mut
    );
    r_dsl.ensure_eof().unwrap();

    let pool_mut = CreateDescriptorPoolReq {
        pool_handle: HeliosHandle::pack(HandleType::DescriptorPool, 1, 1, 9),
        flags: 0x2,
        max_sets: 1,
        pool_sizes: vec![DescriptorPoolSizeDesc {
            descriptor_type: 1000351000,
            descriptor_count: 1_000_000,
        }],
        mutable_descriptor_type_lists: vec![vec![1, 2, 3, 4, 5, 6, 7]],
    };
    w.clear();
    pool_mut.encode(&mut w).unwrap();
    let mut r_pool = BinReader::new(w.as_slice());
    assert_eq!(
        CreateDescriptorPoolReq::decode(&mut r_pool).unwrap(),
        pool_mut
    );
    r_pool.ensure_eof().unwrap();

    let snap = PhysicalDeviceSnapshot {
        descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot {
            max_update_after_bind_descriptors_in_all_pools: u32::MAX,
            max_per_stage_descriptor_update_after_bind_uniform_buffers: 1_048_576,
            max_descriptor_set_update_after_bind_uniform_buffers_dynamic: 15,
            ..Default::default()
        },
        ..Default::default()
    };
    w.clear();
    snap.encode(&mut w).unwrap();
    let mut r_snap = BinReader::new(w.as_slice());
    assert_eq!(PhysicalDeviceSnapshot::decode(&mut r_snap).unwrap(), snap);
    r_snap.ensure_eof().unwrap();

    // Suppress unused warnings for extra handles
    assert!(!h_img.is_null() && !h_dsl.is_null());
}

#[test]
fn physical_device_snapshot_dynamic_primitive_topology_unrestricted_roundtrip_and_compat_default() {
    let snap_true = PhysicalDeviceSnapshot {
        dynamic_primitive_topology_unrestricted: true,
        ..Default::default()
    };
    let mut w = BinWriter::new();
    snap_true.encode(&mut w).unwrap();
    let encoded_true = w.into_vec();
    let mut r = BinReader::new(&encoded_true);
    let dec_true = PhysicalDeviceSnapshot::decode(&mut r).unwrap();
    assert!(dec_true.dynamic_primitive_topology_unrestricted);
    r.ensure_eof().unwrap();

    let snap_false = PhysicalDeviceSnapshot {
        dynamic_primitive_topology_unrestricted: false,
        ..Default::default()
    };
    let mut w2 = BinWriter::new();
    snap_false.encode(&mut w2).unwrap();
    let encoded_false = w2.into_vec();
    let mut r2 = BinReader::new(&encoded_false);
    let dec_false = PhysicalDeviceSnapshot::decode(&mut r2).unwrap();
    assert!(!dec_false.dynamic_primitive_topology_unrestricted);
    r2.ensure_eof().unwrap();

    // Backward-compatibility: legacy host snapshot missing the trailing bool MUST default to false.
    let legacy_bytes = &encoded_true[..encoded_true.len() - 1];
    let mut r_legacy = BinReader::new(legacy_bytes);
    let dec_legacy = PhysicalDeviceSnapshot::decode(&mut r_legacy).unwrap();
    assert!(!dec_legacy.dynamic_primitive_topology_unrestricted);
}
