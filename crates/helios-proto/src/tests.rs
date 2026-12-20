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
    assert!(HeliosHandle::NULL
        .validate(HandleType::Buffer, 0)
        .is_err());

    let h = HeliosHandle::pack(HandleType::Buffer, 3, 42, 0x0001_ABCD);
    assert!(!h.is_null());
    assert_eq!(h.handle_type().unwrap(), HandleType::Buffer);
    assert_eq!(h.device_slot(), 3);
    assert_eq!(h.generation(), 42);
    assert_eq!(h.slot_index(), 0x0001_ABCD);
    assert_eq!(h.validate(HandleType::Buffer, 3).unwrap(), (0x0001_ABCD, 42));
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
    assert_eq!(r1.read_pod::<CmdBindPipelineArgs>().unwrap().pipeline, pipe_h);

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
    assert!(verify_auth_ticket(secret, "vm-alpha", "jti-001", 1_900_000_000, &ticket));
    assert!(!verify_auth_ticket(secret, "vm-beta", "jti-001", 1_900_000_000, &ticket));
    assert!(!verify_auth_ticket(secret, "vm-alpha", "jti-002", 1_900_000_000, &ticket));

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
    assert!(write_stream_packet(&mut sink, OP_CTRL_PING, crate::FLAG_BULK_REF, 1, 0, &[], false).is_err());

    // Pre-auth limit rejects 20 KiB packet
    let big = vec![0xABu8; 20 * 1024];
    let mut big_wire = Vec::new();
    write_stream_packet(&mut big_wire, OP_CTRL_AUTH_HELLO, 0, 1, 0, &big, false).unwrap();
    let mut big_cur = Cursor::new(big_wire);
    assert!(read_stream_packet(&mut big_cur, DEFAULT_PRE_AUTH_LIMIT, false, &mut payload).is_err());

    // Verify 3-level VramPressureLevel
    assert_eq!(VramPressureLevel::try_from(0).unwrap(), VramPressureLevel::Normal);
    assert_eq!(VramPressureLevel::try_from(1).unwrap(), VramPressureLevel::Elevated);
    assert_eq!(VramPressureLevel::try_from(2).unwrap(), VramPressureLevel::Critical);
    assert!(VramPressureLevel::try_from(3).is_err());
}
