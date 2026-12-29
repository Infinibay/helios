//! Comprehensive protocol codec, framing, compression, command-stream, CUDA, and Vulkan 1.3 tests.

use crate::cmd_stream::*;
use crate::codec::*;
use crate::cuda::*;
use crate::events::*;
use crate::handle::*;
use crate::opcodes::*;
use crate::present::*;
use crate::sha256_bytes;
use crate::stream::*;
use crate::vulkan::*;
use crate::{HeliosPacketHeader, FLAG_BULK_REF};
use std::io::Cursor;

#[test]
fn bin_writer_and_reader_all_primitives_and_error_paths() {
    let mut w = BinWriter::with_capacity(128);
    assert!(w.is_empty());
    w.write_u8(0xAB);
    w.write_bool(false);
    w.write_bool(true);
    w.write_u16(0x1234);
    w.write_u32(0xDEAD_BEEF);
    w.write_i32(-42_000);
    w.write_u64(0x0123_4567_89AB_CDEF);
    w.write_i64(-9_000_000_000_000);
    w.write_f32(3.25);
    let h = HeliosHandle::pack(HandleType::Pipeline, 7, 19, 999);
    w.write_handle(h);
    w.write_raw_bytes(&[9, 8, 7]);
    w.write_bytes(&[1, 2, 3, 4]).unwrap();
    w.write_str("helios-proto").unwrap();
    let wqs = WaitQueueSeqPayload {
        target_queue: 3,
        _pad: [0; 6],
        target_seq: 0xABCD_1234,
    };
    w.write_pod(&wqs);
    assert!(!w.is_empty());
    let len = w.len();

    let mut r = BinReader::new(w.as_slice());
    assert_eq!(r.position(), 0);
    assert_eq!(r.remaining(), len);
    assert_eq!(r.read_u8().unwrap(), 0xAB);
    assert!(!r.read_bool().unwrap());
    assert!(r.read_bool().unwrap());
    assert_eq!(r.read_u16().unwrap(), 0x1234);
    assert_eq!(r.read_u32().unwrap(), 0xDEAD_BEEF);
    assert_eq!(r.read_i32().unwrap(), -42_000);
    assert_eq!(r.read_u64().unwrap(), 0x0123_4567_89AB_CDEF);
    assert_eq!(r.read_i64().unwrap(), -9_000_000_000_000);
    assert_eq!(r.read_f32().unwrap(), 3.25);
    assert_eq!(r.read_handle().unwrap(), h);
    assert_eq!(r.read_array::<3>().unwrap(), [9, 8, 7]);
    assert_eq!(r.read_bytes().unwrap(), &[1, 2, 3, 4]);
    assert_eq!(r.read_str().unwrap(), "helios-proto");
    assert_eq!(r.read_pod::<WaitQueueSeqPayload>().unwrap(), wqs);
    assert_eq!(r.position(), len);
    assert_eq!(r.remaining(), 0);
    r.ensure_eof().unwrap();

    // Trailing bytes error
    let r_trail = BinReader::new(&[1, 2, 3]);
    assert_eq!(r_trail.ensure_eof(), Err(ProtoError::TrailingBytes(3)));

    // Invalid bool byte
    let mut r_bool = BinReader::new(&[2u8]);
    assert_eq!(
        r_bool.read_bool(),
        Err(ProtoError::InvalidEnumValue {
            field: "bool",
            value: 2
        })
    );

    // read_bytes_capped cap exceeded
    let mut bw = BinWriter::new();
    bw.write_bytes(&[0u8; 32]).unwrap();
    let mut r_cap = BinReader::new(bw.as_slice());
    assert_eq!(
        r_cap.read_bytes_capped(16),
        Err(ProtoError::CapExceeded { len: 32, cap: 16 })
    );

    // Truncated scalar read
    let mut r_eof = BinReader::new(&[1, 2]);
    assert_eq!(
        r_eof.read_u32(),
        Err(ProtoError::UnexpectedEof { need: 4, have: 2 })
    );

    w.clear();
    assert!(w.is_empty());
}

#[test]
fn handle_types_all_variants_and_error_codes_and_sha256() {
    for raw in 0x00u8..=0x20u8 {
        let ty = HandleType::try_from(raw).expect("valid HandleType");
        assert_eq!(ty as u8, raw);
        if raw != 0 {
            let h = HeliosHandle::pack(ty, 5, 100, 1234);
            assert_eq!(h.handle_type().unwrap(), ty);
            assert_eq!(h.validate(ty, 5).unwrap(), (1234, 100));
        }
    }
    assert!(matches!(
        HandleType::try_from(0x21),
        Err(ProtoError::InvalidEnumValue {
            field: "HandleType",
            value: 0x21
        })
    ));
    assert!(HandleType::try_from(0xFF).is_err());

    // All HeliosErrorCode values + unknown fallback
    let expected = [
        (0, HeliosErrorCode::Ok),
        (1, HeliosErrorCode::UnknownOpcode),
        (2, HeliosErrorCode::MalformedPayload),
        (3, HeliosErrorCode::InvalidHandle),
        (4, HeliosErrorCode::HandleCapExceeded),
        (5, HeliosErrorCode::VramQuotaExceeded),
        (6, HeliosErrorCode::AuthRejected),
        (7, HeliosErrorCode::ViewerClientRejected),
        (8, HeliosErrorCode::InvalidArenaRef),
        (9, HeliosErrorCode::DeviceLost),
        (10, HeliosErrorCode::SpirvValidationFailed),
        (11, HeliosErrorCode::UnsupportedFeature),
        (12, HeliosErrorCode::InternalError),
        (999, HeliosErrorCode::InternalError),
    ];
    for (raw, code) in expected {
        assert_eq!(HeliosErrorCode::from_raw(raw), code);
    }

    // Standard SHA-256 vectors for "" and "abc"
    assert_eq!(
        hex::encode(sha256_bytes(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex::encode(sha256_bytes(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn events_and_error_reply_roundtrip_and_caps() {
    let err = ErrorReplyPayload {
        vk_result: -13,
        helios_err: HeliosErrorCode::VramQuotaExceeded as u32,
        message: "VRAM budget exceeded for vm-01".into(),
    };
    let mut w = BinWriter::new();
    err.encode(&mut w).unwrap();
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(ErrorReplyPayload::decode(&mut r).unwrap(), err);
    r.ensure_eof().unwrap();

    // Error message > 4096 bytes rejected on decode
    let huge_err = ErrorReplyPayload {
        vk_result: -1,
        helios_err: 1,
        message: "x".repeat(5000),
    };
    w.clear();
    huge_err.encode(&mut w).unwrap();
    let mut r_huge = BinReader::new(w.as_slice());
    assert!(matches!(
        ErrorReplyPayload::decode(&mut r_huge),
        Err(ProtoError::CapExceeded {
            len: 5000,
            cap: 4096
        })
    ));

    // POD event structs roundtrip cleanly
    let vp = VramPressureEvent {
        pressure_seq: 9,
        vram_used_bytes: 7_000_000_000,
        vram_soft_limit_bytes: 6_000_000_000,
        vram_hard_limit_bytes: 8_000_000_000,
        target_reclaim_bytes: 1_000_000_000,
        level: VramPressureLevel::Elevated as u32,
        deadline_ms: 250,
    };
    let ack = VramPressureAck {
        pressure_seq: 9,
        reclaimed_bytes: 512_000_000,
    };
    let pc = PresentCompleteEvent {
        surface_id: 1,
        present_id: 42,
        encode_complete_ns: 1_000_000,
        pacing_phase_offset_ns: -500,
        image_index: 2,
        encoder_queue_depth: 1,
        target_refresh_mhz: 60_000,
        last_encode_us: 1200,
        pacing_flags: 3,
        _pad: 0,
    };
    let ae = AsyncErrorEventPayload {
        cmd_seq: 88,
        failed_handle: 0x1234,
        vk_result: -4,
        queue_id: 1,
        opcode: OP_VK_QUEUE_SUBMIT2,
        severity: ASYNC_ERR_SEVERITY_DEVICE_LOST,
        _pad: [0; 7],
    };
    let hdr = HeliosCacheBlobHeader {
        magic: HELIOS_CACHE_BLOB_MAGIC,
        abi_version: HELIOS_CACHE_BLOB_ABI,
        gpu_fingerprint_blake3: [0x11; 32],
        blob_digest_blake3: [0x22; 32],
        payload_len: 4096,
    };
    w.clear();
    w.write_pod(&vp);
    w.write_pod(&ack);
    w.write_pod(&pc);
    w.write_pod(&ae);
    w.write_pod(&hdr);
    let mut r_pod = BinReader::new(w.as_slice());
    assert_eq!(r_pod.read_pod::<VramPressureEvent>().unwrap(), vp);
    assert_eq!(r_pod.read_pod::<VramPressureAck>().unwrap(), ack);
    assert_eq!(r_pod.read_pod::<PresentCompleteEvent>().unwrap(), pc);
    assert_eq!(r_pod.read_pod::<AsyncErrorEventPayload>().unwrap(), ae);
    assert_eq!(r_pod.read_pod::<HeliosCacheBlobHeader>().unwrap(), hdr);
    r_pod.ensure_eof().unwrap();
}

#[test]
fn stream_framing_covers_empty_small_large_crc_and_tampered_headers() {
    let mut out = Vec::new();
    let mut buf = Vec::new();

    // 1. Empty payload
    write_stream_packet(&mut buf, OP_CTRL_PING, 0, 1, 7, &[], false).unwrap();
    let hdr = read_stream_packet(&mut Cursor::new(&buf), DEFAULT_PRE_AUTH_LIMIT, false, &mut out)
        .unwrap();
    assert_eq!(hdr.opcode, OP_CTRL_PING);
    assert_eq!(hdr.context_id, 7);
    assert!(out.is_empty());

    // 2. Large (>4096 stack coalesce threshold) payload with CRC
    let large: Vec<u8> = (0..10_000u32).map(|i| (i * 31) as u8).collect();
    buf.clear();
    write_stream_packet(&mut buf, OP_VK_WRITE_MEMORY_RANGE, 0, 2, 9, &large, true).unwrap();
    let hdr2 =
        read_stream_packet(&mut Cursor::new(&buf), DEFAULT_POST_AUTH_LIMIT, true, &mut out)
            .unwrap();
    assert_eq!(hdr2.seq_id, 2);
    assert_eq!(out, large);

    // 3. Corrupted payload fails CRC check
    let mut corrupt = buf.clone();
    corrupt[40] ^= 0xFF;
    assert!(matches!(
        read_stream_packet(&mut Cursor::new(&corrupt), DEFAULT_POST_AUTH_LIMIT, true, &mut out),
        Err(StreamReadError::Proto(ProtoError::StreamFraming(_)))
    ));

    // 4. enforce_crc rejects zero CRC packet
    buf.clear();
    write_stream_packet(&mut buf, OP_CTRL_PING, 0, 3, 0, b"hello", false).unwrap();
    assert!(matches!(
        read_stream_packet(&mut Cursor::new(&buf), DEFAULT_POST_AUTH_LIMIT, true, &mut out),
        Err(StreamReadError::Proto(ProtoError::StreamFraming(_)))
    ));

    // 5. Forged OP_NOP_PAD on wire rejected on read
    let bad_nop = HeliosPacketHeader::new_stream(OP_NOP_PAD, 0, 1, 0, 0, 0).to_le_bytes();
    assert!(matches!(
        read_stream_packet(&mut Cursor::new(&bad_nop), DEFAULT_POST_AUTH_LIMIT, false, &mut out),
        Err(StreamReadError::Proto(ProtoError::StreamFraming(_)))
    ));

    // 6. Forged FLAG_BULK_REF on wire rejected on read
    let bad_bulk =
        HeliosPacketHeader::new_stream(OP_CTRL_PING, FLAG_BULK_REF, 1, 0, 0, 0).to_le_bytes();
    assert!(matches!(
        read_stream_packet(&mut Cursor::new(&bad_bulk), DEFAULT_POST_AUTH_LIMIT, false, &mut out),
        Err(StreamReadError::Proto(ProtoError::StreamFraming(_)))
    ));

    // 7. Forged inconsistent total_len != payload_len + 32 rejected
    let mut bad_len = HeliosPacketHeader::new_stream(OP_CTRL_PING, 0, 1, 0, 4, 0);
    bad_len.total_len = 64;
    let bad_len_bytes = bad_len.to_le_bytes();
    assert!(matches!(
        read_stream_packet(&mut Cursor::new(&bad_len_bytes), DEFAULT_POST_AUTH_LIMIT, false, &mut out),
        Err(StreamReadError::Proto(ProtoError::StreamFraming(_)))
    ));
}

#[test]
fn lz4_stream_compression_roundtrips_all_match_modes_and_rejects_bombs() {
    // Below minimum size returns None
    assert!(compress_stream_payload(&[0u8; STREAM_COMPRESS_MIN_BYTES - 1]).is_none());

    // 1. Offset == 1 RLE run (zeros) with extended match length > 255
    let zeros = vec![0xAAu8; 8192];
    let c_zeros = compress_stream_payload(&zeros).expect("zeros must compress");
    assert!(c_zeros.len() < 128);
    let mut out = Vec::new();
    decompress_stream_payload(&c_zeros, 16_384, &mut out).unwrap();
    assert_eq!(out, zeros);

    // 2. Overlapping match (offset < match_len, e.g. 3-byte repeating pattern)
    let pattern: Vec<u8> = (0..12_000).map(|i| [0x12, 0x34, 0x56][i % 3]).collect();
    let c_pat = compress_stream_payload(&pattern).expect("3-byte repeat must compress");
    decompress_stream_payload(&c_pat, 16_384, &mut out).unwrap();
    assert_eq!(out, pattern);

    // 3. Mixed long literals (>255) + distant non-overlapping matches (offset >= match_len)
    let mut mixed = Vec::with_capacity(16_384);
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..600 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        mixed.push(s as u8);
    }
    let chunk: Vec<u8> = (0..512).map(|i| (i & 0xFF) as u8).collect();
    for _ in 0..20 {
        mixed.extend_from_slice(&chunk);
    }
    let c_mixed = compress_stream_payload(&mixed).expect("mixed data must compress");
    decompress_stream_payload(&c_mixed, 32_768, &mut out).unwrap();
    assert_eq!(out, mixed);

    // 4. High-entropy noise bails out cleanly
    let mut noise = vec![0u8; 4096];
    let mut st = 0xCAFE_BABE_1234_5678u64;
    for b in &mut noise {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        *b = st as u8;
    }
    assert!(compress_stream_payload(&noise).is_none());

    // 5. Malformed / bomb decompression checks
    assert!(matches!(
        decompress_stream_payload(&[1, 2, 3], 1024, &mut out),
        Err(ProtoError::UnexpectedEof { need: 4, have: 3 })
    ));
    // Bomb claiming 10 MiB when cap is 4 KiB
    let bomb = (10_000_000u32).to_le_bytes();
    assert!(matches!(
        decompress_stream_payload(&bomb, 4096, &mut out),
        Err(ProtoError::CapExceeded { .. })
    ));
    // Truncated extended literal length
    assert!(decompress_stream_payload(&[16, 0, 0, 0, 0xF0], 1024, &mut out).is_err());
    // Invalid offset == 0
    assert!(decompress_stream_payload(&[16, 0, 0, 0, 0x10, 0x41, 0x00, 0x00], 1024, &mut out)
        .is_err());
    // Offset > out.len()
    assert!(decompress_stream_payload(&[16, 0, 0, 0, 0x10, 0x41, 0x05, 0x00], 1024, &mut out)
        .is_err());
    // Size mismatch (header claims 16, stream produces 2)
    assert!(decompress_stream_payload(&[16, 0, 0, 0, 0x20, 0x41, 0x42], 1024, &mut out).is_err());
}

#[test]
fn hcmd_aligned_buf_error_paths_and_rt_records() {
    // AlignedBuf invariants
    let mut ab = AlignedBuf::with_byte_capacity(17);
    assert!(ab.is_empty());
    ab.extend_from_slice(&[]);
    assert!(ab.is_empty());
    ab.extend_from_slice(&[1, 2, 3]);
    assert_eq!(ab.len(), 3);
    ab.pad_to_8();
    assert_eq!(ab.len(), 8);
    assert_eq!(ab.as_bytes(), &[1, 2, 3, 0, 0, 0, 0, 0]);
    assert_eq!((ab.as_bytes().as_ptr() as usize) % 8, 0);

    // RecordBuilder write_bytes / write_u64 + RT records
    let mut cw = CmdStreamWriter::new(0);
    cw.mark_flag(HCMD_FLAG_DYNAMIC_RENDERING);
    cw.push_raw_record(cmd_op::END_RENDERING, 0, &[1, 2, 3]); // non-8-byte raw payload
    cw.push_record_with(cmd_op::BUILD_AS, 0, |rb| {
        rb.write_pod(&CmdBuildAsHeader {
            info_count: 1,
            total_geometries: 1,
            _pad: 0,
        });
        rb.write_pod_slice(&[CmdBuildAsInfoPod {
            ty: 1,
            flags: 0,
            mode: 0,
            geometry_count: 1,
            src_as: HeliosHandle::NULL,
            dst_as: HeliosHandle::pack(HandleType::AccelerationStructure, 0, 1, 1),
            scratch_data_addr: 0x8000,
            first_geometry: 0,
            _pad: 0,
        }]);
        rb.write_bytes(b"rt-meta");
    });
    cw.push_pod(
        cmd_op::COPY_AS,
        0,
        &CmdCopyAsArgs {
            src: HeliosHandle::pack(HandleType::AccelerationStructure, 0, 1, 1),
            dst: HeliosHandle::pack(HandleType::AccelerationStructure, 0, 1, 2),
            mode: 0,
            _pad: 0,
        },
    );
    assert_eq!(cw.cmd_count(), 3);
    let finished = cw.finish().to_vec();

    let mut aligned = AlignedBuf::new();
    aligned.copy_from_slice(&finished);
    let mut rd = CmdStreamReader::new(aligned.as_bytes()).unwrap();
    assert_eq!(rd.remaining_cmds(), 3);
    let (h1, _) = rd.next_record().unwrap().unwrap();
    assert_eq!(h1.opcode, cmd_op::END_RENDERING);
    assert_eq!(h1.payload_len, 3);
    let (h2, mut r2) = rd.next_record().unwrap().unwrap();
    assert_eq!(h2.opcode, cmd_op::BUILD_AS);
    assert_eq!(r2.read_pod::<CmdBuildAsHeader>().unwrap().info_count, 1);
    assert_eq!(r2.read_pod_slice::<CmdBuildAsInfoPod>(4).unwrap().len(), 1);
    assert_eq!(r2.read_bytes(64).unwrap(), b"rt-meta");
    let (h3, mut r3) = rd.next_record().unwrap().unwrap();
    assert_eq!(h3.opcode, cmd_op::COPY_AS);
    assert_eq!(r3.read_pod::<CmdCopyAsArgs>().unwrap().mode, 0);
    assert!(rd.next_record().unwrap().is_none());

    // Reader validation errors
    assert!(matches!(
        CmdStreamReader::new(&aligned.as_bytes()[..8]),
        Err(ProtoError::UnexpectedEof { .. })
    ));
    // Unaligned length
    assert!(matches!(
        CmdStreamReader::new(&aligned.as_bytes()[..20]),
        Err(ProtoError::Unaligned)
    ));
    // Bad magic
    let mut bad_magic = aligned.as_bytes().to_vec();
    bad_magic[0] = b'X';
    let mut ab_bad = AlignedBuf::new();
    ab_bad.copy_from_slice(&bad_magic);
    assert_eq!(
        CmdStreamReader::new(ab_bad.as_bytes()).err(),
        Some(ProtoError::InvalidMagic)
    );
    // Bad version
    let mut bad_ver = aligned.as_bytes().to_vec();
    bad_ver[4] = 99;
    ab_bad.copy_from_slice(&bad_ver);
    assert_eq!(
        CmdStreamReader::new(ab_bad.as_bytes()).err(),
        Some(ProtoError::UnsupportedVersion(99))
    );
    // Splice error paths
    let mut prim = CmdStreamWriter::new(0);
    assert!(prim.splice_secondary(&[0u8; 8]).is_err());
    assert!(prim.splice_secondary(&bad_magic).is_err());
    assert!(prim.splice_secondary(&bad_ver).is_err());
    let mut bad_len = finished.clone();
    bad_len[12] ^= 0x10;
    assert!(prim.splice_secondary(&bad_len).is_err());
}

#[test]
fn cuda_all_40_requests_and_9_responses_roundtrip_and_reject_unknown() {
    let reqs = vec![
        CudaRpcReq::Init { flags: 0 },
        CudaRpcReq::DeviceGetCount,
        CudaRpcReq::DeviceGetName { ordinal: 0 },
        CudaRpcReq::DeviceTotalMem { ordinal: 1 },
        CudaRpcReq::DeviceGetAttribute {
            ordinal: 0,
            attribute: 75,
        },
        CudaRpcReq::CtxCreate {
            ordinal: 0,
            flags: 4,
        },
        CudaRpcReq::CtxDestroy { ctx_id: 11 },
        CudaRpcReq::CtxSynchronize { ctx_id: 11 },
        CudaRpcReq::MemAlloc {
            ctx_id: 11,
            byte_size: 1 << 20,
        },
        CudaRpcReq::MemFree {
            ctx_id: 11,
            dptr: 0x10000,
        },
        CudaRpcReq::MemcpyHtoD {
            ctx_id: 11,
            dst_dptr: 0x10000,
            data: vec![1, 2, 3, 4],
        },
        CudaRpcReq::MemcpyDtoH {
            ctx_id: 11,
            src_dptr: 0x10000,
            byte_size: 4096,
        },
        CudaRpcReq::MemcpyDtoD {
            ctx_id: 11,
            dst_dptr: 0x20000,
            src_dptr: 0x10000,
            byte_size: 4096,
        },
        CudaRpcReq::MemsetD8 {
            ctx_id: 11,
            dst_dptr: 0x10000,
            value: 0x5A,
            count: 256,
        },
        CudaRpcReq::MemsetD32 {
            ctx_id: 11,
            dst_dptr: 0x10000,
            value: 0xDEAD_BEEF,
            count: 64,
        },
        CudaRpcReq::ModuleLoadData {
            ctx_id: 11,
            image: b"ptx-image".to_vec(),
        },
        CudaRpcReq::ModuleUnload {
            ctx_id: 11,
            module_id: 3,
        },
        CudaRpcReq::ModuleGetFunction {
            ctx_id: 11,
            module_id: 3,
            name: "vec_add".into(),
        },
        CudaRpcReq::LaunchKernel {
            ctx_id: 11,
            func_id: 4,
            grid_dim: [1, 2, 3],
            block_dim: [64, 1, 1],
            shared_mem_bytes: 512,
            stream_id: 9,
            params: vec![vec![1, 2, 3, 4]],
            extra_buffer: vec![5, 6, 7, 8],
        },
        CudaRpcReq::StreamCreate {
            ctx_id: 11,
            flags: 1,
        },
        CudaRpcReq::StreamDestroy {
            ctx_id: 11,
            stream_id: 9,
        },
        CudaRpcReq::StreamSynchronize {
            ctx_id: 11,
            stream_id: 9,
        },
        CudaRpcReq::EventCreate {
            ctx_id: 11,
            flags: 2,
        },
        CudaRpcReq::EventDestroy {
            ctx_id: 11,
            event_id: 5,
        },
        CudaRpcReq::EventRecord {
            ctx_id: 11,
            event_id: 5,
            stream_id: 9,
        },
        CudaRpcReq::EventSynchronize {
            ctx_id: 11,
            event_id: 5,
        },
        CudaRpcReq::MemGetInfo { ctx_id: 11 },
        CudaRpcReq::DeviceGetUuid { ordinal: 0 },
        CudaRpcReq::DeviceGetPciBusId { ordinal: 0 },
        CudaRpcReq::StreamWaitEvent {
            ctx_id: 11,
            stream_id: 9,
            event_id: 5,
            flags: 0,
        },
        CudaRpcReq::StreamQuery {
            ctx_id: 11,
            stream_id: 9,
        },
        CudaRpcReq::EventQuery {
            ctx_id: 11,
            event_id: 5,
        },
        CudaRpcReq::EventElapsedTime {
            ctx_id: 11,
            start_event_id: 5,
            end_event_id: 6,
        },
        CudaRpcReq::CtxGetLimit {
            ctx_id: 11,
            limit: 0,
        },
        CudaRpcReq::CtxSetLimit {
            ctx_id: 11,
            limit: 0,
            value: 8192,
        },
        CudaRpcReq::CtxGetStreamPriorityRange { ctx_id: 11 },
        CudaRpcReq::MemcpyHtoDAsync {
            ctx_id: 11,
            dst_dptr: 0x10000,
            stream_id: 9,
            data: vec![7, 8],
        },
        CudaRpcReq::MemcpyDtoHAsync {
            ctx_id: 11,
            src_dptr: 0x10000,
            stream_id: 9,
            byte_size: 1024,
        },
        CudaRpcReq::MemcpyDtoDAsync {
            ctx_id: 11,
            dst_dptr: 0x20000,
            src_dptr: 0x10000,
            stream_id: 9,
            byte_size: 1024,
        },
        CudaRpcReq::FuncGetParamInfo {
            ctx_id: 11,
            func_id: 4,
        },
    ];
    assert_eq!(reqs.len(), 40);
    let mut w = BinWriter::new();
    for req in &reqs {
        w.clear();
        req.encode(&mut w).unwrap();
        let mut r = BinReader::new(w.as_slice());
        assert_eq!(CudaRpcReq::decode(req.opcode(), &mut r).unwrap(), *req);
        r.ensure_eof().unwrap();
    }
    assert!(matches!(
        CudaRpcReq::decode(0x0AFF, &mut BinReader::new(&[])),
        Err(ProtoError::InvalidEnumValue {
            field: "CudaOpcode",
            ..
        })
    ));

    let resps = vec![
        CudaRpcResp::Status {
            cu_result: CUDA_SUCCESS,
        },
        CudaRpcResp::I32 {
            cu_result: CUDA_SUCCESS,
            value: -7,
        },
        CudaRpcResp::U64 {
            cu_result: CUDA_SUCCESS,
            value: 0x1234_5678_9ABC,
        },
        CudaRpcResp::MemInfo {
            cu_result: CUDA_SUCCESS,
            free_bytes: 100,
            total_bytes: 200,
        },
        CudaRpcResp::Name {
            cu_result: CUDA_SUCCESS,
            name: "RTX 4090".into(),
        },
        CudaRpcResp::Data {
            cu_result: CUDA_SUCCESS,
            data: vec![9, 8, 7],
        },
        CudaRpcResp::F32 {
            cu_result: CUDA_SUCCESS,
            value: 1.5,
        },
        CudaRpcResp::I32Pair {
            cu_result: CUDA_SUCCESS,
            a: -5,
            b: 0,
        },
        CudaRpcResp::ParamInfo {
            cu_result: CUDA_SUCCESS,
            offsets: vec![0, 8, 16],
            sizes: vec![8, 8, 4],
        },
    ];
    for resp in &resps {
        w.clear();
        resp.encode(&mut w).unwrap();
        let mut r = BinReader::new(w.as_slice());
        assert_eq!(CudaRpcResp::decode(&mut r).unwrap(), *resp);
        r.ensure_eof().unwrap();
    }
    assert!(matches!(
        CudaRpcResp::decode(&mut BinReader::new(&[99, 0, 0, 0, 0])),
        Err(ProtoError::InvalidEnumValue {
            field: "CudaRpcResp",
            value: 99
        })
    ));
}

#[test]
fn vulkan_control_core_views_pipelines_queries_sparse_and_wsi_roundtrip() {
    let h1 = HeliosHandle::pack(HandleType::Device, 0, 1, 1);
    let h2 = HeliosHandle::pack(HandleType::Buffer, 0, 1, 2);
    let h3 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 3);
    let h4 = HeliosHandle::pack(HandleType::Image, 0, 1, 4);
    let h5 = HeliosHandle::pack(HandleType::ImageView, 0, 1, 5);
    let h6 = HeliosHandle::pack(HandleType::Sampler, 0, 1, 6);
    let h7 = HeliosHandle::pack(HandleType::Semaphore, 0, 1, 7);
    let h8 = HeliosHandle::pack(HandleType::Fence, 0, 1, 8);
    let mut w = BinWriter::new();

    // Control codecs
    assert_eq!(ClientKind::try_from(1).unwrap(), ClientKind::GpuGuest);
    assert_eq!(ClientKind::try_from(2).unwrap(), ClientKind::Viewer);
    assert!(ClientKind::try_from(3).is_err());
    assert!(!verify_auth_ticket(b"k", "vm", "jti", 1, "not-valid-hex!"));

    let ack = AuthAckResp {
        accepted: true,
        active_features: 0x3,
        error_code: 0,
        message: "ok".into(),
    };
    ack.encode(&mut w).unwrap();
    assert_eq!(AuthAckResp::decode(&mut BinReader::new(w.as_slice())).unwrap(), ack);

    let ctx_req = CreateContextReq {
        app_name: "blender".into(),
        api_version: (1 << 22) | (3 << 12),
    };
    w.clear();
    ctx_req.encode(&mut w).unwrap();
    assert_eq!(CreateContextReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), ctx_req);

    // Core codecs + backward compat
    let dev_req = CreateDeviceReq {
        device_handle: h1,
        physical_device_index: 0,
        enabled_extensions: vec!["VK_KHR_swapchain".into()],
        queue_families: vec![(0, 2), (2, 1)],
        request_bda: true,
    };
    w.clear();
    dev_req.encode(&mut w).unwrap();
    assert_eq!(CreateDeviceReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), dev_req);

    let dev_resp = CreateDeviceResp {
        vk_result: 0,
        coherent_shm_active: true,
        super_slab_size: 16 << 20,
        super_slab_count: 8,
        bda_active: true,
        buffer_req_table: BufferMemoryReqTable::default(),
    };
    w.clear();
    dev_resp.encode(&mut w).unwrap();
    assert_eq!(CreateDeviceResp::decode(&mut BinReader::new(w.as_slice())).unwrap(), dev_resp);

    let buf_req = CreateBufferReq {
        buffer_handle: h2,
        flags: 1,
        size: 65536,
        usage: 0x30,
        sharing_mode: 1,
        queue_family_indices: vec![0, 2],
        usage2: 0x1_0000_0030,
    };
    w.clear();
    buf_req.encode(&mut w);
    assert_eq!(CreateBufferReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), buf_req);
    // Legacy CreateBufferReq without queue_family_indices / usage2 (28 bytes)
    let legacy_buf = CreateBufferReq::decode(&mut BinReader::new(&w.as_slice()[..28])).unwrap();
    assert!(legacy_buf.queue_family_indices.is_empty());
    assert_eq!(legacy_buf.usage2, 0);

    let img_req = CreateImageReq {
        image_handle: h4,
        flags: 8,
        image_type: 1,
        format: 44,
        width: 1024,
        height: 1024,
        depth: 1,
        mip_levels: 4,
        array_layers: 2,
        samples: 1,
        tiling: 0,
        usage: 0x1F,
        initial_layout: 0,
        sharing_mode: 1,
        queue_family_indices: vec![0, 1],
        view_formats: vec![44, 50],
        stencil_usage: 0x20,
    };
    w.clear();
    img_req.encode(&mut w);
    assert_eq!(CreateImageReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), img_req);
    // Legacy CreateImageReq (first 56 bytes before sharing_mode)
    let legacy_img = CreateImageReq::decode(&mut BinReader::new(&w.as_slice()[..56])).unwrap();
    assert_eq!(legacy_img.sharing_mode, 0);
    assert!(legacy_img.view_formats.is_empty());

    let raw_hdr_test = {
        let mut raw = Vec::new();
        ReadMemoryRangeResp::write_raw_header(&mut raw, 0, 4);
        raw.extend_from_slice(&[10, 20, 30, 40]);
        ReadMemoryRangeResp::decode(&mut BinReader::new(&raw)).unwrap()
    };
    assert_eq!(raw_hdr_test.vk_result, 0);
    assert_eq!(raw_hdr_test.data, vec![10, 20, 30, 40]);

    let bind_req = BindMemoryBatchReq {
        binds: vec![BindMemoryEntry {
            resource_handle: h2,
            memory_handle: h3,
            memory_offset: 4096,
        }],
    };
    w.clear();
    bind_req.encode(&mut w).unwrap();
    assert_eq!(BindMemoryBatchReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), bind_req);

    let qsub = QueueSubmit2Req {
        queue_family_index: 0,
        queue_index: 0,
        fence_handle: h8,
        fence_signal_epoch: 77,
        wait_semaphores: vec![SemaphoreSubmitDesc {
            semaphore_handle: h7,
            value: 3,
            stage_mask: 0x400,
        }],
        signal_semaphores: vec![SemaphoreSubmitDesc {
            semaphore_handle: h7,
            value: 4,
            stage_mask: 0x800,
        }],
        cmd_streams: vec![vec![0xAA; 16]],
    };
    w.clear();
    qsub.encode(&mut w).unwrap();
    assert_eq!(QueueSubmit2Req::decode(&mut BinReader::new(w.as_slice())).unwrap(), qsub);

    // Views + Sampler (with custom border & swizzle + legacy compat)
    let iv = CreateImageViewReq {
        view_handle: h5,
        flags: 0,
        image_handle: h4,
        view_type: 1,
        format: 44,
        components: [0, 1, 2, 3],
        aspect_mask: 1,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        usage: 0x10,
        min_lod: 1.5,
    };
    w.clear();
    iv.encode(&mut w);
    assert_eq!(CreateImageViewReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), iv);
    let iv_legacy = CreateImageViewReq::decode(&mut BinReader::new(&w.as_slice()[..w.len() - 8])).unwrap();
    assert_eq!(iv_legacy.usage, 0);
    assert_eq!(iv_legacy.min_lod, 0.0);

    let samp = CreateSamplerReq {
        sampler_handle: h6,
        anisotropy_enable: true,
        max_anisotropy: 16.0,
        has_custom_border_color: true,
        custom_border_color: [1, 2, 3, 4],
        custom_border_format: 44,
        reduction_mode: 2,
        has_border_swizzle: true,
        border_swizzle: [3, 2, 1, 0],
        border_swizzle_srgb: true,
        ..Default::default()
    };
    w.clear();
    samp.encode(&mut w);
    assert_eq!(CreateSamplerReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), samp);

    // Pipeline cache & compute pipeline & framebuffer
    let pc_req = CreatePipelineCacheReq {
        cache_handle: HeliosHandle::pack(HandleType::PipelineCache, 0, 1, 1),
        flags: 0,
        has_initial_data: true,
        initial_data_sha256: [0x77; 32],
    };
    w.clear();
    pc_req.encode(&mut w);
    assert_eq!(CreatePipelineCacheReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), pc_req);
    let pc_legacy = CreatePipelineCacheReq::decode(&mut BinReader::new(&w.as_slice()[..12])).unwrap();
    assert!(!pc_legacy.has_initial_data);

    let gpcd_req = GetPipelineCacheDataReq {
        cache_handle: pc_req.cache_handle,
        max_bytes: 0,
        size_only: true,
    };
    w.clear();
    gpcd_req.encode(&mut w);
    assert_eq!(
        GetPipelineCacheDataReq::decode(&mut BinReader::new(w.as_slice())).unwrap(),
        gpcd_req
    );
    let gpcd_legacy =
        GetPipelineCacheDataReq::decode(&mut BinReader::new(&w.as_slice()[..12])).unwrap();
    assert!(gpcd_legacy.size_only);

    let cp_req = CreateComputePipelinesReq {
        pipeline_cache: pc_req.cache_handle,
        pipelines: vec![ComputePipelineDesc {
            pipeline_handle: HeliosHandle::pack(HandleType::Pipeline, 0, 1, 9),
            flags: 1,
            stage: PipelineShaderStageDesc {
                stage: 0x20,
                module: HeliosHandle::pack(HandleType::ShaderModule, 0, 1, 2),
                entry_name: "comp_main".into(),
                spec_map_entries: vec![SpecializationMapEntryDesc {
                    constant_id: 0,
                    offset: 0,
                    size: 4,
                }],
                spec_data: vec![1, 0, 0, 0],
                required_subgroup_size: 32,
                ..Default::default()
            },
            layout: HeliosHandle::pack(HandleType::PipelineLayout, 0, 1, 3),
            flags2: 0x100,
        }],
    };
    w.clear();
    cp_req.encode(&mut w).unwrap();
    assert_eq!(
        CreateComputePipelinesReq::decode(&mut BinReader::new(w.as_slice())).unwrap(),
        cp_req
    );

    // Queries, sync, calibrated timestamps
    let qpr = GetQueryPoolResultsReq {
        query_pool_handle: HeliosHandle::pack(HandleType::QueryPool, 0, 1, 1),
        first_query: 0,
        query_count: 8,
        data_size: 64,
        stride: 8,
        flags: 5,
    };
    w.clear();
    qpr.encode(&mut w);
    assert_eq!(GetQueryPoolResultsReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), qpr);

    let ws_req = WaitSemaphoresReq {
        flags: 1,
        semaphores: vec![h7],
        values: vec![42],
        timeout_ns: 1_000_000,
    };
    w.clear();
    ws_req.encode(&mut w).unwrap();
    assert_eq!(WaitSemaphoresReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), ws_req);

    let ct_resp = GetCalibratedTimestampsResp {
        vk_result: 0,
        timestamps: vec![100, 200],
        max_deviation: 15,
    };
    w.clear();
    ct_resp.encode(&mut w).unwrap();
    assert_eq!(
        GetCalibratedTimestampsResp::decode(&mut BinReader::new(w.as_slice())).unwrap(),
        ct_resp
    );

    // Sparse bind
    let sparse_req = QueueBindSparseReq {
        queue_family_index: 0,
        queue_index: 0,
        fence_handle: h8,
        fence_signal_epoch: 5,
        batches: vec![BindSparseBatchDesc {
            wait_semaphores: vec![SemaphoreSubmitDesc {
                semaphore_handle: h7,
                value: 1,
                stage_mask: 0,
            }],
            signal_semaphores: vec![],
            buffer_binds: vec![SparseBufferMemoryBindInfoDesc {
                buffer: h2,
                binds: vec![SparseMemoryBindDesc {
                    resource_offset: 0,
                    size: 65536,
                    memory: h3,
                    memory_offset: 0,
                    flags: 0,
                }],
            }],
            image_opaque_binds: vec![SparseImageOpaqueMemoryBindInfoDesc {
                image: h4,
                binds: vec![SparseMemoryBindDesc::default()],
            }],
            image_binds: vec![SparseImageMemoryBindInfoDesc {
                image: h4,
                binds: vec![SparseImageMemoryBindDesc {
                    aspect_mask: 1,
                    mip_level: 0,
                    array_layer: 0,
                    offset: [0, 0, 0],
                    extent: [64, 64, 1],
                    memory: h3,
                    memory_offset: 65536,
                    flags: 0,
                }],
            }],
        }],
    };
    w.clear();
    sparse_req.encode(&mut w).unwrap();
    assert_eq!(
        QueueBindSparseReq::decode(&mut BinReader::new(w.as_slice())).unwrap(),
        sparse_req
    );

    // WSI cursor & PresentMode & wait
    assert_eq!(PresentMode::try_from(0).unwrap(), PresentMode::DirectZeroCopy);
    assert_eq!(PresentMode::try_from(1).unwrap(), PresentMode::ReadbackShm);
    assert_eq!(PresentMode::try_from(2).unwrap(), PresentMode::ReadbackStream);
    assert!(PresentMode::try_from(3).is_err());

    let cursor = WsiSetCursorReq {
        swapchain_handle: HeliosHandle::pack(HandleType::Swapchain, 0, 1, 1),
        visible: true,
        width: 2,
        height: 2,
        hotspot_x: 1,
        hotspot_y: 1,
        rgba: vec![0xFF; 16],
    };
    w.clear();
    cursor.encode(&mut w).unwrap();
    assert_eq!(WsiSetCursorReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), cursor);

    // WsiWaitForPresentReq + WsiAcquireSyncReq + WsiPresentReq
    let pres = WsiPresentReq {
        swapchain_handle: cursor.swapchain_handle,
        queue_family_index: 0,
        queue_index: 0,
        image_index: 1,
        mode: PresentMode::ReadbackShm,
        flags: WSI_PRESENT_FLAG_ALLOW_RLE4 | WSI_PRESENT_FLAG_ALLOW_SHM_DELTA,
        present_id: 99,
        guest_submit_ns: 123456,
        readback_buffer_handle: h2,
        wait_semaphores: vec![h7],
    };
    w.clear();
    pres.encode(&mut w).unwrap();
    assert_eq!(WsiPresentReq::decode(&mut BinReader::new(w.as_slice())).unwrap(), pres);
}

#[test]
fn capabilities_subsnapshots_and_buffer_req_table_edge_cases() {
    let snap = PhysicalDeviceSnapshot {
        api_version: (1 << 22) | (3 << 12) | 280,
        vendor_id: 0x10DE,
        device_id: 0x2684,
        device_name: "Helios Virtual GPU".into(),
        driver_name: "NVIDIA".into(),
        driver_info: "570.124".into(),
        has_core_feature_bits: true,
        features10_bits: f10_bit::ROBUST_BUFFER_ACCESS | f10_bit::SPARSE_BINDING,
        features11_bits: f11_bit::MULTIVIEW | f11_bit::SHADER_DRAW_PARAMETERS,
        features12_bits: f12_bit::TIMELINE_SEMAPHORE | f12_bit::BUFFER_DEVICE_ADDRESS,
        features13_bits: f13_bit::DYNAMIC_RENDERING | f13_bit::SYNCHRONIZATION2,
        ext_features: HostExtensionFeaturesSnapshot {
            eds2: true,
            eds3_mask: eds3_bit::POLYGON_MODE | eds3_bit::COLOR_BLEND_ENABLE,
            maintenance5: true,
            maintenance6: true,
            mesh_shader: true,
            calibrated_timestamps: true,
            ..Default::default()
        },
        sparse_properties: SparsePropertiesSnapshot {
            residency_standard_2d_block_shape: true,
            residency_non_resident_strict: true,
            ..Default::default()
        },
        subgroup_properties: SubgroupPropertiesSnapshot {
            subgroup_size: 32,
            supported_stages: 0x3F,
            supported_operations: 0xFF,
            quad_operations_in_all_stages: true,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: 0x20,
        },
        float_controls_properties: FloatControlsPropertiesSnapshot {
            denorm_behavior_independence: 2,
            rounding_mode_independence: 2,
            flags: 0x7FFF,
        },
        conservative_rasterization_properties: ConservativeRasterizationPropertiesSnapshot {
            primitive_overestimation_size: 0.0,
            max_extra_primitive_overestimation_size: 0.75,
            extra_primitive_overestimation_size_granularity: 0.25,
            flags: 0x3F,
        },
        fragment_shading_rate_properties: FragmentShadingRatePropertiesSnapshot {
            min_attachment_texel_size: [16, 16],
            max_attachment_texel_size: [16, 16],
            max_attachment_texel_size_aspect_ratio: 1,
            max_fragment_size: [4, 4],
            max_fragment_size_aspect_ratio: 2,
            max_coverage_samples: 16,
            max_rasterization_samples: 8,
            flags: 0x3FF,
            supported_rates: vec![FragmentShadingRateEntry {
                sample_counts: 1,
                width: 2,
                height: 2,
            }],
        },
        mesh_shader_properties: MeshShaderPropertiesSnapshot {
            max_task_work_group_total_count: 1 << 22,
            max_task_work_group_count: [65535, 65535, 65535],
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            pref_flags: 0xF,
            ..Default::default()
        },
        sparse_image_format_properties: vec![SparseImageFormatEntry {
            format: 37,
            image_type: 1,
            samples: 1,
            properties: vec![SparseImageFormatPropsDesc {
                aspect_mask: 1,
                image_granularity: [128, 128, 1],
                flags: 0,
            }],
        }],
        calibrateable_time_domains: vec![0, 1],
        dynamic_primitive_topology_unrestricted: true,
        ..Default::default()
    };
    let mut w = BinWriter::new();
    snap.encode(&mut w).unwrap();
    let mut r = BinReader::new(w.as_slice());
    assert_eq!(PhysicalDeviceSnapshot::decode(&mut r).unwrap(), snap);
    r.ensure_eof().unwrap();

    // BufferMemoryReqTable edge cases: non-power-of-two alignment -> None, disjoint memory_type_bits -> None, size 0 -> clamped to granularity
    let table = BufferMemoryReqTable {
        entries: vec![
            BufferMemoryReqEntry {
                usage_mask: 0x1,
                alignment: 256,
                size_granularity: 64,
                memory_type_bits: 0b001,
                sync_fallback: false,
            },
            BufferMemoryReqEntry {
                usage_mask: 0x2,
                alignment: 128,
                size_granularity: 128,
                memory_type_bits: 0b010,
                sync_fallback: false,
            },
            BufferMemoryReqEntry {
                usage_mask: 0x4,
                alignment: 300, // non-power-of-two!
                size_granularity: 64,
                memory_type_bits: 0b111,
                sync_fallback: false,
            },
        ],
        max_coherent_buffer_alignment: 256,
        min_memory_map_alignment: 64,
    };
    assert_eq!(table.lookup_local(0x1, 0), Some((64, 256, 0b001)));
    assert_eq!(table.lookup_local(0x3, 100), None); // combined_bits == 0
    assert_eq!(table.lookup_local(0x4, 100), None); // non-power-of-two alignment
}
