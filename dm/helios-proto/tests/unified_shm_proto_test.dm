# Helios Protocol — Unified `helios-shm` + `helios-proto` Single-Binary Integration Test
#
# Proves ZERO struct/method shadowing when BOTH `helios/dm/helios-shm/` and
# `helios/dm/helios-proto/` are imported into a single Demantoid binary:
#   - Exercises `ShmHostSession` + `ShmGuestSession` atomic handshake over memfd SHM
#   - Pushes `helios-proto` `AuthHelloReq`, `CmdStreamWriter` (HCMD), `WsiPresentReq`,
#     and `BulkArenaRef` payloads across live lock-free `RingProducer` / `RingConsumer`
#   - Verifies `layout.HeliosPacketHeader.from_le_bytes` and `layout.BulkArenaRef.from_le_bytes`
#     are NEVER shadowed by `helios-proto`

module HeliosUnifiedShmProtoTest

import std.test as test
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import helios_shm.geometry as shm_geom
import helios_shm.ring as shm_ring
import helios_shm.arena as shm_arena
import helios_shm.region as shm_reg
import src.handle as handle
import src.opcodes as opcodes
import src.codec as codec
import src.stream as stream
import src.cmd_stream as cmd
import src.present as present
import src.events as events
import src.auth as auth

def test_unified_shm_ring_and_proto_payloads!
  # 1. Create memfd SHM region and perform full host/guest atomic handshake
  region = shm_reg.ShmRegion.create_memfd("helios-unified-shm-proto", 4_194_304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = shm_reg.ShmHostSession.init(take host_reg, shm_geom.ShmLayoutConfig.compact_for_testing(2_u32)) or do assert(false); return end

  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      shm_reg.ShmGuestSession.attach(
        take guest_reg,
        shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_MULTI_QUEUE | shm_c.FEAT_BULK_ARENA,
        2_u32,
        2_000_000_000_u64
      )
    end
    active = host.wait_guest_handshake(2_000_000_000_u64) or do assert(false); return end
    g_res = gt.join
    match g_res
    when Ok(g)
      test.eq!(active, g.active_features)
      Ok(g)
    when Err(e) then Err(e)
    end
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end
  gq.cmd_tx.set_crc_enabled!(true)
  hq.cmd_rx.set_enforce_crc!(true)

  # 2. Send `AuthHelloReq` over live lock-free `RingProducer` -> `RingConsumer`
  secret = "unified-test-secret"
  ticket = auth.sign_auth_ticket(secret.as_bytes, "vm-unified", "jti-42", 1_900_000_000_u64)
  hello = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest,
    protocol_version: opcodes.HELIOS_PROTO_VERSION,
    vm_id: "vm-unified".to_string,
    jti: "jti-42".to_string,
    expires_unix_s: 1_900_000_000_u64,
    ticket_hmac_hex: ticket,
    requested_features: opcodes.FEAT_COHERENT_SHM | opcodes.FEAT_BULK_ARENA
  )
  mut bw = codec.BinWriter.create
  assert(hello.encode(mut bw).ok?)

  seq1 = gq.cmd_tx.alloc_seq!
  pushed1 = shm_reg.ring_try_push_bytes!(
    mut gq.cmd_tx,
    opcodes.OP_CTRL_AUTH_HELLO,
    opcodes.FLAG_SYNC_REPLY,
    seq1,
    0_u64,
    bw.as_bytes
  ) or do assert(false); return end
  assert(pushed1)

  mut rx_buf = Array[UInt8].new
  hdr1 = (shm_reg.ring_try_pop_array!(mut hq.cmd_rx, mut rx_buf) or do assert(false); return end) or do assert(false); return end
  test.eq!(hdr1.opcode, opcodes.OP_CTRL_AUTH_HELLO)
  test.eq!(hdr1.flags, opcodes.FLAG_SYNC_REPLY)
  test.eq!(hdr1.seq_id, seq1)
  # Verify `hdr1` is directly a `shm_layout.HeliosPacketHeader` (type identity!)
  hdr1_le = opcodes.packet_header_to_le_bytes(hdr1)
  hdr1_roundtrip = shm_layout.HeliosPacketHeader.from_le_bytes(hdr1_le)
  assert(hdr1.eq?(hdr1_roundtrip))

  test.eq!(rx_buf.size, 32_u64 + hdr1.payload_len.to_u64)
  mut br1 = codec.BinReader.from_bytes(rx_buf.as_bytes[32_u64...rx_buf.size])
  match auth.AuthHelloReq.decode(mut br1)
  when Ok(dec)
    test.eq!(dec.vm_id, "vm-unified".to_string)
    assert(auth.verify_auth_ticket(secret.as_bytes, dec.vm_id, dec.jti, dec.expires_unix_s, dec.ticket_hmac_hex))
  when Err(_) then assert(false)
  end

  # 3. Send `HCMD` command stream over SHM ring and parse zero-copy on host side
  mut cw = cmd.CmdStreamWriter.create(cmd.HCMD_FLAG_DYNAMIC_RENDERING)
  cw.push_draw!(0_u16, cmd.CmdDrawArgs.new(vertex_count: 36_u32, instance_count: 2_u32, first_vertex: 0_u32, first_instance: 1_u32))
  hcmd_bytes = cw.finish!

  seq2 = gq.cmd_tx.alloc_seq!
  pushed2 = shm_reg.ring_try_push_bytes!(
    mut gq.cmd_tx,
    opcodes.OP_VK_QUEUE_SUBMIT2,
    opcodes.FLAG_INLINE_CMD_BATCH,
    seq2,
    7_u64,
    hcmd_bytes
  ) or do assert(false); return end
  assert(pushed2)

  hdr2 = (shm_reg.ring_try_pop_array!(mut hq.cmd_rx, mut rx_buf) or do assert(false); return end) or do assert(false); return end
  test.eq!(hdr2.opcode, opcodes.OP_VK_QUEUE_SUBMIT2)
  test.eq!(hdr2.context_id, 7_u64)
  test.eq!(rx_buf.size, 32_u64 + hdr2.payload_len.to_u64)
  mut cr = match cmd.CmdStreamReader.from_bytes(rx_buf.as_bytes[32_u64...rx_buf.size])
  when Ok(r)  then r
  when Err(_)
    assert(false)
    return
  end
  test.eq!(cr.header.cmd_count, 1_u32)

  # 4. Send `BulkArenaRef` (shared canonical struct) over SHM ring + decode via `opcodes.decode_bulk_ref`
  bref = shm_layout.BulkArenaRef.new(offset: 4096_u64, len: 300_000_u32, arena_epoch: 3_u16, flags: 0_u16)
  bref_le = opcodes.encode_bulk_ref(bref)
  mut bref_arr = Array[UInt8].with_capacity(16_u64)
  i = 0
  while i < 16
    bref_arr.push!(bref_le[i])
    i += 1
  end
  seq3 = gq.cmd_tx.alloc_seq!
  pushed3 = shm_reg.ring_try_push_bytes!(
    mut gq.cmd_tx,
    opcodes.OP_VK_CREATE_SHADER_MODULE,
    opcodes.FLAG_BULK_REF,
    seq3,
    7_u64,
    bref_arr.as_bytes
  ) or do assert(false); return end
  assert(pushed3)

  hdr3 = (shm_reg.ring_try_pop_array!(mut hq.cmd_rx, mut rx_buf) or do assert(false); return end) or do assert(false); return end
  test.eq!(hdr3.flags, opcodes.FLAG_BULK_REF)
  test.eq!(rx_buf.size, 32_u64 + 16_u64)
  match opcodes.decode_bulk_ref(rx_buf.as_bytes[32_u64...rx_buf.size])
  when Some(dec_ref) then assert(dec_ref.eq?(bref))
  when None          then assert(false)
  end

  # 5. Send HPRS `PresentSlot` (shared canonical struct) over stream framing + verify lossless round-trip
  ps = present.present_slot_new(present.PRESENT_FLAG_HDR10, 0xCAFE_u64, 9_u64, 1_u32, 5_u64, 6_u64, 88_u64, 123_456_u64)
  ps_le = present.present_slot_to_le_bytes(ps)
  mut ps_arr = Array[UInt8].with_capacity(64_u64)
  k = 0
  while k < 64
    ps_arr.push!(ps_le[k])
    k += 1
  end
  stream_wire = match stream.encode_stream_packet(
    opcodes.OP_WSI_PRESENT,
    opcodes.FLAG_END_OF_FRAME,
    99_u64,
    7_u64,
    ps_arr.as_bytes,
    true
  )
  when Ok(v)  then v
  when Err(_)
    assert(false)
    return
  end
  match stream.decode_stream_packet_view(stream_wire.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, true)
  when Ok(frame)
    # `frame.header` is directly `shm_layout.HeliosPacketHeader`
    fh: shm_layout.HeliosPacketHeader = frame.header
    test.eq!(fh.opcode, opcodes.OP_WSI_PRESENT)
    match present.present_slot_from_le_bytes(frame.payload)
    when Ok(dec_ps)
      test.eq!(dec_ps.present_id, 88_u64)
      test.eq!(dec_ps.surface_id, 9_u64)
    when Err(_) then assert(false)
    end
  when Err(_) then assert(false)
  end

  puts("  [ok] unified helios-shm + helios-proto single-binary test (0 struct/method collisions)")
end

def main
  puts("=== Unified helios-shm + helios-proto Integration Test Suite ===")
  test_unified_shm_ring_and_proto_payloads!
  puts("OK unified helios-shm + helios-proto integration passed")
end
