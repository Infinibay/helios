# Helios Protocol — Package Entrypoint & Cross-Layer Protocol Verification Theorems
# Owns:    Cross-module protocol proofs locked in helios-proto/specs.lock
# Flow:    dm verify --check-lock specs.lock src/main.dm -> all helios-proto submodules
# Failure: self-check exits non-zero on any C-ABI size or wire round-trip mismatch
# Debug:   `dm verify --audit-specs src/main.dm` audits all verified contracts

module HeliosProtoMain

import helios_shm.layout as shm_layout
import handle as handle
import opcodes as opcodes
import codec as codec
import stream as stream
import cmd_stream as cmd_stream
import present as present
import events as events
import auth as auth
import debug_trace as debug_trace

# ============================================================================
# Cross-Layer Formally Verified Protocol Invariant Theorems
# ============================================================================

# 1. Generational Handle round-trip: packing valid fields produces a non-null handle
#    that validates against the same (ty, dev) and recovers exact (slot, gen).
pub verified total def proto_handle_roundtrip_valid?(ty: UInt64, dev: UInt64, gen: UInt64, slot: UInt64) -> res: Bool
  requires ty >= 1 && ty <= 32
  requires dev <= 255
  requires gen >= 1 && gen <= 65535
  requires slot <= 4294967295
  ensures  res == true

  raw = handle.pack_handle_raw(ty, dev, gen, slot)
  handle.handle_raw_valid?(raw, ty, dev) &&
    handle.unpack_handle_generation(raw) == gen &&
    handle.unpack_handle_slot_index(raw) == slot
end

# 2. Generational Handle wrap safety across `n` allocations (loop invariant + decreases):
#    generation stays strictly in 1..=65535 and never collides with 0 (VK_NULL_HANDLE).
pub verified total def proto_handle_gen_cycle_safe(start_gen: UInt16, steps: UInt64) -> res: UInt16
  requires start_gen >= 1_u16
  requires steps <= 131072
  ensures  res >= 1_u16 && res <= 65535_u16

  mut g = start_gen
  mut left = steps
  while left > 0_u64
    invariant g >= 1_u16 && g <= 65535_u16
    invariant left <= steps
    decreases left

    g = handle.next_generation(g)
    left -= 1_u64
  end
  g
end

# 3. Stream packet frame header invariants: any valid stream opcode + non-bulk flags +
#    bounded payload yields a header that passes `stream_header_valid?` with exact size.
pub verified total def proto_stream_frame_consistent?(opcode: UInt16, flags: UInt16, payload_len: UInt64, max_cap: UInt64) -> res: Bool
  requires opcode != 0_u16
  requires (flags & 2_u16) == 0_u16
  requires max_cap >= 32 && max_cap <= 67108864
  requires payload_len <= max_cap - 32
  ensures  res == true

  total = stream.stream_wire_frame_len(payload_len)
  opcodes.stream_header_valid?(total, payload_len, opcode, flags, max_cap)
end

# 4. SHM packet framing alignment: SHM total length is 8-byte aligned and covers 32B header + payload.
pub verified total def proto_shm_frame_aligned?(payload_len: UInt64) -> res: Bool
  requires payload_len <= 67108832
  ensures  res == true

  total = opcodes.shm_packet_total_len(payload_len)
  (total % 8_u64) == 0_u64 && total >= 32_u64 + payload_len && total <= 32_u64 + payload_len + 7_u64
end

# 5. Opcode domain disjointness: every known non-pad opcode is allowed on stream transports,
#    and OP_NOP_PAD (0x0000) is strictly forbidden on streams.
pub verified total def proto_opcode_stream_policy(op: UInt16) -> res: Bool
  ensures (op == 0_u16 ==> res == false)
  ensures ((op >= 0x0001_u16 && op <= 0x0007_u16) ==> res == true)
  ensures ((op >= 0x0100_u16 && op <= 0x023F_u16) ==> res == true)
  ensures ((op >= 0x0801_u16 && op <= 0x0806_u16) ==> res == true)
  ensures ((op >= 0x0901_u16 && op <= 0x0905_u16) ==> res == true)
  ensures ((op >= 0x0A01_u16 && op <= 0x0A28_u16) ==> res == true)

  opcodes.opcode_allowed_on_stream?(op)
end

# 6. HCMD command stream cursor traversal across `count` padded records (loop invariant + decreases):
#    proves preserved 8-byte alignment, strict forward progress, and overflow-free total byte bounds.
pub verified total def proto_hcmd_batch_bytes(count: UInt64, rec_payload: UInt64) -> res: UInt64
  requires count <= 4096
  requires rec_payload <= 4096
  ensures  res >= 16 + count * 8
  ensures  res <= 16 + count * 4104
  ensures  (res % 8) == 0

  step = 8_u64 + rec_payload + cmd_stream.hcmd_pad_bytes_8(rec_payload)
  mut pos = 16_u64
  mut i = 0_u64
  while i < count
    invariant i <= count
    invariant pos >= 16 + i * 8
    invariant pos <= 16 + i * 4104
    invariant (pos % 8) == 0
    decreases count - i

    pos += step
    i += 1_u64
  end
  pos
end

# 7. HPRS Present IPC wire length + cursor RGBA bounds invariant:
#    every valid HPRS message type maps to a positive 8-byte-aligned wire size (24..=168 B).
pub verified total def proto_hprs_wire_aligned?(msg_type: UInt16, flags: UInt16) -> res: Bool
  requires present.hprs_msg_type_valid?(msg_type)
  ensures  res == true

  wire_len = present.hprs_expected_wire_len(msg_type, flags)
  wire_len >= 24_u64 && wire_len <= 168_u64 && (wire_len % 8_u64) == 0_u64
end

# 8. Codec anti-zip-bomb & buffer advancement safety:
#    capped allocation hint never exceeds input remaining bytes or hard cap.
pub verified total def proto_codec_zip_bomb_bounded?(count: UInt64, remaining: UInt64, max_cap: UInt64) -> res: Bool
  requires count <= max_cap
  ensures  res == true

  match codec.capped_alloc_hint(count, remaining, max_cap)
  when Some(hint) then hint <= count && hint <= remaining && hint <= max_cap
  when None       then false
  end
end

# 9. Auth protocol version round-trip & feature negotiation monotonicity:
#    packed (major, minor) unpacks losslessly and negotiated features are a subset of both masks.
pub verified total def proto_auth_version_and_features_ok?(major: UInt64, minor: UInt64, req_f: UInt64, sup_f: UInt64) -> res: Bool
  requires major <= 65535 && minor <= 65535
  ensures  res == true

  v = auth.proto_version_pack(major, minor)
  neg = auth.negotiate_features(req_f, sup_f)
  auth.proto_version_major(v) == major &&
    auth.proto_version_minor(v) == minor &&
    neg <= req_f && neg <= sup_f
end

# 10. Event cache header + payload length overflow safety.
pub verified total def proto_cache_blob_bounds_ok?(payload_len: UInt64) -> res: Bool
  requires payload_len <= 67108864
  ensures  res == true

  total = events.cache_blob_total_len(payload_len)
  total == 80_u64 + payload_len && total >= 80_u64
end

# 11. Multi-packet stream framing batch accumulation (verified `invariant` + `decreases`):
#     proves exact 32-byte header + payload bounds across `packet_count` frames with zero overflow.
pub verified total def proto_stream_batch_wire_bytes(packet_count: UInt64, payload_len: UInt64) -> res: UInt64
  requires packet_count <= 256
  requires payload_len <= 65536
  ensures  res >= packet_count * 32_u64
  ensures  res <= packet_count * 65568_u64

  frame_len = stream.stream_wire_frame_len(payload_len)
  mut total: UInt64 = 0_u64
  mut i: UInt64 = 0_u64
  while i < packet_count
    invariant i <= packet_count
    invariant total >= i * 32_u64
    invariant total <= i * 65568_u64
    decreases packet_count - i

    total += frame_len
    i += 1_u64
  end
  total
end

# 12. Cursor RGBA byte-length sum across `frames` frames (verified `invariant` + `decreases`):
#     proves every 4-byte-aligned cursor upload stays within exact bounded total.
pub verified total def proto_cursor_batch_rgba_bytes(frames: UInt64, width: UInt64, height: UInt64) -> res: UInt64
  requires frames <= 128
  requires width <= 128 && height <= 128
  ensures  res <= frames * 65536_u64
  ensures  (res % 4_u64) == 0_u64

  per_frame = present.cursor_rgba_byte_len(width, height)
  mut total: UInt64 = 0_u64
  mut i: UInt64 = 0_u64
  while i < frames
    invariant i <= frames
    invariant total <= i * 65536_u64
    invariant (total % 4_u64) == 0_u64
    decreases frames - i

    total += per_frame
    i += 1_u64
  end
  total
end

# ============================================================================
# Entry Point: C ABI Layout & Wire Self-Check
# ============================================================================

#[cfg(not(test))]
def main -> Int32
  # Verify exact C ABI sizes matching Rust `helios-proto` + `helios-shm`
  assert(Mem.size_of[handle.HeliosHandle]() == 8_u64)
  assert(Mem.size_of[shm_layout.HeliosPacketHeader]() == 32_u64)
  assert(Mem.size_of[shm_layout.BulkArenaRef]() == 16_u64)
  assert(Mem.size_of[opcodes.WaitQueueSeqPayload]() == 16_u64)
  assert(Mem.size_of[cmd_stream.CmdStreamHeader]() == 16_u64)
  assert(Mem.size_of[cmd_stream.CmdRecordHeader]() == 8_u64)
  assert(Mem.size_of[shm_layout.RegisterSwapchainImage]() == 168_u64)
  assert(Mem.size_of[shm_layout.ExtraPlaneLayout]() == 16_u64)
  assert(Mem.size_of[shm_layout.PresentSlot]() == 64_u64)
  assert(Mem.size_of[shm_layout.PresentAck]() == 48_u64)
  assert(Mem.size_of[shm_layout.UnregisterSurface]() == 24_u64)
  assert(Mem.size_of[shm_layout.SetCursorHeader]() == 32_u64)
  assert(Mem.size_of[events.VramPressureEvent]() == 48_u64)
  assert(Mem.size_of[events.VramPressureAck]() == 16_u64)
  assert(Mem.size_of[events.PresentCompleteEvent]() == 56_u64)
  assert(Mem.size_of[events.AsyncErrorEventPayload]() == 32_u64)
  assert(Mem.size_of[events.HeliosCacheBlobHeader]() == 80_u64)

  # Runtime check of verified cross-layer invariants
  assert(proto_handle_roundtrip_valid?(7_u64, 3_u64, 42_u64, 1024_u64))
  assert(proto_handle_gen_cycle_safe(65535_u16, 2_u64) == 2_u16)
  assert(proto_stream_frame_consistent?(opcodes.OP_CTRL_PING, opcodes.FLAG_SYNC_REPLY, 64_u64, 16_384_u64))
  assert(proto_shm_frame_aligned?(13_u64))
  assert(!proto_opcode_stream_policy(opcodes.OP_NOP_PAD))
  assert(proto_opcode_stream_policy(opcodes.OP_VK_QUEUE_SUBMIT2))
  assert(proto_hcmd_batch_bytes(3_u64, 16_u64) == 88_u64)
  assert(proto_hprs_wire_aligned?(present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, present.REG_FLAG_HAS_DEVICE_UUID))
  assert(proto_codec_zip_bomb_bounded?(100_u64, 4_u64, 65_536_u64))
  assert(proto_auth_version_and_features_ok?(1_u64, 0_u64, 0xFF_u64, 0x0F_u64))
  assert(proto_cache_blob_bounds_ok?(4096_u64))
  assert(proto_stream_batch_wire_bytes(4_u64, 64_u64) == 384_u64)
  assert(proto_cursor_batch_rgba_bytes(3_u64, 32_u64, 32_u64) == 12288_u64)

  # Live wire round-trip self-check
  h = match handle.HeliosHandle.pack(handle.HandleType::Buffer, 1_u8, 1_u16, 42_u32)
  when Some(v) then v
  when None    then return 1_i32
  end
  secret = "helios-self-check-secret"
  ticket = auth.sign_auth_ticket(secret.as_bytes, "vm-0", "jti-0", 1_900_000_000_u64)
  assert(auth.verify_auth_ticket(secret.as_bytes, "vm-0", "jti-0", 1_900_000_000_u64, ticket))

  mut bw = codec.BinWriter.create
  bw.write_handle!(h)
  framed = match stream.encode_stream_packet(
    opcodes.OP_CTRL_PING,
    opcodes.FLAG_SYNC_REPLY,
    1_u64,
    0_u64,
    bw.as_bytes,
    true
  )
  when Ok(v)  then v
  when Err(_) then return 2_i32
  end
  decoded = match stream.decode_stream_packet_view(
    framed.as_bytes,
    stream.DEFAULT_POST_AUTH_LIMIT,
    true
  )
  when Ok(v)  then v
  when Err(_) then return 3_i32
  end
  assert(decoded.opcode == opcodes.OP_CTRL_PING)
  assert(decoded.payload.size == 8_u64)

  puts("helios-proto (Demantoid v0.3.0): ABI, formal contracts & wire self-check OK")
  0_i32
end
