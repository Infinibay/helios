# Helios Guest Agent — Protocol ABI, Verified Kernels, Quota Tracker & LeaseManager Test Suite

module HeliosGuestAgentProtocolLeaseTest

import std.test as test
import std.os.ffi as ffi
import src.protocol as proto
import src.lease as lease
import src.unix_server as unix_srv

const MIB: UInt64 = 1048576_u64

def off_of(base: RawPtr, field: RawPtr) -> UInt64
  ffi.ptr_to_u64(field) - ffi.ptr_to_u64(base)
end

def test_protocol_abi_and_wire_codecs!
  # Byte-exact ABI struct sizes & field offsets matching Rust `helios-guest-agent`
  test.eq!(Mem.size_of[proto.BrokerChunkReq](), 16_u64)
  test.eq!(Mem.size_of[proto.BrokerLeaseReply](), 32_u64)
  test.eq!(Mem.size_of[unix_srv.PosixIovec](), 16_u64)
  test.eq!(Mem.size_of[unix_srv.PosixMsghdr](), 56_u64)
  test.eq!(Mem.size_of[unix_srv.PosixCmsghdr](), 16_u64)

  zreq = proto.BrokerChunkReq.zero
  rb = Mem.addr_of(zreq)
  test.eq!(off_of(rb, Mem.addr_of(zreq.magic)), 0_u64)
  test.eq!(off_of(rb, Mem.addr_of(zreq.op)), 4_u64)
  test.eq!(off_of(rb, Mem.addr_of(zreq.arg0)), 8_u64)
  test.eq!(off_of(rb, Mem.addr_of(zreq.arg1)), 12_u64)
  assert(!zreq.valid_magic?)

  ov = proto.BrokerLeaseReply.overflow(268435456_u64)
  lb = Mem.addr_of(ov)
  test.eq!(off_of(lb, Mem.addr_of(ov.magic)), 0_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.status)), 4_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.queue_start)), 8_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.queue_count)), 12_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.slab_start)), 16_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.slab_count)), 20_u64)
  test.eq!(off_of(lb, Mem.addr_of(ov.shm_len)), 24_u64)
  assert(ov.valid_magic?)
  assert(proto.magic4_eq_u32?(proto.magic_hlbr_bytes, proto.BROKER_LEASE_MAGIC_U32))
  assert(proto.magic4_eq_u32?(proto.magic_hlbc_bytes, proto.BROKER_CHUNK_MAGIC_U32))
  assert(!proto.magic4_eq_u32?(proto.magic_hlbr_bytes, proto.BROKER_CHUNK_MAGIC_U32))

  # Verified bit-packing kernels
  op_w = proto.pack_chunk_op(proto.BROKER_CHUNK_OP_ACQUIRE.to_u64, 7_u64)
  test.eq!(proto.unpack_chunk_opcode(op_w), proto.BROKER_CHUNK_OP_ACQUIRE.to_u64)
  test.eq!(proto.unpack_chunk_req_id(op_w), 7_u64)

  sw = proto.pack_chunk_status_word(1_u64, 2_u64, 42_u64)
  test.eq!(proto.unpack_status_field(sw), 1_u64)
  test.eq!(proto.unpack_echo_op_field(sw), 2_u64)
  test.eq!(proto.unpack_chunk_req_id(sw), 42_u64)

  a0 = proto.pack_release_arg0(3_u64, 16_u64)
  test.eq!(proto.unpack_release_slab_id(a0), 3_u64)
  test.eq!(proto.unpack_release_chunk_count(a0), 16_u64)

  # BrokerLeaseReply LE roundtrip
  orig = proto.BrokerLeaseReply.new(
    magic: proto.magic_hlbr_bytes,
    status: proto.BROKER_STATUS_GRANTED,
    queue_start: 2_u32,
    queue_count: 1_u32,
    slab_start: 1_u32,
    slab_count: 1_u32,
    shm_len: 256_u64 * MIB
  )
  assert(proto.BrokerLeaseReply.from_le_bytes(orig.to_le_bytes).eq?(orig))

  # BrokerChunkReq & BrokerChunkResp LE roundtrips
  req_acq = proto.BrokerChunkReq.acquire((8_u64 * MIB).to_u32, 7_u16)
  assert(req_acq.valid_magic?)
  test.eq!(req_acq.opcode, proto.BROKER_CHUNK_OP_ACQUIRE)
  test.eq!(req_acq.req_id, 7_u16)
  assert(proto.BrokerChunkReq.from_le_bytes(req_acq.to_le_bytes).eq?(req_acq))

  req_rel = proto.BrokerChunkReq.release(2_u16, 4_u16, (16_u64 * MIB).to_u32, 99_u16)
  assert(req_rel.valid_magic?)
  test.eq!(req_rel.opcode, proto.BROKER_CHUNK_OP_RELEASE)
  test.eq!(req_rel.req_id, 99_u16)
  assert(proto.BrokerChunkReq.from_le_bytes(req_rel.to_le_bytes).eq?(req_rel))

  zresp = proto.BrokerChunkResp.zero
  assert(!zresp.valid_magic?)
  resp = proto.BrokerChunkResp.new(
    magic: proto.magic_hlbc_bytes,
    status: proto.BROKER_CHUNK_STATUS_GRANTED,
    op: proto.BROKER_CHUNK_OP_ACQUIRE.to_u8,
    req_id: 7_u16,
    slab_id: 2_u16,
    chunk_count: 1_u16,
    base_offset: (8_u64 * MIB).to_u32
  )
  assert(resp.valid_magic?)
  assert(proto.BrokerChunkResp.from_le_bytes(resp.to_le_bytes).eq?(resp))
  puts("  [ok] Protocol ABI sizes, field offsets, bit-packing & wire codecs exact")
end

def test_verified_kernels_quota_and_ticket_lifecycle!
  # Chunk sizing, masks, alignment & inverse decode
  test.eq!(lease.chunks_per_slab_clamped(0_u64), 1_u64)
  test.eq!(lease.chunks_per_slab_clamped(32_u64 * MIB), 4_u64)
  test.eq!(lease.chunks_per_slab_clamped(128_u64 * MIB), 16_u64)
  test.eq!(lease.chunks_per_slab_clamped(512_u64 * MIB), 32_u64)

  test.eq!(lease.chunk_bits_mask_verified(0_u64), 0_u64)
  test.eq!(lease.chunk_bits_mask_verified(4_u64), 15_u64)
  test.eq!(lease.chunk_bits_mask_verified(16_u64), 65535_u64)
  test.eq!(lease.chunk_bits_mask_verified(32_u64), 4294967295_u64)
  test.eq!(lease.chunk_run_bits_u32(0_u8, 4_u8), 0xF_u32)
  test.eq!(lease.chunk_run_bits_u32(2_u8, 2_u8), 0xC_u32)
  test.eq!(lease.chunk_run_bits_u32(0_u8, 32_u8), 0xFFFFFFFF_u32)
  test.eq!(lease.chunk_run_bits_u32(32_u8, 1_u8), 0_u32)

  assert(lease.chunk_run_valid?(0_u64, 4_u64, 16_u64))
  assert(lease.chunk_run_valid?(4_u64, 4_u64, 16_u64))
  assert(!lease.chunk_run_valid?(2_u64, 4_u64, 16_u64))
  assert(!lease.chunk_run_valid?(14_u64, 4_u64, 16_u64))

  test.eq!(lease.chunk_byte_offset_verified(3_u64, 4_u64), 24_u64 * MIB)
  test.eq!(lease.chunk_offset_to_index(24_u64 * MIB, 4_u64).unwrap_or(99_u64), 3_u64)
  assert(lease.chunk_offset_to_index(1234_u64, 4_u64).none?)
  assert(lease.chunk_offset_to_index(32_u64 * MIB, 4_u64).none?)

  test.eq!(lease.needed_chunks_pow2(1_u64, 4_u64).unwrap_or(0_u64), 1_u64)
  test.eq!(lease.needed_chunks_pow2(12_u64 * MIB, 4_u64).unwrap_or(0_u64), 2_u64)
  test.eq!(lease.needed_chunks_pow2(32_u64 * MIB, 4_u64).unwrap_or(0_u64), 4_u64)
  assert(lease.needed_chunks_pow2(64_u64 * MIB, 4_u64).none?)
  test.eq!(lease.needed_chunks_pow2(256_u64 * MIB, 32_u64).unwrap_or(0_u64), 32_u64)

  assert(lease.queue_conservation_valid?(12_u64, 10_u64, 1_u64, 1_u64))
  assert(!lease.queue_conservation_valid?(12_u64, 10_u64, 1_u64, 0_u64))
  assert(lease.slab_chunk_conservation_valid?(20_u64, 14_u64, 6_u64))
  assert(!lease.slab_chunk_conservation_valid?(20_u64, 14_u64, 5_u64))

  assert(lease.client_phase_transition_valid?(lease.CLIENT_STATE_CONNECTED, lease.CLIENT_STATE_LEASED))
  assert(lease.client_phase_transition_valid?(lease.CLIENT_STATE_CONNECTED, lease.CLIENT_STATE_OVERFLOWED))
  assert(!lease.client_phase_transition_valid?(lease.CLIENT_STATE_CLOSED, lease.CLIENT_STATE_CONNECTED))
  assert(!lease.client_phase_transition_valid?(lease.CLIENT_STATE_LEASED, lease.CLIENT_STATE_LEASED))

  assert(lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_IDLE, lease.WIN_PHASE_ACTIVE))
  assert(lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_ACTIVE, lease.WIN_PHASE_RECLAIMING))
  assert(lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_RECLAIMING, lease.WIN_PHASE_IDLE))
  assert(!lease.win_exclusive_phase_transition_valid?(lease.WIN_PHASE_IDLE, lease.WIN_PHASE_RECLAIMING))

  test.eq!(lease.next_generation_monotonic(1_u64), 2_u64)
  test.eq!(lease.next_generation_monotonic(UInt64::MAX), UInt64::MAX)
  test.eq!(lease.next_lease_id_monotonic(1_u64), 2_u64)
  test.eq!(lease.next_lease_id_monotonic(UInt64::MAX), UInt64::MAX)
  test.eq!(lease.compute_super_slab_count(8_u64 * MIB), 0_u32)
  test.eq!(lease.compute_super_slab_count(64_u64 * MIB), 2_u32)

  # Verified QueueQuotaTracker conservation & quarantine
  qt = lease.QueueQuotaTracker.create(3_u64)
  test.eq!(qt.free_count, 3_u64)
  test.eq!(qt.active_count, 0_u64)
  test.eq!(qt.quarantined_count, 0_u64)
  test.eq!(qt.slot_state(0_u64), lease.QSLOT_FREE)
  test.eq!(qt.slot_state(99_u64), 255_u8)

  q0 = qt.acquire_slot! or do assert(false); return end
  q1 = qt.acquire_slot! or do assert(false); return end
  q2 = qt.acquire_slot! or do assert(false); return end
  test.eq!(q0, 0_u64)
  test.eq!(q1, 1_u64)
  test.eq!(q2, 2_u64)
  assert(qt.acquire_slot!.none?)
  test.eq!(qt.slot_state(1_u64), lease.QSLOT_ACTIVE)

  assert(qt.release_slot!(1_u64, true))
  assert(!qt.release_slot!(1_u64, false)) # double release rejected
  assert(!qt.release_slot!(99_u64, false)) # OOB rejected
  test.eq!(qt.slot_state(1_u64), lease.QSLOT_QUARANTINED)
  test.eq!(qt.quarantined_count, 1_u64)
  test.eq!(qt.free_count, 0_u64)

  assert(qt.release_slot!(0_u64, false))
  test.eq!(qt.free_count, 1_u64)
  test.eq!(qt.active_count, 1_u64)
  qt.reset_all!(4_u64)
  test.eq!(qt.free_count, 4_u64)
  test.eq!(qt.quarantined_count, 0_u64)

  # LeaseTicket lifecycle DAG
  tk = lease.LeaseTicket.create(1_u64, 1_u64, 0_u32, 1_u32)
  assert(tk.begin_reclaim!)
  assert(!tk.begin_reclaim!)
  tk.mark_quarantined!
  assert(tk.finish_reclaim!(true))
  assert(tk.close!)
  assert(!tk.close!)
  puts("  [ok] Verified kernels, QueueQuotaTracker conservation & LeaseTicket DAG")
end

def test_static_disjoint_allocation_overflow_and_reclaim!
  mgr = lease.LeaseManager.create(4_u32, 2_u32, 64_u64 * MIB)
  test.eq!(mgr.shm_len, 64_u64 * MIB)
  assert(mgr.has_slabs?)
  test.eq!(mgr.chunks_per_slab, 4_u8)

  a1 = mgr.acquire!
  id1 = a1.lease_id or do assert(false); return end
  r1 = a1.reply
  test.eq!(r1.status, proto.BROKER_STATUS_GRANTED)
  test.eq!(r1.queue_start, 0_u32)
  test.eq!(r1.slab_start, 0_u32)
  test.eq!(r1.slab_count, 1_u32)

  a2 = mgr.acquire!
  id2 = a2.lease_id or do assert(false); return end
  r2 = a2.reply
  test.eq!(r2.queue_start, 1_u32)
  test.eq!(r2.slab_start, 1_u32)
  test.eq!(r2.slab_count, 1_u32)

  # 3rd and 4th clients still receive decoupled SHM queues with slab_count=0!
  a3 = mgr.acquire!
  id3 = a3.lease_id or do assert(false); return end
  r3 = a3.reply
  test.eq!(r3.queue_start, 2_u32)
  test.eq!(r3.queue_count, 1_u32)
  test.eq!(r3.slab_count, 0_u32)

  a4 = mgr.acquire!
  id4 = a4.lease_id or do assert(false); return end
  r4 = a4.reply
  test.eq!(r4.queue_start, 3_u32)
  test.eq!(r4.slab_count, 0_u32)

  # 5th client overflows cleanly to AF_VSOCK
  a5 = mgr.acquire!
  assert(a5.lease_id.none?)
  test.eq!(a5.reply.status, proto.BROKER_STATUS_OVERFLOW_VSOCK)
  test.eq!(a5.reply.queue_count, 0_u32)

  # Release client 1 -> queue 0 and slab 0 are immediately reclaimed!
  mgr.release!(id1)
  a6 = mgr.acquire!
  id6 = a6.lease_id or do assert(false); return end
  r6 = a6.reply
  test.eq!(r6.queue_start, 0_u32)
  test.eq!(r6.slab_start, 0_u32)
  test.eq!(r6.slab_count, 1_u32)
  test.eq!(mgr.active_count, 4_u64)

  mgr.release!(id2)
  mgr.release!(id3)
  mgr.release!(id4)
  mgr.release!(id6)
  test.eq!(mgr.active_count, 0_u64)
  test.eq!(mgr.free_queue_count, 4_u64)
  puts("  [ok] Disjoint static queue+slab allocation, overflow & reclaim")
end

def test_ondemand_chunks_best_fit_256m_and_dispatch!
  # 5 x 32 MiB super-slabs = 20 x 8 MiB chunks
  mgr = lease.LeaseManager.create_with_slab_size(10_u32, 5_u32, 32_u64 * MIB, 256_u64 * MIB)
  test.eq!(mgr.total_chunk_count, 20_u64)
  test.eq!(mgr.free_chunk_count, 20_u64)
  test.eq!(mgr.leased_chunk_count, 0_u64)

  od1 = mgr.acquire_ondemand!
  id1 = od1.lease_id or do assert(false); return end
  test.eq!(od1.reply.slab_start, proto.BROKER_ONDEMAND_SLAB_MARKER)
  test.eq!(od1.reply.slab_count, 0_u32)

  od2 = mgr.acquire_ondemand!
  id2 = od2.lease_id or do assert(false); return end

  c1 = mgr.acquire_chunk!(id1, 1024_u64) or do assert(false); return end
  assert(c1.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 1_u16)))
  c2 = mgr.acquire_chunk!(id1, 12_u64 * MIB) or do assert(false); return end
  assert(c2.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: (16_u64 * MIB).to_u32, chunk_count: 2_u16)))
  c3 = mgr.acquire_chunk!(id2, 8_u64 * MIB) or do assert(false); return end
  assert(c3.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: (8_u64 * MIB).to_u32, chunk_count: 1_u16)))
  test.eq!(mgr.leased_chunk_count, 4_u64)
  test.eq!(mgr.free_chunk_count, 16_u64)

  assert(mgr.release_chunk!(id1, 0_u16, (16_u64 * MIB).to_u32, 2_u16))
  c4 = mgr.acquire_chunk!(id2, 16_u64 * MIB) or do assert(false); return end
  assert(c4.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: (16_u64 * MIB).to_u32, chunk_count: 2_u16)))

  # Release both leases -> full 32 MiB run in slab 0 immediately available
  mgr.release!(id1)
  mgr.release!(id2)
  test.eq!(mgr.free_chunk_count, 20_u64)
  od3 = mgr.acquire_ondemand!
  id3 = od3.lease_id or do assert(false); return end
  full = mgr.acquire_chunk!(id3, 32_u64 * MIB) or do assert(false); return end
  assert(full.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 4_u16)))
  mgr.release!(id3)

  # Best-fit preservation on 128 MiB (16-chunk) super-slabs
  mgr128 = lease.LeaseManager.create_with_slab_size(12_u32, 3_u32, 128_u64 * MIB, 2048_u64 * MIB)
  g1 = mgr128.acquire_ondemand!.lease_id or do assert(false); return end
  g2 = mgr128.acquire_ondemand!.lease_id or do assert(false); return end

  s0_full = mgr128.acquire_chunk!(g2, 128_u64 * MIB) or do assert(false); return end
  assert(s0_full.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 16_u16)))
  s1_c0 = mgr128.acquire_chunk!(g1, 8_u64 * MIB) or do assert(false); return end
  assert(s1_c0.eq?(lease.ChunkGrant.new(slab_id: 1_u16, base_offset: 0_u32, chunk_count: 1_u16)))
  assert(mgr128.release_chunk!(g2, 0_u16, 0_u32, 16_u16))
  # Slab 0 is pristine, slab 1 is partial -> next 8 MiB MUST pack into slab 1!
  s1_c1 = mgr128.acquire_chunk!(g1, 8_u64 * MIB) or do assert(false); return end
  assert(s1_c1.eq?(lease.ChunkGrant.new(slab_id: 1_u16, base_offset: (8_u64 * MIB).to_u32, chunk_count: 1_u16)))
  # Full 128 MiB still succeeds on pristine slab 0!
  s0_full2 = mgr128.acquire_chunk!(g2, 128_u64 * MIB) or do assert(false); return end
  assert(s0_full2.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 16_u16)))

  # 256 MiB super-slab (chunks_per_slab = 32): zero shift overflow across full u32 mask
  mgr256 = lease.LeaseManager.create_with_slab_size(4_u32, 1_u32, 256_u64 * MIB, 4096_u64 * MIB)
  g3 = mgr256.acquire_ondemand!.lease_id or do assert(false); return end
  f256 = mgr256.acquire_chunk!(g3, 256_u64 * MIB) or do assert(false); return end
  assert(f256.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 32_u16)))
  assert(mgr256.release_chunk!(g3, 0_u16, 0_u32, 32_u16))
  f256_b = mgr256.acquire_chunk!(g3, 256_u64 * MIB) or do assert(false); return end
  assert(f256_b.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 32_u16)))
  mgr256.release!(g3)
  g4 = mgr256.acquire_ondemand!.lease_id or do assert(false); return end
  f256_c = mgr256.acquire_chunk!(g4, 256_u64 * MIB) or do assert(false); return end
  assert(f256_c.eq?(lease.ChunkGrant.new(slab_id: 0_u16, base_offset: 0_u32, chunk_count: 32_u16)))

  # handle_chunk_request! dispatch + error paths + LeasedChunk.eq?
  lc_a = lease.LeasedChunk.new(slab_id: 0_u16, start_chunk: 1_u8, chunk_count: 2_u8)
  lc_b = lease.LeasedChunk.new(slab_id: 0_u16, start_chunk: 1_u8, chunk_count: 2_u8)
  assert(lc_a.eq?(lc_b))

  dmgr = lease.LeaseManager.create_with_slab_size(2_u32, 1_u32, 16_u64 * MIB, 64_u64 * MIB)
  dg = dmgr.acquire_ondemand!.lease_id or do assert(false); return end

  acq = dmgr.handle_chunk_request!(dg, proto.BrokerChunkReq.acquire((8_u64 * MIB).to_u32, 42_u16))
  test.eq!(acq.status, proto.BROKER_CHUNK_STATUS_GRANTED)
  test.eq!(acq.op, proto.BROKER_CHUNK_OP_ACQUIRE.to_u8)
  test.eq!(acq.req_id, 42_u16)
  test.eq!(acq.slab_id, 0_u16)
  test.eq!(acq.chunk_count, 1_u16)
  test.eq!(acq.base_offset, 0_u32)

  exh = dmgr.handle_chunk_request!(dg, proto.BrokerChunkReq.acquire((16_u64 * MIB).to_u32, 43_u16))
  test.eq!(exh.status, proto.BROKER_CHUNK_STATUS_EXHAUSTED)
  test.eq!(exh.req_id, 43_u16)

  rel = dmgr.handle_chunk_request!(dg, proto.BrokerChunkReq.release(0_u16, 1_u16, 0_u32, 44_u16))
  test.eq!(rel.status, proto.BROKER_CHUNK_STATUS_GRANTED)
  test.eq!(rel.req_id, 44_u16)

  bad_rel = dmgr.handle_chunk_request!(dg, proto.BrokerChunkReq.release(0_u16, 1_u16, 0_u32, 45_u16))
  test.eq!(bad_rel.status, proto.BROKER_CHUNK_STATUS_EXHAUSTED)
  test.eq!(bad_rel.req_id, 45_u16)

  bad_op = dmgr.handle_chunk_request!(dg, proto.BrokerChunkReq.new(
    magic: proto.magic_hlbc_bytes,
    op: proto.pack_chunk_op(0xEE_u64, 12_u64).to_u32,
    arg0: 0_u32,
    arg1: 0_u32
  ))
  test.eq!(bad_op.status, proto.BROKER_CHUNK_STATUS_EXHAUSTED)
  test.eq!(bad_op.req_id, 12_u16)

  # Error paths: no slabs, unknown lease_id, unaligned offset
  ns_mgr = lease.LeaseManager.create(2_u32, 0_u32, 16_u64 * MIB)
  ns_acq = ns_mgr.acquire_ondemand!
  ns_id = ns_acq.lease_id or do assert(false); return end
  test.eq!(ns_acq.reply.slab_start, 0_u32)
  assert(ns_mgr.acquire_chunk!(ns_id, 1024_u64).none?)
  assert(dmgr.acquire_chunk!(999999_u64, 1024_u64).none?)
  assert(!dmgr.release_chunk!(999999_u64, 0_u16, 0_u32, 1_u16))
  assert(!dmgr.release_chunk!(dg, 0_u16, 1234_u32, 1_u16))
  puts("  [ok] On-demand chunks, best-fit 128M/256M slabs & handle_chunk_request!")
end

def test_generation_reset_quarantine_and_multiclient_stress!
  mgr = lease.LeaseManager.create_with_slab_size(2_u32, 1_u32, 32_u64 * MIB, 64_u64 * MIB)
  gen1 = mgr.generation
  p1 = mgr.acquire_ondemand_for_generation!(gen1) or do assert(false); return end
  stale_id = p1.lease_id or do assert(false); return end
  test.eq!(p1.reply.queue_start, 0_u32)

  # Quarantine queue 0 -> stays quarantined until host restart
  mgr.release_with_quarantine!(stale_id, true)
  test.eq!(mgr.quarantined_count, 1_u64)
  qq = mgr.quarantined_queues
  test.eq!(qq.size, 1_u64)
  test.eq!(qq[0], 0_u32)

  # Host restart bumps generation & clears quarantine
  gen2 = mgr.reset_geometry!(4_u32, 2_u32, 32_u64 * MIB)
  assert(gen2 > gen1)
  test.eq!(mgr.quarantined_count, 0_u64)
  test.eq!(mgr.active_count, 0_u64)

  # Stale generation rejected atomically
  assert(mgr.acquire_ondemand_for_generation!(gen1).none?)
  test.eq!(mgr.active_count, 0_u64)

  # Fresh generation acquires queue 0; late drop of stale_id MUST NOT release fresh lease!
  p2 = mgr.acquire_ondemand_for_generation!(gen2) or do assert(false); return end
  fresh_id = p2.lease_id or do assert(false); return end
  test.eq!(p2.reply.queue_start, 0_u32)
  mgr.release!(stale_id)
  test.eq!(mgr.active_count, 1_u64)
  mgr.release!(fresh_id)
  test.eq!(mgr.active_count, 0_u64)

  # 100-round multi-client alloc/chunk/reclaim stress checking exact conservation at every step
  sm = lease.LeaseManager.create_with_slab_size(8_u32, 4_u32, 32_u64 * MIB, 256_u64 * MIB)
  round: UInt64 = 0_u64
  while round < 100_u64
    ids = Array[UInt64].new
    k: UInt64 = 0_u64
    while k < 6_u64
      sm_acq = sm.acquire_ondemand!
      lid = sm_acq.lease_id or do assert(false); return end
      test.eq!(sm_acq.reply.status, proto.BROKER_STATUS_GRANTED)
      _ = sm.acquire_chunk!(lid, ((k % 2_u64) + 1_u64) * 8_u64 * MIB)
      ids.push!(lid)
      assert(lease.queue_conservation_valid?(8_u64, sm.free_queue_count, sm.active_count, sm.quarantined_count))
      assert(lease.slab_chunk_conservation_valid?(sm.total_chunk_count, sm.free_chunk_count, sm.leased_chunk_count))
      k += 1_u64
    end
    k = 0_u64
    while k < 6_u64
      sm.release!(ids[k.to_size])
      assert(lease.queue_conservation_valid?(8_u64, sm.free_queue_count, sm.active_count, sm.quarantined_count))
      assert(lease.slab_chunk_conservation_valid?(sm.total_chunk_count, sm.free_chunk_count, sm.leased_chunk_count))
      k += 1_u64
    end
    test.eq!(sm.active_count, 0_u64)
    test.eq!(sm.free_chunk_count, 16_u64)
    round += 1_u64
  end
  puts("  [ok] Host-restart generation isolation, quarantine & 100-round stress conservation")
end

def main
  puts("=== Helios Guest Agent Protocol & Lease Test Suite ===")
  test_protocol_abi_and_wire_codecs!
  test_verified_kernels_quota_and_ticket_lifecycle!
  test_static_disjoint_allocation_overflow_and_reclaim!
  test_ondemand_chunks_best_fit_256m_and_dispatch!
  test_generation_reset_quarantine_and_multiclient_stress!
  puts("OK all protocol & lease tests passed")
end
