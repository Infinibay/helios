# Helios Guest Agent — Live Unix Socket + SCM_RIGHTS FD Passing, Dynamic Chunk RPC,
# Host-Restart Auto-Reattach & Orphaned Queue Reclaim/Quarantine Test Suite

module HeliosGuestAgentUnixBrokerReclaimTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import std.io.fs as fs
import std.net as net
import std.sync.mutex as mutex
import std.sync.thread as thread
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import helios_proto.opcodes as proto_op
import src.protocol as proto
import src.lease as lease
import src.reclaim as reclaim
import src.unix_server as unix_srv

const MIB: UInt64 = 1048576_u64

def test_unix_broker_scm_rights_chunk_rpc_and_reclaim!
  region = shm_reg.ShmRegion.create_memfd("helios-dm-broker-test", 4_u64 * MIB) or do assert(false); return end
  # Write HLOS magic so received FD can be verified by mapping it in the client!
  Mem.volatile_write_u32(region.base_addr, shm_c.HELIOS_SHM_MAGIC_U32)

  pid = os.pid
  sock_path = "/tmp/helios-dm-guest-broker-#{pid}.sock"
  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))

  srv_reg = region.clone_region
  task_scope do |scope|
    srv = scope.spawn(take srv_reg) do |take sr|
      _ = unix_srv.serve_region(sock_path, take sr, 1_u32, 2_u32, stop_addr)
    end

    # Wait briefly for listener bind
    wi = 0
    while wi < 100 && !fs.exists?(sock_path)
      thread.sleep_ms(5)
      wi += 1
    end
    assert(fs.exists?(sock_path))

    # Client 1 connects -> receives queue 0 + valid BAR2 FD via SCM_RIGHTS!
    c1 = net.UnixStream.connect(sock_path) or do assert(false); return end
    rec1 = unix_srv.recv_lease_reply(c1.fd) or do assert(false); return end
    r1 = rec1.reply
    assert(r1.valid_magic?)
    test.eq!(r1.status, proto.BROKER_STATUS_GRANTED)
    test.eq!(r1.queue_start, 0_u32)
    test.eq!(r1.queue_count, 1_u32)
    test.eq!(r1.slab_start, proto.BROKER_ONDEMAND_SLAB_MARKER)
    test.eq!(r1.slab_count, 0_u32)
    test.eq!(r1.shm_len, 4_u64 * MIB)
    fd1 = rec1.fd or do assert(false); return end
    assert(fd1 >= 0_i32)

    # Verify the received SCM_RIGHTS FD actually maps the same memfd containing "HLOS"!
    mapped1 = shm_reg.ShmRegion.from_raw_fd(fd1, 4_u64 * MIB) or do assert(false); return end
    test.eq!(mapped1.superblock.magic_u32, shm_c.HELIOS_SHM_MAGIC_U32)

    # Client 1 performs live 16-byte BrokerChunkReq/BrokerChunkResp acquire + release RPC over socket!
    req_acq = proto.BrokerChunkReq.acquire((8_u64 * MIB).to_u32, 55_u16)
    assert(unix_srv.write_all_16(c1.fd, req_acq.to_le_bytes))
    resp_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    test.eq!(unix_srv.read_exact_16(c1.fd, mut resp_buf), 1_i32)
    resp_acq = proto.BrokerChunkResp.from_le_bytes(resp_buf)
    assert(resp_acq.valid_magic?)
    test.eq!(resp_acq.status, proto.BROKER_CHUNK_STATUS_GRANTED)
    test.eq!(resp_acq.op, proto.BROKER_CHUNK_OP_ACQUIRE.to_u8)
    test.eq!(resp_acq.req_id, 55_u16)
    test.eq!(resp_acq.slab_id, 0_u16)
    test.eq!(resp_acq.chunk_count, 1_u16)
    test.eq!(resp_acq.base_offset, 0_u32)

    req_rel = proto.BrokerChunkReq.release(0_u16, 1_u16, 0_u32, 56_u16)
    assert(unix_srv.write_all_16(c1.fd, req_rel.to_le_bytes))
    test.eq!(unix_srv.read_exact_16(c1.fd, mut resp_buf), 1_i32)
    resp_rel = proto.BrokerChunkResp.from_le_bytes(resp_buf)
    test.eq!(resp_rel.status, proto.BROKER_CHUNK_STATUS_GRANTED)
    test.eq!(resp_rel.req_id, 56_u16)

    # Client 2 overflows cleanly to AF_VSOCK while Client 1 holds queue 0
    c2 = net.UnixStream.connect(sock_path) or do assert(false); return end
    rec2 = unix_srv.recv_lease_reply(c2.fd) or do assert(false); return end
    test.eq!(rec2.reply.status, proto.BROKER_STATUS_OVERFLOW_VSOCK)
    assert(rec2.fd.none?)
    c2.close!

    # Disconnect Client 1 -> broker reclaims queue 0 for Client 3!
    c1.close!
    thread.sleep_ms(40)

    c3 = net.UnixStream.connect(sock_path) or do assert(false); return end
    rec3 = unix_srv.recv_lease_reply(c3.fd) or do assert(false); return end
    test.eq!(rec3.reply.status, proto.BROKER_STATUS_GRANTED)
    test.eq!(rec3.reply.queue_start, 0_u32)
    fd3 = rec3.fd or do assert(false); return end
    assert(fd3 >= 0_i32)
    unix_srv.close_raw_fd(fd3)
    c3.close!

    Atomic.store_i32_release(stop_addr, 1_i32)
    srv.join
  end

  # Direct serve_region_with_slab_size invocation (immediate stop verifies clean bind + unlink)
  sock2 = "/tmp/helios-dm-guest-broker-sz-#{pid}.sock"
  stop2: Int32 = 1_i32
  stop2_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop2))
  srv2_reg = region.clone_region
  assert(unix_srv.serve_region_with_slab_size(sock2, take srv2_reg, 2_u32, 1_u32, 128_u64 * MIB, stop2_addr).ok?)
  assert(!fs.exists?(sock2))
  puts("  [ok] Unix broker SCM_RIGHTS FD passing, live chunk RPC, overflow & disconnect reclaim")
end

def test_reclaim_quarantine_and_host_ack_and_epoch_mismatch!
  cfg = shm_geom.ShmLayoutConfig.compact_for_testing(1_u32) with {
    total_shm_size: 16_u64 * MIB,
    host_features: shm_c.FEAT_MULTI_QUEUE
  }
  region = shm_reg.ShmRegion.create_memfd("helios-dm-quarantine", 16_u64 * MIB) or do assert(false); return end
  host_reg = region.clone_region
  host = shm_reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end
  host_epoch = host.session_epoch

  guest_reg = region.clone_region
  task_scope do |scope|
    ht = scope.spawn do
      _ = host.wait_guest_handshake(3000000000_u64) or do assert(false); return end
    end
    _ = shm_reg.ShmGuestSession.attach(take guest_reg, shm_c.FEAT_MULTI_QUEUE, 1_u32, 3000000000_u64) or do assert(false); return end
    ht.join
  end

  # 1. Mismatched epoch returns empty immediately without touching queue 0
  stale_q = reclaim.reclaim_queues_for_epoch(region, 0_u32, 1_u32, Some(host_epoch + 1_u64))
  assert(stale_q.empty?)

  # 2. Live host with NO worker replying -> unacked queue 0 MUST be quarantined!
  failed_q = reclaim.reclaim_queues_for_epoch(region, 0_u32, 1_u32, Some(host_epoch))
  test.eq!(failed_q.size, 1_u64)
  test.eq!(failed_q[0], 0_u32)

  # 3. Fresh session where host worker receives OP_CTRL_DESTROY_CONTEXT and replies with ACK -> succeeds!
  reg2 = shm_reg.ShmRegion.create_memfd("helios-dm-reclaim-ok", 16_u64 * MIB) or do assert(false); return end
  h2_reg = reg2.clone_region
  host2 = shm_reg.ShmHostSession.init(take h2_reg, cfg) or do assert(false); return end
  g2_reg = reg2.clone_region

  task_scope do |scope|
    ht2 = scope.spawn(take host2) do |mut h2|
      _ = h2.wait_guest_handshake(3000000000_u64) or do assert(false); return end
      hq = h2.take_queue_channel!(0_u32) or do assert(false); return end
      buf = Array[UInt8].new
      hdr_opt = shm_reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut buf, true, 2000000000_u64) or do assert(false); return end
      hdr = hdr_opt or do assert(false); return end
      test.eq!(hdr.opcode, proto_op.OP_CTRL_DESTROY_CONTEXT)
      _ = shm_reg.ring_push_blocking_bytes!(
        mut hq.comp_tx,
        hdr.opcode,
        shm_c.FLAG_SYNC_REPLY,
        hdr.seq_id,
        hdr.context_id,
        "".as_bytes,
        true,
        1000000000_u64
      ) or do assert(false); return end
    end
    _ = shm_reg.ShmGuestSession.attach(take g2_reg, shm_c.FEAT_MULTI_QUEUE, 1_u32, 3000000000_u64) or do assert(false); return end
    ok_q = reclaim.reclaim_queues_on_disconnect(reg2, 0_u32, 1_u32)
    assert(ok_q.empty?)
    ht2.join
  end
  puts("  [ok] Reclaim quarantine on timeout, epoch-mismatch skip & ACK success")
end

def test_host_restart_reattach_discovery_and_error_paths!
  region = shm_reg.ShmRegion.create_memfd("helios-dm-reattach", 4_u64 * MIB) or do assert(false); return end
  cfg1 = shm_geom.ShmLayoutConfig.compact_for_testing(2_u32) with { session_epoch: 11_u64 }
  h1_reg = region.clone_region
  host1 = shm_reg.ShmHostSession.init(take h1_reg, cfg1) or do assert(false); return end

  lm = lease.LeaseManager.create_with_slab_size(2_u32, 1_u32, 32_u64 * MIB, 4_u64 * MIB)
  mgr = mutex.Locked[lease.LeaseManager].new(take lm)
  cur_epoch: UInt64 = 0_u64
  cur_slabs: UInt32 = 0_u32
  bgen: UInt64 = 1_u64
  bgen_addr = ffi.ptr_to_u64(Mem.addr_of(mut bgen))

  # Detect HOST_STATE_READY and complete handshake + geometry refresh
  task_scope do |scope|
    ht = scope.spawn do
      _ = host1.wait_guest_handshake(2000000000_u64)
    end
    reattached = unix_srv.maybe_reattach_on_host_restart!(region, mut mgr, mut cur_epoch, bgen_addr, mut cur_slabs)
    assert(reattached)
    ht.join
  end
  test.eq!(cur_epoch, 11_u64)
  test.eq!(Atomic.load_u64_acquire(bgen_addr), 2_u64)

  # No-op when host is still active at same epoch
  assert(!unix_srv.maybe_reattach_on_host_restart!(region, mut mgr, mut cur_epoch, bgen_addr, mut cur_slabs))

  # Direct send_lease_reply / recv_lease_reply / read_exact_16 / write_all_16 negative FD guards
  assert(unix_srv.send_lease_reply(-1_i32, proto.BrokerLeaseReply.overflow(0_u64), None).err?)
  assert(unix_srv.recv_lease_reply(-1_i32).err?)
  ebuf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  test.eq!(unix_srv.read_exact_16(-1_i32, mut ebuf), 0_i32)
  assert(!unix_srv.write_all_16(-1_i32, ebuf))

  # discover_shm_path explicit existing file + ensure_writeback_mtrr_for_ivshmem safe call + run_unix_broker error path
  pid = os.pid
  tmp_shm = "/tmp/helios-dm-discover-#{pid}.shm"
  _ = fs.write_string(tmp_shm, "stub")
  found = unix_srv.discover_shm_path(Some(tmp_shm)) or do assert(false); return end
  test.eq!(found, tmp_shm)
  _ = fs.remove_file(tmp_shm)
  unix_srv.ensure_writeback_mtrr_for_ivshmem
  assert(unix_srv.run_unix_broker("/tmp/helios-dm-run-err-#{pid}.sock", Some("/tmp/nonexistent-helios-dm-shm.bin")).err?)
  # MTRR GB/KB unit parsing regression (e.g., OVMF 32GB 64-bit uncachable window)
  gb_line = "reg07: base=0x00800000000 (32768MB), size=32GB, count=1: uncachable"
  match unix_srv.parse_mtrr_uncachable_reg(gb_line, 0x00810000000_u64)
    when Some(rn) then test.eq!(rn, 7_u32)
    when None     then assert(false)
  end
  kb_line = "reg08: base=0x00100000000 (4096MB), size=512KB, count=1: uncachable"
  match unix_srv.parse_mtrr_uncachable_reg(kb_line, 0x00100001000_u64)
    when Some(rn) then test.eq!(rn, 8_u32)
    when None     then assert(false)
  end
  # LeaseManager.set_shm_len! propagates updated SHM size across host-restart geometry reset
  mgr.lock! do |mut m|
    m.set_shm_len!(16_u64 * 1024_u64 * 1024_u64)
    _ = m.reset_geometry!(2_u32, 1_u32, 8_u64 * 1024_u64 * 1024_u64)
    g = m.acquire_ondemand!
    test.eq!(g.reply.shm_len, 16_u64 * 1024_u64 * 1024_u64)
    if lid = g.lease_id then m.release!(lid) end
  end
  puts("  [ok] Host-restart auto-reattach, discovery, MTRR & error paths")
end

def main
  puts("=== Helios Guest Agent Unix Broker & Reclaim Test Suite ===")
  test_unix_broker_scm_rights_chunk_rpc_and_reclaim!
  test_reclaim_quarantine_and_host_ack_and_epoch_mismatch!
  test_host_restart_reattach_discovery_and_error_paths!
  puts("OK all unix broker & reclaim tests passed")
end
