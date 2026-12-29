# Helios Host — SHM Queue Transport Runner (`ShmHostRunner`) & TCP Stream Transport Runner
#
# Exact parity with `helios/crates/helios-host/src/server/{shm_runner.rs, stream_runner.rs}`:
# - Lock-free SHM `RingConsumer`/`RingProducer` packet pump with `FLAG_BULK_REF` G2H/H2G
#   `BulkArena` support, `OP_CTRL_WAIT_QUEUE_SEQ` self-wait rejection & sequence check,
#   and `StatusBlockView` heartbeat & VRAM mirroring
# - Wire-compatible TCP stream transport (`32 B` `HeliosPacketHeader` + Castagnoli CRC32C)
#   enforcing `DEFAULT_PRE_AUTH_LIMIT` (`16 KiB`) before authentication and upgrading to
#   `DEFAULT_POST_AUTH_LIMIT` (`64 MiB`) after `OP_CTRL_AUTH_HELLO`, with `MAX_STREAM_CONNS = 64`

module HeliosHostTransport

import std.net as net
import std.core.endian as endian
import std.os.time as ostime
import std.sync.mutex as sync_mu
import std.sync.thread as sthread
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import helios_shm.region as shm_region
import helios_shm.ring as shm_ring
import helios_proto.opcodes as op
import helios_proto.stream as pstream
import helios_proto.codec as codec
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import session as sess
import control_api as api

# ============================================================================
# 1. Constants & Formally Verified Transport Framing Kernels
# ============================================================================

pub const MAX_STREAM_CONNS: UInt64 = 64_u64
pub const SHM_MAX_BURST_PACKETS: UInt64 = 64_u64
pub const WAIT_QUEUE_SEQ_TIMEOUT_NS: Int64 = 500000000   # 500 ms bounded wait in burst pump

pub def read_queue_consumed_cmd_seq(region: shm_region.ShmRegion, target_queue: UInt16) -> UInt64
  sb = region.superblock
  q_cnt = sb.queue_count
  return 0_u64 if target_queue.to_u32 >= q_cnt
  q_off = sb.queue_table_offset
  stride = sb.queue_ctrl_stride.to_u64
  return 0_u64 if stride < 512_u64
  addr = region.base_addr + q_off + target_queue.to_u64 * stride + shm_c.QPC_OFF_CONSUMED_CMD_SEQ
  Atomic.load_u64_acquire(addr)
end

pub def wait_for_queue_consumed_seq(
  region: shm_region.ShmRegion,
  target_queue: UInt16,
  target_seq: UInt64,
  timeout_ns: Int64
) -> Bool
  deadline = Clock.monotonic_ns + (if timeout_ns < 0 then 0 else timeout_ns end)
  mut iters: UInt32 = 0_u32
  mut sleep_ns: Int64 = 25000
  while read_queue_consumed_cmd_seq(region, target_queue) < target_seq
    if Clock.monotonic_ns >= deadline
      return false
    end
    if iters < 64_u32
      # short spin
      iters += 1_u32
    elsif iters < 96_u32
      sthread.yield_now!
      iters += 1_u32
    else
      sthread.sleep_ns(sleep_ns)
      if sleep_ns < 100000
        sleep_ns = sleep_ns * 2
      end
    end
  end
  true
end

pub verified total def stream_active_packet_limit(authenticated: Bool) -> res: UInt32
  ensures (authenticated ==> res == 67108864_u32)
  ensures (!authenticated ==> res == 16384_u32)

  if authenticated
    pstream.DEFAULT_POST_AUTH_LIMIT
  else
    pstream.DEFAULT_PRE_AUTH_LIMIT
  end
end

pub verified total def stream_conn_slot_available?(active_conns: UInt64) -> res: Bool
  ensures res == (active_conns < 64_u64)

  active_conns < MAX_STREAM_CONNS
end

pub verified total def wait_queue_seq_target_valid?(self_qid: UInt16, target_qid: UInt16, queue_count: UInt32) -> res: Bool
  ensures (target_qid == self_qid ==> res == false)
  ensures (target_qid.to_u32 >= queue_count ==> res == false)
  ensures (target_qid != self_qid && target_qid.to_u32 < queue_count ==> res == true)

  target_qid != self_qid && target_qid.to_u32 < queue_count
end

pub verified total def shm_reply_fits_inline?(payload_len: UInt64, max_inline_packet_bytes: UInt64) -> res: Bool
  requires max_inline_packet_bytes >= 32_u64
  ensures  res == (payload_len <= max_inline_packet_bytes - 32_u64)

  payload_len <= max_inline_packet_bytes - 32_u64
end

# ============================================================================
# 2. SHM Single-Step / Burst Packet Pump (`pump_shm_queue_once!`)
# ============================================================================

pub struct ShmPumpStats
  packets_processed: UInt64
  replies_sent: UInt64
  events_sent: UInt64
  bulk_rx_packets: UInt64
  bulk_tx_packets: UInt64
end

# Processes up to `max_burst` queued commands on one SHM `HostQueueChannel` cleanly.
# Handles `OP_CTRL_WAIT_QUEUE_SEQ` validation, `FLAG_BULK_REF` G2H reads, `VmSession` dispatch,
# H2G `BulkArena` spill when replies exceed inline ring cap, and heartbeat refresh.
pub def pump_shm_queue_burst!(
  mut ch: shm_region.HostQueueChannel,
  region: shm_region.ShmRegion,
  queue_count: UInt32,
  max_burst: UInt64,
  now_unix_s: UInt64,
  now_mono_ns: UInt64,
  mut vm_sess: sess.VmSession,
  mut auth_mgr: sess.AuthManager,
  mut vram: ledger.HeliosVramLedger,
  mut drr: sched.DrrScheduler,
  mut spirv_cas: cache.SpirvCas
) -> Result[ShmPumpStats, String]
  sb_view = region.status_block
  sb_view.store_heartbeat_ns!(now_mono_ns)

  mut stats = ShmPumpStats.new(
    packets_processed: 0_u64,
    replies_sent: 0_u64,
    events_sent: 0_u64,
    bulk_rx_packets: 0_u64,
    bulk_tx_packets: 0_u64
  )

  qid = ch.queue_id.to_u16
  owner_group_id = ch.queue_id.to_u64 + 1_u64
  max_inline_bytes = ch.cmd_rx.max_inline_packet_bytes

  mut rx_buf = Array[UInt8].with_capacity(4096_u64)
  mut bulk_buf = Array[UInt8].new
  mut burst: UInt64 = 0_u64
  limit = if max_burst > SHM_MAX_BURST_PACKETS then SHM_MAX_BURST_PACKETS else max_burst end

  while burst < limit
    pkt_opt = match shm_region.ring_try_pop_array!(mut ch.cmd_rx, mut rx_buf)
      when Ok(opt) then opt
      when Err(_)  then return Err("SHM queue #{qid} ring fault")
    end
    pkt_hdr = match pkt_opt
      when Some(h) then h
      when None    then break
    end

    stats.packets_processed += 1_u64
    burst += 1_u64

    # `ring_try_pop_array!` stores [0..32] HeliosPacketHeader + [32..32+payload_len] payload
    raw_payload_end = 32_u64 + pkt_hdr.payload_len.to_u64
    if raw_payload_end > rx_buf.size.to_u64
      return Err("SHM queue #{qid} truncated packet payload")
    end
    inline_payload = rx_buf.as_bytes[32_u64...raw_payload_end]

    # Cross-queue causal barrier (`OP_CTRL_WAIT_QUEUE_SEQ`)
    if pkt_hdr.opcode == op.OP_CTRL_WAIT_QUEUE_SEQ
      match op.WaitQueueSeqPayload.from_le_bytes(inline_payload)
        when Some(wreq)
          if wait_queue_seq_target_valid?(qid, wreq.target_queue, queue_count)
            _ = wait_for_queue_consumed_seq(region, wreq.target_queue, wreq.target_seq, WAIT_QUEUE_SEQ_TIMEOUT_NS)
          end
        when None then ()
      end
      ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
      next
    end

    # Resolve FLAG_BULK_REF payload from BulkArena G2H if set
    mut is_bulk = false
    if (pkt_hdr.flags & op.FLAG_BULK_REF) != 0_u16
      bulk_ref = match op.decode_bulk_ref(inline_payload)
        when Some(br) then br
        when None     then return Err("SHM queue #{qid} invalid BulkArenaRef")
      end
      match take ch.bulk_rx
        when Some(brx0)
          mut brx = brx0
          match shm_region.arena_read_copy_out_array!(mut brx, bulk_ref, mut bulk_buf)
            when Ok(_)
              is_bulk = true
              stats.bulk_rx_packets += 1_u64
            when Err(_)
              ch.bulk_rx = Some(take brx)
              return Err("SHM queue #{qid} BulkArena G2H read fault")
          end
          ch.bulk_rx = Some(take brx)
        when None
          return Err("SHM queue #{qid} received FLAG_BULK_REF without BulkArena")
      end
    end

    effective_payload = if is_bulk then bulk_buf.as_bytes else inline_payload end

    outcome = vm_sess.dispatch_packet!(
      pkt_hdr.opcode,
      pkt_hdr.context_id,
      owner_group_id,
      true,
      effective_payload,
      now_unix_s,
      now_mono_ns,
      mut auth_mgr,
      mut vram,
      mut drr,
      mut spirv_cas,
      Some(sb_view)
    )

    # Emit unsolicited async event (`OP_EVT_*`) if generated (e.g. VRAM pressure threshold crossed)
    match outcome.async_event
      when Some(evt)
        _ = shm_region.ring_try_push_bytes!(
          mut ch.comp_tx,
          evt.opcode,
          op.FLAG_ASYNC_EVENT,
          0_u64,
          pkt_hdr.context_id,
          evt.payload.as_bytes
        )
        stats.events_sent += 1_u64
      when None then ()
    end

    # Send synchronous reply if `FLAG_SYNC_REPLY` was set or outcome produced a reply
    if (pkt_hdr.flags & op.FLAG_SYNC_REPLY) != 0_u16 && outcome.has_reply
      rep_bytes = outcome.reply_payload.as_bytes
      if max_inline_bytes >= 32_u64 && shm_reply_fits_inline?(rep_bytes.size, max_inline_bytes)
        match shm_region.ring_try_push_bytes!(
          mut ch.comp_tx,
          pkt_hdr.opcode,
          outcome.reply_flags,
          pkt_hdr.seq_id,
          pkt_hdr.context_id,
          rep_bytes
        )
          when Ok(_)  then stats.replies_sent += 1_u64
          when Err(_) then return Err("SHM queue #{qid} CompRing push failed")
        end
      else
        # Spill large reply into H2G BulkArena
        match take ch.bulk_tx
          when Some(btx0)
            mut btx = btx0
            bref_opt = match shm_region.arena_try_write_bytes!(mut btx, rep_bytes)
              when Ok(opt) then opt
              when Err(_)
                ch.bulk_tx = Some(take btx)
                return Err("SHM queue #{qid} BulkArena H2G write failed")
            end
            bref = match bref_opt
              when Some(r) then r
              when None
                ch.bulk_tx = Some(take btx)
                return Err("SHM queue #{qid} BulkArena H2G full")
            end
            ch.bulk_tx = Some(take btx)
            ref_fixed = op.encode_bulk_ref(bref)
            mut ref_arr = Array[UInt8].with_capacity(16_u64)
            for ri in 0...16
              ref_arr.push!(ref_fixed[ri])
            end
            match shm_region.ring_try_push_bytes!(
              mut ch.comp_tx,
              pkt_hdr.opcode,
              outcome.reply_flags | op.FLAG_BULK_REF,
              pkt_hdr.seq_id,
              pkt_hdr.context_id,
              ref_arr.as_bytes
            )
              when Ok(_)
                stats.replies_sent += 1_u64
                stats.bulk_tx_packets += 1_u64
              when Err(_)
                return Err("SHM queue #{qid} CompRing bulk ref push failed")
            end
          when None
            return Err("SHM queue #{qid} reply exceeds inline cap without BulkArena")
        end
      end
    end
    ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
  end

  Ok(stats)
end

# ============================================================================
# 3. Wire-Compatible TCP Stream Connection Runner (`serve_tcp_stream_session!`)
# ============================================================================

pub struct TcpStreamStats
  packets_handled: UInt64
  replies_sent: UInt64
  events_sent: UInt64
  authenticated: Bool
end

def read_one_stream_frame!(
  mut stream: net.TcpStream,
  max_packet_len: UInt32
) -> Result[Option[Array[UInt8]], String]
  # Read 32-byte `HeliosPacketHeader`
  hdr_arr = match stream.read_exact!(32)
    when Ok(b)  then b
    when Err(_) then return Ok(None) # clean EOF / peer disconnect
  end
  total_len = endian.read_le_u32(hdr_arr.as_bytes, 0_u64)
  if total_len < 32_u32 || total_len > max_packet_len
    return Err("stream packet total_len #{total_len} out of bounds [32..=#{max_packet_len}]")
  end
  payload_len = (total_len - 32_u32).to_i64
  mut frame = Array[UInt8].with_capacity(total_len.to_u64)
  for i in 0...32
    frame.push!(hdr_arr[i])
  end
  if payload_len > 0
    body = match stream.read_exact!(payload_len)
      when Ok(b)  then b
      when Err(_) then return Err("unexpected EOF reading stream payload")
    end
    for j in 0...payload_len
      frame.push!(body[j])
    end
  end
  Ok(Some(frame))
end

# Runs a complete wire-compatible TCP Helios GPU stream session until EOF, error, or `OP_CTRL_SHUTDOWN`.
pub def serve_tcp_stream_session!(
  mut stream: net.TcpStream,
  vm_id: StrView,
  now_unix_s: UInt64,
  now_mono_ns: UInt64,
  enable_crc: Bool,
  mut auth_mgr: sess.AuthManager,
  mut vram: ledger.HeliosVramLedger,
  mut drr: sched.DrrScheduler,
  mut spirv_cas: cache.SpirvCas,
  bda_allowed: Bool,
  cuda_available: Bool
) -> Result[TcpStreamStats, String]
  _ = stream.set_nodelay!(true)
  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, false, cuda_available)
  mut stats = TcpStreamStats.new(
    packets_handled: 0_u64,
    replies_sent: 0_u64,
    events_sent: 0_u64,
    authenticated: false
  )

  while !vm_sess.shutdown_requested?
    max_len = stream_active_packet_limit(vm_sess.is_authenticated?)
    frame = match try read_one_stream_frame!(mut stream, max_len)
      when Some(f) then f
      when None    then break
    end

    decoded = match pstream.decode_stream_packet_view(frame.as_bytes, max_len, enable_crc)
      when Ok(v)  then v
      when Err(_) then return Err("invalid Helios stream frame or CRC32C mismatch")
    end

    stats.packets_handled += 1_u64
    outcome = vm_sess.dispatch_packet!(
      decoded.opcode,
      decoded.context_id,
      1_u64,
      false,
      decoded.payload,
      now_unix_s,
      now_mono_ns,
      mut auth_mgr,
      mut vram,
      mut drr,
      mut spirv_cas,
      None
    )
    stats.authenticated = vm_sess.is_authenticated?

    match outcome.async_event
      when Some(evt)
        enc_evt = match pstream.encode_stream_packet(evt.opcode, op.FLAG_ASYNC_EVENT, 0_u64, decoded.context_id, evt.payload.as_bytes, enable_crc)
          when Ok(b)  then b
          when Err(_) then return Err("failed to encode async event stream packet")
        end
        match stream.write_all!(enc_evt.as_bytes)
          when Ok(_)  then stats.events_sent += 1_u64
          when Err(e) then return Err("stream event write failed: #{e.message}")
        end
      when None then ()
    end

    if (decoded.flags & op.FLAG_SYNC_REPLY) != 0_u16 && outcome.has_reply
      enc_rep = match pstream.encode_stream_packet(decoded.opcode, outcome.reply_flags, decoded.seq_id, decoded.context_id, outcome.reply_payload.as_bytes, enable_crc)
        when Ok(b)  then b
        when Err(_) then return Err("failed to encode reply stream packet")
      end
      match stream.write_all!(enc_rep.as_bytes)
        when Ok(_)  then stats.replies_sent += 1_u64
        when Err(e) then return Err("stream reply write failed: #{e.message}")
      end
    end
  end

  vm_sess.teardown!(mut vram, None)
  Ok(stats)
end

# Concurrent-safe TCP stream session backed by shared `Locked[VmRegistry]`:
# - Enforces `MAX_CONCURRENT_STREAM_CONNS = 64` across all connections (released via `defer`)
# - Uses real wall-clock Unix epoch seconds (`ostime.now_secs`) for auth ticket expiry
# - Shares `AuthManager` (blocking cross-connection `jti` replay), `HeliosVramLedger`,
#   `DrrScheduler`, and `SpirvCas` across all connections
# - Acquires `locked_reg.lock!` ONLY around short non-blocking dispatch/teardown ops,
#   NEVER across blocking socket reads/writes.
pub def serve_tcp_stream_session_locked!(
  mut stream: net.TcpStream,
  vm_id: StrView,
  enable_crc: Bool,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[TcpStreamStats, String]
  acquired = locked_reg.lock! do |mut reg|
    reg.try_acquire_stream_slot!
  end
  if !acquired
    return Err("max concurrent stream connections reached (64)")
  end
  defer {
    locked_reg.lock! do |mut reg|
      reg.release_stream_slot!
    end
  }

  _ = stream.set_nodelay!(true)
  bda_allowed = locked_reg.lock! do |reg|
    reg.host_cfg.bda_allowed?
  end
  cuda_ok = locked_reg.lock! do |reg|
    reg.cuda_available
  end
  has_real_gpus = locked_reg.lock! do |reg|
    reg.gpu_count > 0_u64
  end
  pref_gpu = locked_reg.lock! do |reg|
    reg.host_cfg.gpu_index
  end
  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, false, cuda_ok)
  if has_real_gpus
    _ = vm_sess.enable_real_vulkan!(pref_gpu)
  end
  mut stats = TcpStreamStats.new(
    packets_handled: 0_u64,
    replies_sent: 0_u64,
    events_sent: 0_u64,
    authenticated: false
  )

  while !vm_sess.shutdown_requested?
    max_len = stream_active_packet_limit(vm_sess.is_authenticated?)
    frame = match try read_one_stream_frame!(mut stream, max_len)
      when Some(f) then f
      when None    then break
    end

    decoded = match pstream.decode_stream_packet_view(frame.as_bytes, max_len, enable_crc)
      when Ok(v)  then v
      when Err(_)
        locked_reg.lock! do |mut reg|
          vm_sess.teardown!(mut reg.services.vram_ledger, None)
        end
        return Err("invalid Helios stream frame or CRC32C mismatch")
    end

    stats.packets_handled += 1_u64
    now_unix_s = ostime.now_secs.to_u64
    now_mono_ns = Clock.monotonic_ns.to_u64
    outcome = locked_reg.lock! do |mut reg|
      vm_sess.dispatch_with_services!(
        decoded.opcode,
        decoded.context_id,
        1_u64,
        false,
        decoded.payload,
        now_unix_s,
        now_mono_ns,
        mut reg.services,
        None
      )
    end
    stats.authenticated = vm_sess.is_authenticated?

    match outcome.async_event
      when Some(evt)
        enc_evt = match pstream.encode_stream_packet(evt.opcode, op.FLAG_ASYNC_EVENT, 0_u64, decoded.context_id, evt.payload.as_bytes, enable_crc)
          when Ok(b)  then b
          when Err(_)
            locked_reg.lock! do |mut reg|
              vm_sess.teardown!(mut reg.services.vram_ledger, None)
            end
            return Err("failed to encode async event stream packet")
        end
        match stream.write_all!(enc_evt.as_bytes)
          when Ok(_)  then stats.events_sent += 1_u64
          when Err(e)
            locked_reg.lock! do |mut reg|
              vm_sess.teardown!(mut reg.services.vram_ledger, None)
            end
            return Err("stream event write failed: #{e.message}")
        end
      when None then ()
    end

    if (decoded.flags & op.FLAG_SYNC_REPLY) != 0_u16 && outcome.has_reply
      enc_rep = match pstream.encode_stream_packet(decoded.opcode, outcome.reply_flags, decoded.seq_id, decoded.context_id, outcome.reply_payload.as_bytes, enable_crc)
        when Ok(b)  then b
        when Err(_)
          locked_reg.lock! do |mut reg|
            vm_sess.teardown!(mut reg.services.vram_ledger, None)
          end
          return Err("failed to encode reply stream packet")
      end
      match stream.write_all!(enc_rep.as_bytes)
        when Ok(_)  then stats.replies_sent += 1_u64
        when Err(e)
          locked_reg.lock! do |mut reg|
            vm_sess.teardown!(mut reg.services.vram_ledger, None)
          end
          return Err("stream reply write failed: #{e.message}")
      end
    end
  end

  locked_reg.lock! do |mut reg|
    vm_sess.teardown!(mut reg.services.vram_ledger, None)
  end
  Ok(stats)
end
