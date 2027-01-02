# Helios Host — Lock-Free Per-VM SHM Queue Poller & Zero-Copy BulkArena Pump
# Owns:    SPSC CmdRing/CompRing burst pumping, zero-copy G2H/H2G BulkArena transfer, adaptive spin-poll, StatusBlock heartbeat
# Flow:    guest SHM CmdRing -> shm_poller.pump_shm_queue_burst* -> VmSession (lock-free hot path) -> CompRing / H2G BulkArena
# Failure: ring/arena faults log structured dt.format_shm_error and return Err; worker marks HOST_STATE_SHUTDOWN & tears down on exit
# Debug:   HELIOS_DEBUG=shm|rpc traces burst traffic, BulkArena spills, and state transitions (0 ns when 0)

module HeliosHostShmPoller

import std.core.cpu as cpu
import std.os.time as ostime
import std.sync.mutex as sync_mu
import std.sync.thread as sthread
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import helios_shm.region as shm_region
import helios_proto.opcodes as op
import helios_proto.debug_trace as dt
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import session as sess
import control_api as api

pub const SHM_MAX_BURST_PACKETS: UInt64 = 256_u64
pub const WAIT_QUEUE_SEQ_TIMEOUT_NS: Int64 = 500000000   # 500 ms bounded wait in burst pump
pub const DEFAULT_SPIN_BUDGET_NS: Int64 = 150000         # 150 us adaptive spin window
pub const MIN_SPIN_BUDGET_NS: Int64 = 50000              # 50 us floor
pub const MAX_SPIN_BUDGET_NS: Int64 = 2000000            # 2 ms ceiling (Windows VMs)
pub const DIAG_THROTTLE_NS: Int64 = 50000000             # 50 ms diagnostic refresh interval
const H2G_BULK_WRITE_TIMEOUT_NS: UInt64 = 2000000000_u64 # 2 s bounded H2G BulkArena spill wait

# ============================================================================
# 1. Formally Verified SHM Queue, Reply-Fit, Lock-Free Routing & Spin Kernels
# ============================================================================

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

# Proves whether a reply payload fits inside an H2G `BulkArena` `max_slice_len` without overflowing.
pub verified total def shm_reply_fits_bulk?(payload_len: UInt64, max_slice_len: UInt64) -> res: Bool
  ensures res == (payload_len > 0_u64 && payload_len <= max_slice_len)

  payload_len > 0_u64 && payload_len <= max_slice_len
end

pub verified total def opcode_needs_shared_services?(opcode: UInt16) -> res: Bool
  ensures (opcode == 0x0001_u16 ==> res == true)
  ensures (opcode == 0x0002_u16 ==> res == false)
  ensures (opcode == 0x0A12_u16 ==> res == false)
  ensures (opcode == 0x0A1F_u16 ==> res == false)

  opcode == op.OP_CTRL_AUTH_HELLO ||
  opcode == op.OP_CTRL_DESTROY_CONTEXT ||
  opcode == op.OP_VK_DESTROY_INSTANCE ||
  opcode == op.OP_VK_DESTROY_DEVICE ||
  opcode == op.OP_VK_ALLOCATE_MEMORY ||
  opcode == op.OP_VK_FREE_MEMORY ||
  opcode == op.OP_VK_DESTROY_IMAGE ||
  opcode == op.OP_VK_CREATE_SHADER_MODULE ||
  opcode == op.OP_VK_CREATE_SHADER_MODULE_BY_HASH ||
  opcode == op.OP_VK_QUEUE_SUBMIT2 ||
  opcode == op.OP_WDDM_CREATE_STANDARD_SURFACE ||
  opcode == op.OP_WDDM_RELEASE_SHARED_SURFACE ||
  opcode == op.OP_CUDA_DEVICE_TOTAL_MEM ||
  opcode == op.OP_CUDA_CTX_DESTROY ||
  opcode == op.OP_CUDA_MEM_GET_INFO ||
  opcode == op.OP_CUDA_MEM_ALLOC ||
  opcode == op.OP_CUDA_MEM_FREE
end

pub verified total def clamp_spin_budget_ns(raw_ns: UInt64) -> res: UInt64
  ensures res >= 50000_u64 && res <= 2000000_u64
  ensures (raw_ns == 0_u64 ==> res == 150000_u64)

  if raw_ns == 0_u64
    150000_u64
  elsif raw_ns < 50000_u64
    50000_u64
  elsif raw_ns > 2000000_u64
    2000000_u64
  else
    raw_ns
  end
end

pub verified total def queue_fault_mask_mark(mask: UInt64, q_idx: UInt64) -> res: UInt64
  ensures (q_idx >= 64_u64 ==> res == mask)

  if q_idx < 64_u64 then mask | (1_u64 << q_idx) else mask end
end

pub verified total def queue_is_quarantined?(mask: UInt64, q_idx: UInt64) -> res: Bool
  ensures (q_idx >= 64_u64 ==> res == false)
  ensures (mask == 0_u64 ==> res == false)

  mask != 0_u64 && q_idx < 64_u64 && ((mask >> q_idx) & 1_u64) != 0_u64
end

pub verified total def should_reset_quarantine?(prev_host_state: UInt32, next_host_state: UInt32, prev_guest_state: UInt32) -> res: Bool
  ensures (prev_guest_state == 1_u32 ==> res == true)
  ensures (prev_host_state != next_host_state ==> res == true)
  ensures (prev_host_state == next_host_state && prev_guest_state != 1_u32 ==> res == false)

  prev_host_state != next_host_state || prev_guest_state == 1_u32
end

# ============================================================================
# 2. Cross-Queue Causal Barrier & Pump Counters
# ============================================================================

pub struct ShmPumpStats
  packets_processed: UInt64
  replies_sent: UInt64
  events_sent: UInt64
  bulk_rx_packets: UInt64
  bulk_tx_packets: UInt64
end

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
    return false if Clock.monotonic_ns >= deadline
    if iters < 64_u32
      cpu.spin_hint
      iters += 1_u32
    elsif iters < 96_u32
      sthread.yield_now!
      iters += 1_u32
    else
      sthread.sleep_ns(sleep_ns)
      if sleep_ns < 100000 then sleep_ns = sleep_ns * 2 end
    end
  end
  true
end

# ============================================================================
# 3. Modular BulkArena G2H Fast-Path, Async Event & H2G Reply Emitters
# ============================================================================

enum BulkRxResult =
  | Inline
  | CopiedBulk
  | FastHandled(sess.DispatchOutcome)

def resolve_bulk_rx_or_fast_path!(
  mut ch: shm_region.HostQueueChannel,
  qid: UInt16,
  pkt_hdr: shm_layout.HeliosPacketHeader,
  owner_group_id: UInt64,
  inline_payload: Bytes,
  mut vm_sess: sess.VmSession,
  mut bulk_buf: Array[UInt8],
  mut stats: ShmPumpStats
) -> Result[BulkRxResult, String]
  return Ok(BulkRxResult::Inline) if (pkt_hdr.flags & op.FLAG_BULK_REF) == 0_u16
  bulk_ref = match op.decode_bulk_ref(inline_payload)
    when Some(br) then br
    when None     then return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_INVALID_ARENA_REF, "invalid BulkArenaRef"))
  end
  match take ch.bulk_rx
    when Some(brx0)
      mut brx = brx0
      match shm_region.arena_peek_slice(brx, bulk_ref)
        when Ok(slice)
          match vm_sess.dispatch_bulk_raw_fast_path!(pkt_hdr.opcode, pkt_hdr.context_id, owner_group_id, slice.addr, slice.len)
            when Some(out)
              match shm_region.arena_commit_tail!(mut brx, slice)
                when Ok(_)
                  ch.bulk_rx = Some(take brx)
                  stats.bulk_rx_packets += 1_u64
                  return Ok(BulkRxResult::FastHandled(take out))
                when Err(_)
                  ch.bulk_rx = Some(take brx)
                  return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_CORRUPT_ARENA_CURSOR, "BulkArena G2H commit_tail fault"))
              end
            when None then ()
          end
        when Err(_) then ()
      end
      rd_res = shm_region.arena_read_copy_out_array!(mut brx, bulk_ref, mut bulk_buf)
      ch.bulk_rx = Some(take brx)
      match rd_res
        when Ok(_)
          stats.bulk_rx_packets += 1_u64
          Ok(BulkRxResult::CopiedBulk)
        when Err(_)
          Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_INVALID_ARENA_REF, "BulkArena G2H read fault"))
      end
    when None
      Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PROTOCOL_VIOLATION, "FLAG_BULK_REF without BulkArena"))
  end
end

def try_emit_fast_h2g_bulk_reply!(
  mut ch: shm_region.HostQueueChannel,
  qid: UInt16,
  pkt_hdr: shm_layout.HeliosPacketHeader,
  owner_group_id: UInt64,
  inline_payload: Bytes,
  mut vm_sess: sess.VmSession,
  mut stats: ShmPumpStats
) -> Result[Bool, String]
  return Ok(false) if (pkt_hdr.flags & op.FLAG_SYNC_REPLY) == 0_u16 || (pkt_hdr.flags & op.FLAG_BULK_REF) != 0_u16
  opc = pkt_hdr.opcode
  if opc != op.OP_CUDA_MEMCPY_DTOH && opc != op.OP_CUDA_MEMCPY_DTOH_ASYNC && opc != op.OP_VK_READ_MEMORY_RANGE
    return Ok(false)
  end
  match take ch.bulk_tx
    when None then Ok(false)
    when Some(btx0)
      mut btx = btx0
      max_slice = btx.max_slice_len.to_u64
      comp_max_inline = ch.comp_tx.max_inline_packet_bytes
      mut fast_opt = vm_sess.try_fast_h2g_bulk_reply!(opc, pkt_hdr.context_id, owner_group_id, inline_payload, comp_max_inline, max_slice)
      mut write_res: Option[Result[shm_layout.BulkArenaRef, String]] = None
      match take fast_opt
        when None then ()
        when Some(fast)
          match shm_region.arena_write_header_and_raw_blocking!(
            mut btx, fast.header_bytes.as_bytes, fast.payload_ptr, fast.payload_len, true, H2G_BULK_WRITE_TIMEOUT_NS
          )
            when Ok(r)  then write_res = Some(Ok(r))
            when Err(_) then write_res = Some(Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PACKET_TOO_LARGE, "fast H2G BulkArena write failed len=#{fast.payload_len}")))
          end
      end
      ch.bulk_tx = Some(take btx)
      match take write_res
        when None then Ok(false)
        when Some(wres)
          match wres
            when Err(e) then Err(e)
            when Ok(bref)
              ref_fixed = op.encode_bulk_ref(bref)
              mut ref_arr = Array[UInt8].with_capacity(16_u64)
              for ri in 0...16
                ref_arr.push!(ref_fixed[ri])
              end
              match shm_region.ring_push_blocking_bytes!(
                mut ch.comp_tx, pkt_hdr.opcode, op.FLAG_BULK_REF, pkt_hdr.seq_id, pkt_hdr.context_id, ref_arr.as_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS
              )
                when Ok(_)
                  stats.replies_sent += 1_u64
                  stats.bulk_tx_packets += 1_u64
                  Ok(true)
                when Err(_)
                  Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_TIMEOUT, "CompRing fast H2G bulk ref push failed"))
              end
          end
      end
  end
end

def emit_shm_async_event_and_reply!(
  mut ch: shm_region.HostQueueChannel,
  qid: UInt16,
  pkt_hdr: shm_layout.HeliosPacketHeader,
  outcome: sess.DispatchOutcome,
  mut stats: ShmPumpStats
) -> Result[Unit, String]
  match outcome.async_event
    when Some(evt)
      _ = shm_region.ring_try_push_bytes!(
        mut ch.comp_tx, evt.opcode, op.FLAG_ASYNC_EVENT, 0_u64, pkt_hdr.context_id, evt.payload.as_bytes
      )
      stats.events_sent += 1_u64
    when None then ()
  end
  return Ok(Unit) if (pkt_hdr.flags & op.FLAG_SYNC_REPLY) == 0_u16 || !outcome.has_reply

  # CRITICAL: Use `ch.comp_tx.max_inline_packet_bytes` (NOT `cmd_rx`!) since CompRing can be smaller than CmdRing!
  comp_max_inline = ch.comp_tx.max_inline_packet_bytes
  rep_bytes = outcome.reply_payload.as_bytes
  if comp_max_inline >= 32_u64 && shm_reply_fits_inline?(rep_bytes.size, comp_max_inline)
    match shm_region.ring_push_blocking_bytes!(
      mut ch.comp_tx, pkt_hdr.opcode, outcome.reply_flags, pkt_hdr.seq_id, pkt_hdr.context_id, rep_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS
    )
      when Ok(_)
        stats.replies_sent += 1_u64
        return Ok(Unit)
      when Err(_)
        return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PACKET_TOO_LARGE, "CompRing inline push failed len=#{rep_bytes.size}"))
    end
  end

  # Spill large reply (e.g. >= 64 KiB CUDA DtoH / Vulkan readback) into H2G BulkArena with bounded wait.
  # CRITICAL: If `rep_bytes.size` exceeds `btx.max_slice_len` (or no BulkArena is present), the SHM rings
  # and BulkArena cursors are completely healthy — send an inline `FLAG_ERROR` reply instead of quarantining
  # the queue so a single oversized guest request cannot brick shared/reused queues!
  match take ch.bulk_tx
    when Some(btx0)
      mut btx = btx0
      max_slice = btx.max_slice_len.to_u64
      if !shm_reply_fits_bulk?(rep_bytes.size, max_slice)
        ch.bulk_tx = Some(take btx)
        dt.log_error_line(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PACKET_TOO_LARGE, "reply len=#{rep_bytes.size} exceeds H2G BulkArena max_slice=#{max_slice} op=#{pkt_hdr.opcode} ctx=#{pkt_hdr.context_id}; returning FLAG_ERROR without quarantining"))
        err_rep = sess.encode_error_payload(-13_i32, op.HeliosErrorCode::MalformedPayload, "reply exceeds H2G BulkArena max_slice")
        match shm_region.ring_push_blocking_bytes!(
          mut ch.comp_tx, pkt_hdr.opcode, op.FLAG_ERROR, pkt_hdr.seq_id, pkt_hdr.context_id, err_rep.as_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS
        )
          when Ok(_)
            stats.replies_sent += 1_u64
            Ok(Unit)
          when Err(_)
            Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_TIMEOUT, "CompRing inline FLAG_ERROR push failed after oversized H2G reply"))
        end
      else
        bref_res = shm_region.arena_write_blocking_bytes!(mut btx, rep_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS)
        ch.bulk_tx = Some(take btx)
        bref = match bref_res
          when Ok(r)  then r
          when Err(_) then return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PACKET_TOO_LARGE, "BulkArena H2G spill failed len=#{rep_bytes.size}"))
        end
        ref_fixed = op.encode_bulk_ref(bref)
        mut ref_arr = Array[UInt8].with_capacity(16_u64)
        for ri in 0...16
          ref_arr.push!(ref_fixed[ri])
        end
        match shm_region.ring_push_blocking_bytes!(
          mut ch.comp_tx, pkt_hdr.opcode, outcome.reply_flags | op.FLAG_BULK_REF, pkt_hdr.seq_id, pkt_hdr.context_id, ref_arr.as_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS
        )
          when Ok(_)
            stats.replies_sent += 1_u64
            stats.bulk_tx_packets += 1_u64
            Ok(Unit)
          when Err(_)
            Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_TIMEOUT, "CompRing H2G bulk ref push failed"))
        end
      end
    when None
      dt.log_error_line(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_PACKET_TOO_LARGE, "reply len=#{rep_bytes.size} exceeds CompRing cap #{comp_max_inline} without BulkArena op=#{pkt_hdr.opcode} ctx=#{pkt_hdr.context_id}; returning FLAG_ERROR without quarantining"))
      err_rep = sess.encode_error_payload(-13_i32, op.HeliosErrorCode::MalformedPayload, "reply exceeds CompRing cap without BulkArena")
      match shm_region.ring_push_blocking_bytes!(
        mut ch.comp_tx, pkt_hdr.opcode, op.FLAG_ERROR, pkt_hdr.seq_id, pkt_hdr.context_id, err_rep.as_bytes, true, H2G_BULK_WRITE_TIMEOUT_NS
      )
        when Ok(_)
          stats.replies_sent += 1_u64
          Ok(Unit)
        when Err(_)
          Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_TIMEOUT, "CompRing inline FLAG_ERROR push failed without BulkArena"))
      end
  end
end

def dispatch_locked_packet!(
  pkt_hdr: shm_layout.HeliosPacketHeader,
  owner_group_id: UInt64,
  effective_payload: Bytes,
  burst_unix_s: UInt64,
  burst_mono_ns: UInt64,
  sb_view: shm_layout.StatusBlockView,
  mut vm_sess: sess.VmSession,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> sess.DispatchOutcome
  if !opcode_needs_shared_services?(pkt_hdr.opcode)
    match vm_sess.dispatch_local_no_services!(pkt_hdr.opcode, pkt_hdr.context_id, owner_group_id, true, effective_payload)
      when Some(o) then return o
      when None    then ()
    end
  elsif pkt_hdr.opcode == op.OP_VK_QUEUE_SUBMIT2
    throttle_ns = locked_reg.lock! do |mut reg|
      reg.services.drr.admit_submission!(vm_sess.vm_id, burst_mono_ns).throttle_ns
    end
    return vm_sess.dispatch_vk_queue_submit_with_throttle!(pkt_hdr.context_id, owner_group_id, effective_payload, throttle_ns)
  end
  locked_reg.lock! do |mut reg|
    vm_sess.dispatch_with_services!(
      pkt_hdr.opcode, pkt_hdr.context_id, owner_group_id, true,
      effective_payload, burst_unix_s, burst_mono_ns, mut reg.services, Some(sb_view)
    )
  end
end

# ============================================================================
# 4. Single-Burst Pumps & Dedicated Per-VM Live SHM Poller Loop
# ============================================================================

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
  mut stats = ShmPumpStats.new(packets_processed: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, bulk_rx_packets: 0_u64, bulk_tx_packets: 0_u64)
  qid = ch.queue_id.to_u16
  owner_group_id = ch.queue_id.to_u64 + 1_u64
  mut rx_buf = Array[UInt8].with_capacity(4096_u64)
  mut bulk_buf = Array[UInt8].new
  mut burst: UInt64 = 0_u64
  limit = if max_burst > SHM_MAX_BURST_PACKETS then SHM_MAX_BURST_PACKETS else max_burst end

  while burst < limit
    pkt_hdr = match shm_region.ring_try_pop_array!(mut ch.cmd_rx, mut rx_buf)
      when Ok(opt)
        match opt
          when Some(h) then h
          when None    then break
        end
      when Err(_) then return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_CORRUPT_RING_CURSOR, "CmdRing pop fault"))
    end
    stats.packets_processed += 1_u64
    burst += 1_u64
    raw_end = 32_u64 + pkt_hdr.payload_len.to_u64
    return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_MALFORMED_PACKET, "truncated inline payload")) if raw_end > rx_buf.size.to_u64
    inline_payload = rx_buf.as_bytes[32_u64...raw_end]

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

    if try try_emit_fast_h2g_bulk_reply!(mut ch, qid, pkt_hdr, owner_group_id, inline_payload, mut vm_sess, mut stats)
      ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
      next
    end

    bulk_res = try resolve_bulk_rx_or_fast_path!(mut ch, qid, pkt_hdr, owner_group_id, inline_payload, mut vm_sess, mut bulk_buf, mut stats)
    outcome = match take bulk_res
      when BulkRxResult::FastHandled(o) then o
      when BulkRxResult::CopiedBulk
        vm_sess.dispatch_packet!(pkt_hdr.opcode, pkt_hdr.context_id, owner_group_id, true, bulk_buf.as_bytes, now_unix_s, now_mono_ns, mut auth_mgr, mut vram, mut drr, mut spirv_cas, Some(sb_view))
      when BulkRxResult::Inline
        vm_sess.dispatch_packet!(pkt_hdr.opcode, pkt_hdr.context_id, owner_group_id, true, inline_payload, now_unix_s, now_mono_ns, mut auth_mgr, mut vram, mut drr, mut spirv_cas, Some(sb_view))
    end
    try emit_shm_async_event_and_reply!(mut ch, qid, pkt_hdr, take outcome, mut stats)
    ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
  end
  Ok(stats)
end

def pump_shm_queue_burst_locked_with_scratch!(
  mut ch: shm_region.HostQueueChannel,
  region: shm_region.ShmRegion,
  queue_count: UInt32,
  max_burst: UInt64,
  debug_mask: UInt32,
  mut vm_sess: sess.VmSession,
  mut locked_reg: sync_mu.Locked[api.VmRegistry],
  mut rx_buf: Array[UInt8],
  mut bulk_buf: Array[UInt8]
) -> Result[ShmPumpStats, String]
  sb_view = region.status_block
  mut stats = ShmPumpStats.new(packets_processed: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, bulk_rx_packets: 0_u64, bulk_tx_packets: 0_u64)
  qid = ch.queue_id.to_u16
  owner_group_id = ch.queue_id.to_u64 + 1_u64
  mut burst: UInt64 = 0_u64
  mut burst_unix_s: UInt64 = 0_u64
  mut burst_mono_ns: UInt64 = 0_u64
  limit = if max_burst > SHM_MAX_BURST_PACKETS then SHM_MAX_BURST_PACKETS else max_burst end

  while burst < limit
    pkt_hdr = match shm_region.ring_try_pop_array!(mut ch.cmd_rx, mut rx_buf)
      when Ok(opt)
        match opt
          when Some(h) then h
          when None    then break
        end
      when Err(_) then return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_CORRUPT_RING_CURSOR, "CmdRing pop fault"))
    end
    if burst == 0_u64
      burst_unix_s = ostime.now_secs.to_u64
      burst_mono_ns = Clock.monotonic_ns.to_u64
    end
    stats.packets_processed += 1_u64
    burst += 1_u64
    raw_end = 32_u64 + pkt_hdr.payload_len.to_u64
    return Err(dt.format_shm_error("helios-host", qid.to_u32, dt.SHM_FAULT_MALFORMED_PACKET, "truncated inline payload")) if raw_end > rx_buf.size.to_u64
    inline_payload = rx_buf.as_bytes[32_u64...raw_end]

    if debug_mask != 0_u32
      dt.trace_rpc_line(debug_mask, "helios-host", pkt_hdr.context_id, pkt_hdr.opcode, pkt_hdr.seq_id, "q=#{qid} len=#{pkt_hdr.payload_len}")
    end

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

    if try try_emit_fast_h2g_bulk_reply!(mut ch, qid, pkt_hdr, owner_group_id, inline_payload, mut vm_sess, mut stats)
      ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
      next
    end

    bulk_res = try resolve_bulk_rx_or_fast_path!(mut ch, qid, pkt_hdr, owner_group_id, inline_payload, mut vm_sess, mut bulk_buf, mut stats)
    outcome = match take bulk_res
      when BulkRxResult::FastHandled(o) then o
      when BulkRxResult::CopiedBulk
        dispatch_locked_packet!(pkt_hdr, owner_group_id, bulk_buf.as_bytes, burst_unix_s, burst_mono_ns, sb_view, mut vm_sess, mut locked_reg)
      when BulkRxResult::Inline
        dispatch_locked_packet!(pkt_hdr, owner_group_id, inline_payload, burst_unix_s, burst_mono_ns, sb_view, mut vm_sess, mut locked_reg)
    end
    try emit_shm_async_event_and_reply!(mut ch, qid, pkt_hdr, take outcome, mut stats)
    ch.cmd_rx.publish_consumed_seq!(pkt_hdr.seq_id)
  end
  Ok(stats)
end

pub def pump_shm_queue_burst_locked!(
  mut ch: shm_region.HostQueueChannel,
  region: shm_region.ShmRegion,
  queue_count: UInt32,
  max_burst: UInt64,
  mut vm_sess: sess.VmSession,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[ShmPumpStats, String]
  mut rx_buf = Array[UInt8].with_capacity(4096_u64)
  mut bulk_buf = Array[UInt8].new
  pump_shm_queue_burst_locked_with_scratch!(mut ch, region, queue_count, max_burst, 0_u32, mut vm_sess, mut locked_reg, mut rx_buf, mut bulk_buf)
end

def create_worker_vm_session!(
  vm_id: StrView,
  gpu_index: UInt32,
  has_heap: Bool,
  coherent_heap_off: UInt64,
  region: shm_region.ShmRegion,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> sess.VmSession
  (bda_allowed, cuda_ok, has_real_gpus, present_sock, irq_sock) = locked_reg.lock! do |reg|
    ps = match reg.host_cfg.present_sock
      when Some(p) then Some(p.clone)
      when None    then None
    end
    isock = match reg.find_vm(vm_id)
      when Some(v) then v.irq_sock_path
      when None    then None
    end
    (reg.host_cfg.bda_allowed?, reg.cuda_available, reg.gpu_count > 0_u64, take ps, take isock)
  end
  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, has_heap, cuda_ok)
  vm_sess.set_shm_hypervisor_bound!(true)
  vm_sess.attach_present_ipc!(take present_sock)
  _ = vm_sess.attach_wddm_irq_sock!(take irq_sock)
  if has_real_gpus
    match vm_sess.enable_real_vulkan!(Some(gpu_index))
      when Ok(_)  then ()
      when Err(_) then _ = vm_sess.enable_real_vulkan!(None)
    end
  end
  if region.len > 0_u64
    vm_sess.set_shm_coherent_heap_offset!(coherent_heap_off)
    vm_sess.set_status_block_addr!(region.status_block.addr)
    _ = vm_sess.register_pinned_shm!(region.base_ptr, region.len)
  end
  vm_sess
end

def update_shm_diag_and_check_stop!(
  vm_id: StrView,
  epoch: UInt64,
  now_ns: Int64,
  host_sess: shm_region.ShmHostSession,
  sb_view: shm_layout.StatusBlockView,
  gpu_counters: sess.GpuExecCounters,
  faulted_queues_mask: UInt64,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Bool
  sb_view.store_heartbeat_ns!(now_ns.to_u64)
  mut diag = api.read_shm_diag_from_views_with_faults(vm_id, host_sess.superblock, sb_view, faulted_queues_mask)
  diag.active_contexts = gpu_counters.active_contexts
  diag.max_contexts = gpu_counters.max_contexts
  diag.context_cap_rejections = gpu_counters.context_cap_rejections
  locked_reg.lock! do |mut reg|
    if reg.shm_worker_should_stop?(vm_id, epoch)
      true
    else
      reg.set_shm_diag!(diag)
      reg.set_vm_gpu_counters!(vm_id, gpu_counters)
      false
    end
  end
end

pub def serve_vm_shm_session_locked!(
  vm_id: StrView,
  take host_sess_in: shm_region.ShmHostSession,
  gpu_index: UInt32,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[ShmPumpStats, String]
  mut host_sess = take host_sess_in
  epoch = host_sess.session_epoch
  q_cnt = host_sess.geometry.queue_count
  region = host_sess.clone_region
  sb_view = host_sess.status_block
  debug_mask = dt.debug_mask_from_env

  early_stop = locked_reg.lock! do |reg|
    reg.shm_worker_should_stop?(vm_id, epoch)
  end
  if early_stop
    host_sess.mark_shutdown!
    locked_reg.lock! do |mut reg|
      reg.mark_shm_worker_exited!(vm_id, epoch)
    end
    return Ok(ShmPumpStats.new(packets_processed: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, bulk_rx_packets: 0_u64, bulk_tx_packets: 0_u64))
  end

  has_coh = host_sess.coherent_heap_raw.some?
  coh_min_off = if has_coh then host_sess.geometry.coherent_heap_offset else region.len end
  mut vm_sess = create_worker_vm_session!(vm_id, gpu_index, has_coh, coh_min_off, region, mut locked_reg)
  mut channels = Array[shm_region.HostQueueChannel].with_capacity(q_cnt.to_u64)
  for qi in 0_u32...q_cnt
    match host_sess.take_queue_channel!(qi)
      when Ok(ch) then channels.push!(take ch)
      when Err(_) then break
    end
  end
  locked_reg.lock! do |mut reg|
    reg.services.drr.attach_session!(vm_id)
  end

  mut totals = ShmPumpStats.new(packets_processed: 0_u64, replies_sent: 0_u64, events_sent: 0_u64, bulk_rx_packets: 0_u64, bulk_tx_packets: 0_u64)
  spin_budget_ns = clamp_spin_budget_ns(host_sess.superblock.load_host_spin_budget_ns).to_i64
  mut last_active_ns: Int64 = Clock.monotonic_ns
  mut last_diag_ns: Int64 = 0
  mut idle_yields: UInt32 = 0_u32
  mut idle_sleep_ns: Int64 = 50000
  mut rx_scratch = Array[UInt8].with_capacity(4096_u64)
  mut bulk_scratch = Array[UInt8].new
  mut faulted_queues_mask: UInt64 = 0_u64
  mut prev_guest_state: UInt32 = 0_u32

  while true
    now_ns = Clock.monotonic_ns
    hs = host_sess.superblock.load_host_state
    gs = host_sess.superblock.load_guest_state
    mut state_changed = false
    if hs == shm_c.HOST_STATE_READY || gs == shm_c.GUEST_STATE_NEGOTIATING
      if hs == shm_c.HOST_STATE_ACTIVE && gs == shm_c.GUEST_STATE_NEGOTIATING && prev_guest_state != shm_c.GUEST_STATE_NEGOTIATING
        locked_reg.lock! do |mut reg|
          _ = vm_sess.reset_guest_boot_session!(mut reg.services.vram_ledger, Some(sb_view))
        end
        faulted_queues_mask = 0_u64
        state_changed = true
      end
      _ = host_sess.poll_guest_handshake
      next_hs = host_sess.superblock.load_host_state
      if should_reset_quarantine?(hs, next_hs, gs)
        state_changed = true
        faulted_queues_mask = 0_u64
        dt.trace_category_line(debug_mask, dt.TRACE_SHM, "helios-host", "handshake", "vm=#{vm_id} state=#{hs}->#{next_hs} gs=#{gs}")
      end
    end
    prev_guest_state = gs

    mut round_pkts: UInt64 = 0_u64
    for ci in 0_u64...channels.size.to_u64
      next if queue_is_quarantined?(faulted_queues_mask, ci)
      match pump_shm_queue_burst_locked_with_scratch!(mut channels[ci], region, q_cnt, SHM_MAX_BURST_PACKETS, debug_mask, mut vm_sess, mut locked_reg, mut rx_scratch, mut bulk_scratch)
        when Ok(st)
          round_pkts += st.packets_processed
          totals.packets_processed += st.packets_processed
          totals.replies_sent += st.replies_sent
          totals.events_sent += st.events_sent
          totals.bulk_rx_packets += st.bulk_rx_packets
          totals.bulk_tx_packets += st.bulk_tx_packets
        when Err(err_msg)
          dt.log_error_line("#{err_msg}; quarantining q=#{ci}")
          faulted_queues_mask = queue_fault_mask_mark(faulted_queues_mask, ci)
      end
    end
    if vm_sess.take_boot_reset_occurred!
      faulted_queues_mask = 0_u64
      state_changed = true
    end
    vm_sess.poll_pending_sync_slots!(Some(sb_view))
    if vm_sess.poll_dirql_present_flip!(Some(sb_view))
      round_pkts += 1_u64
    end

    if state_changed || (now_ns - last_diag_ns) >= DIAG_THROTTLE_NS
      last_diag_ns = now_ns
      _ = vm_sess.ensure_wddm_irq_connected!
      break if update_shm_diag_and_check_stop!(vm_id, epoch, now_ns, host_sess, sb_view, vm_sess.gpu_counters, faulted_queues_mask, mut locked_reg)
    end

    if round_pkts > 0_u64
      last_active_ns = now_ns
      idle_yields = 0_u32
      idle_sleep_ns = 50000
    elsif (now_ns - last_active_ns) < spin_budget_ns then cpu.spin_hint
    elsif idle_yields < 32_u32
      sthread.yield_now!
      idle_yields += 1_u32
    elsif vm_sess.poll_wddm_doorbells!(1_i32)
      _ = vm_sess.poll_dirql_present_flip!(Some(sb_view))
      last_active_ns = now_ns
      idle_yields = 0_u32
    else
      sthread.sleep_ns(idle_sleep_ns)
      if idle_sleep_ns < 200000 then idle_sleep_ns = 200000 elsif idle_sleep_ns < 1000000 then idle_sleep_ns = 1000000 end
    end
  end

  host_sess.mark_shutdown!
  locked_reg.lock! do |mut reg|
    reg.set_vm_gpu_counters!(vm_id, vm_sess.gpu_counters)
    vm_sess.teardown!(mut reg.services.vram_ledger, Some(sb_view))
    reg.services.drr.detach_session!(vm_id)
    reg.mark_shm_worker_exited!(vm_id, epoch)
  end
  Ok(totals)
end
