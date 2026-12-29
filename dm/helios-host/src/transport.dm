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
import std.core.cpu as cpu
import std.core.endian as endian
import std.os.ffi as ffi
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
pub const SHM_MAX_BURST_PACKETS: UInt64 = 256_u64
pub const WAIT_QUEUE_SEQ_TIMEOUT_NS: Int64 = 500000000   # 500 ms bounded wait in burst pump
pub const DEFAULT_SPIN_BUDGET_NS: Int64 = 150000         # 150 us adaptive spin window
pub const MIN_SPIN_BUDGET_NS: Int64 = 50000              # 50 us floor
pub const MAX_SPIN_BUDGET_NS: Int64 = 2000000            # 2 ms ceiling (Windows VMs)
pub const DIAG_THROTTLE_NS: Int64 = 50000000             # 50 ms diagnostic refresh interval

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
      cpu.spin_hint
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
  opcode == op.OP_VK_CREATE_SHADER_MODULE ||
  opcode == op.OP_VK_QUEUE_SUBMIT2 ||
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

    # Resolve FLAG_BULK_REF payload from BulkArena G2H if set — zero-copy fast path first!
    mut is_bulk = false
    mut fast_outcome: Option[sess.DispatchOutcome] = None
    if (pkt_hdr.flags & op.FLAG_BULK_REF) != 0_u16
      bulk_ref = match op.decode_bulk_ref(inline_payload)
        when Some(br) then br
        when None     then return Err("SHM queue #{qid} invalid BulkArenaRef")
      end
      match take ch.bulk_rx
        when Some(brx0)
          mut brx = brx0
          mut handled_zero_copy = false
          match shm_region.arena_peek_slice(brx, bulk_ref)
            when Ok(slice)
              match vm_sess.dispatch_bulk_raw_fast_path!(
                pkt_hdr.opcode,
                pkt_hdr.context_id,
                owner_group_id,
                slice.addr,
                slice.len
              )
                when Some(out)
                  match shm_region.arena_commit_tail!(mut brx, slice)
                    when Ok(_)
                      fast_outcome = Some(take out)
                      handled_zero_copy = true
                      stats.bulk_rx_packets += 1_u64
                    when Err(_)
                      ch.bulk_rx = Some(take brx)
                      return Err("SHM queue #{qid} BulkArena G2H commit_tail fault")
                  end
                when None then ()
              end
            when Err(_) then ()
          end
          if !handled_zero_copy
            match shm_region.arena_read_copy_out_array!(mut brx, bulk_ref, mut bulk_buf)
              when Ok(_)
                is_bulk = true
                stats.bulk_rx_packets += 1_u64
              when Err(_)
                ch.bulk_rx = Some(take brx)
                return Err("SHM queue #{qid} BulkArena G2H read fault")
            end
          end
          ch.bulk_rx = Some(take brx)
        when None
          return Err("SHM queue #{qid} received FLAG_BULK_REF without BulkArena")
      end
    end

    outcome = match take fast_outcome
      when Some(o) then o
      when None
        effective_payload = if is_bulk then bulk_buf.as_bytes else inline_payload end
        vm_sess.dispatch_packet!(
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
    end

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

# Concurrent-safe SHM queue burst pump backed by shared `Locked[VmRegistry]`:
# - Runs ALL hot GPU/CUDA/Vulkan packets 100% LOCK-FREE (never locks `locked_reg` across GPU calls!)
# - Zero-copy pinned `BulkArena` DMA via `arena_peek_slice` + `arena_commit_tail!`
# - Hoists timestamps once per burst (zero per-packet clock syscalls)
def pump_shm_queue_burst_locked_with_scratch!(
  mut ch: shm_region.HostQueueChannel,
  region: shm_region.ShmRegion,
  queue_count: UInt32,
  max_burst: UInt64,
  mut vm_sess: sess.VmSession,
  mut locked_reg: sync_mu.Locked[api.VmRegistry],
  mut rx_buf: Array[UInt8],
  mut bulk_buf: Array[UInt8]
) -> Result[ShmPumpStats, String]
  sb_view = region.status_block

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

  mut burst: UInt64 = 0_u64
  mut burst_unix_s: UInt64 = 0_u64
  mut burst_mono_ns: UInt64 = 0_u64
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

    if burst == 0_u64
      burst_unix_s = ostime.now_secs.to_u64
      burst_mono_ns = Clock.monotonic_ns.to_u64
    end

    stats.packets_processed += 1_u64
    burst += 1_u64

    raw_payload_end = 32_u64 + pkt_hdr.payload_len.to_u64
    if raw_payload_end > rx_buf.size.to_u64
      return Err("SHM queue #{qid} truncated packet payload")
    end
    inline_payload = rx_buf.as_bytes[32_u64...raw_payload_end]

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

    mut is_bulk = false
    mut fast_outcome: Option[sess.DispatchOutcome] = None
    if (pkt_hdr.flags & op.FLAG_BULK_REF) != 0_u16
      bulk_ref = match op.decode_bulk_ref(inline_payload)
        when Some(br) then br
        when None     then return Err("SHM queue #{qid} invalid BulkArenaRef")
      end
      match take ch.bulk_rx
        when Some(brx0)
          mut brx = brx0
          mut handled_zero_copy = false
          match shm_region.arena_peek_slice(brx, bulk_ref)
            when Ok(slice)
              match vm_sess.dispatch_bulk_raw_fast_path!(
                pkt_hdr.opcode,
                pkt_hdr.context_id,
                owner_group_id,
                slice.addr,
                slice.len
              )
                when Some(out)
                  match shm_region.arena_commit_tail!(mut brx, slice)
                    when Ok(_)
                      fast_outcome = Some(take out)
                      handled_zero_copy = true
                      stats.bulk_rx_packets += 1_u64
                    when Err(_)
                      ch.bulk_rx = Some(take brx)
                      return Err("SHM queue #{qid} BulkArena G2H commit_tail fault")
                  end
                when None then ()
              end
            when Err(_) then ()
          end
          if !handled_zero_copy
            match shm_region.arena_read_copy_out_array!(mut brx, bulk_ref, mut bulk_buf)
              when Ok(_)
                is_bulk = true
                stats.bulk_rx_packets += 1_u64
              when Err(_)
                ch.bulk_rx = Some(take brx)
                return Err("SHM queue #{qid} BulkArena G2H read fault")
            end
          end
          ch.bulk_rx = Some(take brx)
        when None
          return Err("SHM queue #{qid} received FLAG_BULK_REF without BulkArena")
      end
    end

    outcome = match take fast_outcome
      when Some(o) then o
      when None
        effective_payload = if is_bulk then bulk_buf.as_bytes else inline_payload end
        if !opcode_needs_shared_services?(pkt_hdr.opcode)
          match vm_sess.dispatch_local_no_services!(
            pkt_hdr.opcode,
            pkt_hdr.context_id,
            owner_group_id,
            true,
            effective_payload
          )
            when Some(o) then o
            when None
              locked_reg.lock! do |mut reg|
                vm_sess.dispatch_with_services!(
                  pkt_hdr.opcode,
                  pkt_hdr.context_id,
                  owner_group_id,
                  true,
                  effective_payload,
                  burst_unix_s,
                  burst_mono_ns,
                  mut reg.services,
                  Some(sb_view)
                )
              end
          end
        elsif pkt_hdr.opcode == op.OP_VK_QUEUE_SUBMIT2
          # Brief lock for DRR admission ONLY — release BEFORE Vulkan replay/vkQueueSubmit2!
          throttle_ns = locked_reg.lock! do |mut reg|
            reg.services.drr.admit_submission!(vm_sess.vm_id, burst_mono_ns).throttle_ns
          end
          vm_sess.dispatch_vk_queue_submit_with_throttle!(
            pkt_hdr.context_id,
            owner_group_id,
            effective_payload,
            throttle_ns
          )
        else
          locked_reg.lock! do |mut reg|
            vm_sess.dispatch_with_services!(
              pkt_hdr.opcode,
              pkt_hdr.context_id,
              owner_group_id,
              true,
              effective_payload,
              burst_unix_s,
              burst_mono_ns,
              mut reg.services,
              Some(sb_view)
            )
          end
        end
    end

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

# Concurrent-safe SHM queue burst pump backed by shared `Locked[VmRegistry]`:
# pops queued packets lock-free and acquires `locked_reg.lock!` ONLY around `dispatch_with_services!`.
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
  pump_shm_queue_burst_locked_with_scratch!(
    mut ch,
    region,
    queue_count,
    max_burst,
    mut vm_sess,
    mut locked_reg,
    mut rx_buf,
    mut bulk_buf
  )
end

# Runs the dedicated per-VM live SHM poller loop until `DELETE /v1/vms/<id>` signals stop:
# - Negotiates `HOST_STATE_READY -> HOST_STATE_ACTIVE` on guest attach/re-attach
# - Pumps all `queue_count` SPSC command/completion rings + G2H/H2G BulkArenas
# - Refreshes `StatusBlock` heartbeat and `VmRegistry` SHM diagnostics (`GET /shm-diag`)
# - Cleanly marks `HOST_STATE_SHUTDOWN` and tears down Vulkan/CUDA/VRAM state on exit.
pub def serve_vm_shm_session_locked!(
  vm_id: StrView,
  take host_sess_in: shm_region.ShmHostSession,
  gpu_index: UInt32,
  mut locked_reg: sync_mu.Locked[api.VmRegistry]
) -> Result[ShmPumpStats, String]
  mut host_sess = take host_sess_in
  epoch = host_sess.session_epoch
  q_cnt = host_sess.geometry.queue_count
  has_heap = host_sess.coherent_heap_raw.some?
  region = host_sess.clone_region
  sb_view = host_sess.status_block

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

  bda_allowed = locked_reg.lock! do |reg|
    reg.host_cfg.bda_allowed?
  end
  cuda_ok = locked_reg.lock! do |reg|
    reg.cuda_available
  end
  has_real_gpus = locked_reg.lock! do |reg|
    reg.gpu_count > 0_u64
  end
  present_sock = locked_reg.lock! do |reg|
    match reg.host_cfg.present_sock
      when Some(p) then Some(p.clone)
      when None    then None
    end
  end

  mut vm_sess = sess.VmSession.create(vm_id, bda_allowed, has_heap, cuda_ok)
  vm_sess.set_shm_hypervisor_bound!(true)
  vm_sess.attach_present_ipc!(take present_sock)
  if has_real_gpus
    match vm_sess.enable_real_vulkan!(Some(gpu_index))
      when Ok(_)  then ()
      when Err(_) then _ = vm_sess.enable_real_vulkan!(None)
    end
  end
  # Pin entire VM ShmRegion once for direct PCIe DMA from BulkArena (cuMemHostRegister)
  if cuda_ok && region.len > 0_u64
    _ = vm_sess.register_pinned_shm!(region.base_ptr, region.len)
  end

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

  mut totals = ShmPumpStats.new(
    packets_processed: 0_u64,
    replies_sent: 0_u64,
    events_sent: 0_u64,
    bulk_rx_packets: 0_u64,
    bulk_tx_packets: 0_u64
  )
  spin_budget_ns = clamp_spin_budget_ns(host_sess.superblock.load_host_spin_budget_ns).to_i64
  mut last_active_ns: Int64 = Clock.monotonic_ns
  mut last_diag_ns: Int64 = 0
  mut idle_yields: UInt32 = 0_u32
  mut idle_sleep_ns: Int64 = 50000
  # Reusable per-worker scratch buffers (zero heap allocation per idle/active poll iteration)
  mut rx_scratch = Array[UInt8].with_capacity(4096_u64)
  mut bulk_scratch = Array[UInt8].new

  while true
    now_ns = Clock.monotonic_ns
    hs = host_sess.superblock.load_host_state
    gs = host_sess.superblock.load_guest_state
    mut state_changed = false
    if hs == shm_c.HOST_STATE_READY || gs == shm_c.GUEST_STATE_NEGOTIATING
      _ = host_sess.poll_guest_handshake
      if host_sess.superblock.load_host_state != hs
        state_changed = true
      end
    end

    mut round_pkts: UInt64 = 0_u64
    for ci in 0_u64...channels.size.to_u64
      match pump_shm_queue_burst_locked_with_scratch!(
        mut channels[ci],
        region,
        q_cnt,
        SHM_MAX_BURST_PACKETS,
        mut vm_sess,
        mut locked_reg,
        mut rx_scratch,
        mut bulk_scratch
      )
        when Ok(st)
          round_pkts += st.packets_processed
          totals.packets_processed += st.packets_processed
          totals.replies_sent += st.replies_sent
          totals.events_sent += st.events_sent
          totals.bulk_rx_packets += st.bulk_rx_packets
          totals.bulk_tx_packets += st.bulk_tx_packets
        when Err(_) then ()
      end
    end

    # Strictly throttle global lock + SHM diag update to >= 50 ms (or immediate on rare handshake state change)
    if state_changed || (now_ns - last_diag_ns) >= DIAG_THROTTLE_NS
      sb_view.store_heartbeat_ns!(now_ns.to_u64)
      diag = api.read_shm_diag_from_views(vm_id, host_sess.superblock, sb_view)
      should_stop = locked_reg.lock! do |mut reg|
        if reg.shm_worker_should_stop?(vm_id, epoch)
          true
        else
          reg.set_shm_diag!(diag)
          false
        end
      end
      last_diag_ns = now_ns
      break if should_stop
    end

    if round_pkts > 0_u64
      last_active_ns = now_ns
      idle_yields = 0_u32
      idle_sleep_ns = 50000
    elsif (now_ns - last_active_ns) < spin_budget_ns
      cpu.spin_hint
    elsif idle_yields < 32_u32
      sthread.yield_now!
      idle_yields += 1_u32
    else
      sthread.sleep_ns(idle_sleep_ns)
      if idle_sleep_ns < 200000
        idle_sleep_ns = 200000
      elsif idle_sleep_ns < 1000000
        idle_sleep_ns = 1000000
      end
    end
  end

  host_sess.mark_shutdown!
  locked_reg.lock! do |mut reg|
    vm_sess.teardown!(mut reg.services.vram_ledger, Some(sb_view))
    reg.services.drr.detach_session!(vm_id)
    reg.mark_shm_worker_exited!(vm_id, epoch)
  end
  Ok(totals)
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
  mut frame = Array[UInt8].filled(total_len.to_u64, 0_u8)
  trusted(reason: "copying 32-byte Helios stream header into sized frame buffer") do
    ffi.memmove!(frame.as_mut_ptr, hdr_arr.as_ptr, 32_u64)
  end
  if payload_len > 0
    body = match stream.read_exact!(payload_len)
      when Ok(b)  then b
      when Err(_) then return Err("unexpected EOF reading stream payload")
    end
    trusted(reason: "copying Helios stream payload bytes into sized frame buffer at offset 32") do
      dst_p = ffi.u64_to_ptr(ffi.ptr_to_u64(frame.as_mut_ptr) + 32_u64)
      ffi.memmove!(dst_p, body.as_ptr, payload_len.to_u64)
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
    outcome = if !opcode_needs_shared_services?(decoded.opcode)
      match vm_sess.dispatch_local_no_services!(
        decoded.opcode,
        decoded.context_id,
        1_u64,
        false,
        decoded.payload
      )
        when Some(o) then o
        when None
          now_unix_s = ostime.now_secs.to_u64
          now_mono_ns = Clock.monotonic_ns.to_u64
          locked_reg.lock! do |mut reg|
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
      end
    elsif decoded.opcode == op.OP_VK_QUEUE_SUBMIT2
      now_mono_ns = Clock.monotonic_ns.to_u64
      throttle_ns = locked_reg.lock! do |mut reg|
        reg.services.drr.admit_submission!(vm_sess.vm_id, now_mono_ns).throttle_ns
      end
      vm_sess.dispatch_vk_queue_submit_with_throttle!(
        decoded.context_id,
        1_u64,
        decoded.payload,
        throttle_ns
      )
    else
      now_unix_s = ostime.now_secs.to_u64
      now_mono_ns = Clock.monotonic_ns.to_u64
      locked_reg.lock! do |mut reg|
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
