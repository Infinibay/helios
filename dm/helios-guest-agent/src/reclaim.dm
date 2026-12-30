# Helios Guest Agent — Dead-Client Queue & BulkArena Epoch Reclamation
# Owns:    reclaim_queues_for_epoch, ring/arena cursor resync for crashed guest processes
# Flow:    lease / unix_server disconnect handler -> reclaim -> helios-shm cursors
# Failure: safely resets abandoned queues without disrupting active sibling queues
# Debug:   HELIOS_DEBUG=shm (verified by tests/lease_reclaim_test.dm)

module HeliosGuestAgentReclaim

import helios_shm.constants as shm_c
import helios_shm.region as shm_reg
import helios_proto.opcodes as proto_op

# ============================================================================
# 1. Formally Verified Queue Range Bounds Kernel
# ============================================================================

# Overflow-safe exclusive end queue index clamped to `MAX_QUEUES` (64).
pub verified total def reclaim_end_queue(queue_start: UInt64, queue_count: UInt64) -> res: UInt64
  requires queue_start <= 64_u64 && queue_count <= 64_u64
  ensures  res >= queue_start && res <= 64_u64
  ensures  (queue_start + queue_count <= 64_u64 ==> res == queue_start + queue_count)
  ensures  (queue_start + queue_count > 64_u64 ==> res == 64_u64)

  if queue_start + queue_count > 64_u64
    64_u64
  else
    queue_start + queue_count
  end
end

# ============================================================================
# 2. Epoch-Guarded Disconnect Reclaim (Quarantines Failed/Unacked Queues)
# ============================================================================

# Reclaims any orphaned host contexts/devices owned by `queue_start .. queue_start + queue_count`,
# waits for the host completion ACK (up to 500 ms), and drains/resyncs `comp_rx` and `bulk_rx`
# before returning the queue range to the broker's free pool.
#
# Returns the list of queue IDs whose `take_queue_channel!`, `push_blocking`, or
# `OP_CTRL_DESTROY_CONTEXT` ACK failed or timed out while the host session was still live
# (callers MUST quarantine those queues instead of returning them to `free_queues`).
#
# When `expected_epoch` is `Some(epoch)`, skips reclaiming if `helios-host` has already restarted
# under a different `session_epoch` or shut down.
pub def reclaim_queues_for_epoch(
  region: shm_reg.ShmRegion,
  queue_start: UInt32,
  queue_count: UInt32,
  expected_epoch: Option[UInt64]
) -> Array[UInt32]
  quarantined = Array[UInt32].new
  reg_clone = region.clone_region
  sess = match shm_reg.ShmGuestSession.attach_existing(take reg_clone)
    when Ok(s)  then s
    when Err(_) then return quarantined
  end

  if exp = expected_epoch
    if sess.attached_session_epoch != exp || sess.host_session_stale?
      return quarantined
    end
  end

  rx_buf = Array[UInt8].with_capacity(256_u64)
  empty_payload = "".as_bytes
  q_start_u64: UInt64 = if queue_start > 64_u32 then 64_u64 else queue_start.to_u64 end
  q_cnt_u64: UInt64 = if queue_count > 64_u32 then 64_u64 else queue_count.to_u64 end
  q_end = reclaim_end_queue(q_start_u64, q_cnt_u64).to_u32

  q = queue_start
  while q < q_end
    if sess.host_session_stale?
      return quarantined
    end

    ch = match sess.take_queue_channel!(q)
      when Ok(c)  then c
      when Err(_) then
        quarantined.push!(q)
        q += 1_u32
        next
    end

    # Drop any unread completions/bulk slices left behind by a crashed client first.
    ch.comp_rx.resync_drop_pending!
    if brx = ch.bulk_rx
      brx.resync_drop_pending!
    end

    seq = ch.cmd_tx.alloc_seq!
    push_res = shm_reg.ring_push_blocking_bytes!(
      mut ch.cmd_tx,
      proto_op.OP_CTRL_DESTROY_CONTEXT,
      shm_c.FLAG_SYNC_REPLY,
      seq,
      UInt64::MAX,
      empty_payload,
      true,
      250000000_u64 # 250 ms
    )
    if push_res.err?
      if !sess.host_session_stale?
        quarantined.push!(q)
      end
      q += 1_u32
      next
    end

    deadline_ns = Clock.monotonic_ns + 500000000 # 500 ms
    acked = false
    while true
      if sess.host_session_stale?
        return quarantined
      end
      now_ns = Clock.monotonic_ns
      break if now_ns >= deadline_ns
      rem_ns = (deadline_ns - now_ns).to_u64
      slice_ns = if rem_ns < 25000000_u64 then rem_ns else 25000000_u64 end
      pop_res = shm_reg.ring_pop_blocking_array!(mut ch.comp_rx, mut rx_buf, true, slice_ns)
      match pop_res
        when Ok(hdr_opt) then
          match hdr_opt
            when Some(hdr) then
              if hdr.seq_id == seq
                acked = true
                break
              end
            when None then
              next
          end
        when Err(_) then
          break
      end
    end

    if !acked
      if !sess.host_session_stale?
        quarantined.push!(q)
      end
      q += 1_u32
      next
    end

    # Ensure `comp_rx` and `bulk_rx` are cleanly resynced before handing the queue to a new client.
    ch.comp_rx.resync_drop_pending!
    if brx = ch.bulk_rx
      brx.resync_drop_pending!
    end
    q += 1_u32
  end

  quarantined
end

pub def reclaim_queues_on_disconnect(
  region: shm_reg.ShmRegion,
  queue_start: UInt32,
  queue_count: UInt32
) -> Array[UInt32]
  reclaim_queues_for_epoch(region, queue_start, queue_count, None)
end
