# Helios Host — Vulkan Fences, Binary/Timeline Semaphores, Events, QueryPools & QueueSubmit2 Dispatchers
# Owns:    OP_VK_* handlers for fences (ICD+slab), semaphores (binary+timeline), events, query pools, idle waits, QueueSubmit2
# Flow:    session -> session_vk_sync -> vk_exec / session_resources
# Failure: validates handles via GenSlab + ICD tables, logs Vulkan driver errors via helios_proto.debug_trace
# Debug:   HELIOS_DEBUG=gpu traces Vulkan sync/submit failures with named VkResult codes

module HeliosHostSessionVkSync

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.cmd_stream as cmd_stream
import helios_proto.debug_trace as dt
import helios_shm.layout as shm_layout
import slab as slab
import gpu_backend as gpu
import vk_exec as vk_exec
import vk_dxvk_state as dxstate
import session_auth as sa
import session_resources as res

pub def poll_context_sync_slots!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView]
)
  return if contexts[ctx_idx].dxvk.pending_retires.size == 0_u64
  if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
  mut keep = Array[dxstate.DxvkPendingSyncRetire].new
  for i in 0_u64...contexts[ctx_idx].dxvk.pending_retires.size
    entry = contexts[ctx_idx].dxvk.pending_retires[i]
    mut f_done = entry.vk_fence == 0_u64 || !vk_dev.alive?
    if !f_done && vk_dev.get_fence_status(entry.vk_fence) == gpu.VK_SUCCESS
      f_done = true
    end
    if f_done && entry.fence_slot < 480_u16
      dxstate.sb_write_slot!(sb, entry.fence_slot, entry.fence_epoch)
    end
    mut rem_svk = Array[UInt64].new
    mut rem_ss = Array[UInt16].new
    mut rem_sv = Array[UInt64].new
    for j in 0_u64...entry.sem_vk.size
      svk = entry.sem_vk[j]; sslot = entry.sem_slots[j]; sval = entry.sem_vals[j]
      mut s_done = !vk_dev.alive? || svk == 0_u64
      mut cur_v = sval
      if !s_done
        match vk_dev.get_semaphore_counter_value(svk)
          when Ok(v) then if v >= sval then s_done = true; cur_v = v end
          when Err(_) then s_done = true
        end
      end
      if s_done
        dxstate.sb_write_slot!(sb, sslot, cur_v)
      else
        rem_svk.push!(svk); rem_ss.push!(sslot); rem_sv.push!(sval)
      end
    end
    if !f_done || rem_svk.size > 0_u64
      keep.push!(dxstate.DxvkPendingSyncRetire.new(
        vk_fence: if f_done then 0_u64 else entry.vk_fence end,
        fence_slot: if f_done then 0xFFFF_u16 else entry.fence_slot end,
        fence_epoch: entry.fence_epoch,
        sem_vk: take rem_svk, sem_slots: take rem_ss, sem_vals: take rem_sv
      ))
    end
  end
  contexts[ctx_idx].dxvk.pending_retires = take keep
end

def vk_result_ok_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_vk_failure(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/vk-sync", ctx_id, label, rc, detail))
end

# ============================================================================
# 1. Fences (`CREATE`, `DESTROY`, `RESET`, `GET_STATUS`, `WAIT_FOR_FENCES`)
# ============================================================================

def dispatch_vk_create_fence!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].icd_wire_mode
    fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    signaled = match r.read_bool! when Ok(v) then v when Err(_) then false end
    sync_slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
    mut vk_f: UInt64 = 0_u64
    if vk_dev.alive?
      vk_f = match vk_dev.create_fence!(signaled)
        when Ok(f)   then f
        when Err(rc) then return vk_result_ok_reply(rc)
      end
    end
    init_ep: UInt64 = if signaled then 1_u64 else 0_u64 end
    entry_f = res.IcdFenceEntry.new(guest_handle: fence_h, alive: true, signaled: signaled, sync_slot: sync_slot, pending_epoch: init_ep, vk_handle: vk_f)
    mut placed_f = false
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if !contexts[ctx_idx].icd_fences[fi].alive
        contexts[ctx_idx].icd_fences[fi] = entry_f
        placed_f = true
        break
      end
    end
    if !placed_f then contexts[ctx_idx].icd_fences.push!(entry_f) end
    dxstate.sb_reset_slot!(sb, sync_slot, init_ep)
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  signaled = (flags & 1_u32) != 0_u32
  mut vk_f: UInt64 = 0_u64
  if vk_dev.alive?
    vk_f = match vk_dev.create_fence!(signaled)
      when Ok(f)   then f
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateFence failed")
    end
  end
  match contexts[ctx_idx].fences.insert!(res.FenceResource.new(signaled: signaled, vk_handle: vk_f))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_f != 0_u64 then vk_dev.destroy_fence!(vk_f) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "fence handle cap exceeded")
  end
end

def dispatch_vk_destroy_fence!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].icd_wire_mode
    poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_fences[fi].vk_handle
        contexts[ctx_idx].dxvk.scrub_pending_fence!(vh)
        contexts[ctx_idx].icd_fences[fi].alive = false
        if vk_dev.alive? && vh != 0_u64 then vk_dev.destroy_fence!(vh) end
        break
      end
    end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyFence missing handle") end
  match contexts[ctx_idx].fences.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(f)
      if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.destroy_fence!(f.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
end

def dispatch_vk_reset_fences!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].dxvk_proto_mode
    poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if cnt > 1024_u32
    for _i in 0_u32...cnt
      fh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
        if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == fh
          vh = contexts[ctx_idx].icd_fences[fi].vk_handle
          contexts[ctx_idx].dxvk.scrub_pending_fence!(vh)
          if vk_dev.alive? && vh != 0_u64 then _ = vk_dev.reset_fence!(vh) end
          contexts[ctx_idx].icd_fences[fi].signaled = false
          break
        end
      end
    end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ResetFences missing handle") end
  if contexts[ctx_idx].icd_wire_mode
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_fences[fi].vk_handle
        rc = if vk_dev.alive? && vh != 0_u64 then vk_dev.reset_fence!(vh) else gpu.VK_SUCCESS end
        contexts[ctx_idx].icd_fences[fi].signaled = false
        return vk_result_ok_reply(rc)
      end
    end
  end
  fh = handle.HeliosHandle.from_raw(raw_h)
  mut f = match contexts[ctx_idx].fences.get_clone(fh)
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.reset_fence!(f.vk_handle) else gpu.VK_SUCCESS end
  f.signaled = false
  _ = contexts[ctx_idx].fences.replace!(fh, take f)
  vk_result_ok_reply(rc)
end

def dispatch_vk_get_fence_status!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetFenceStatus missing handle") end
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
  if contexts[ctx_idx].icd_wire_mode
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_fences[fi].vk_handle
        rc = if vk_dev.alive? && vh != 0_u64 then vk_dev.get_fence_status(vh) elsif contexts[ctx_idx].icd_fences[fi].signaled then gpu.VK_SUCCESS else vk_exec.VK_NOT_READY end
        if rc == gpu.VK_SUCCESS
          dxstate.sb_write_slot!(sb, contexts[ctx_idx].icd_fences[fi].sync_slot, contexts[ctx_idx].icd_fences[fi].pending_epoch)
        end
        if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
        return vk_result_ok_reply(rc)
      end
    end
  end
  f = match contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.get_fence_status(f.vk_handle) elsif f.signaled then gpu.VK_SUCCESS else vk_exec.VK_NOT_READY end
  if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
  vk_result_ok_reply(rc)
end

def dispatch_vk_wait_for_fences!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].icd_wire_mode
    f_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if f_cnt > 64_u32
    mut f_handles = Array[UInt64].with_capacity(f_cnt.to_u64)
    for _i in 0_u32...f_cnt
      fh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      f_handles.push!(fh)
    end
    wait_all = match r.read_bool! when Ok(v) then v when Err(_) then true end
    raw_timeout = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
    eff_timeout = vk_exec.vk_clamp_wait_slice_ns(raw_timeout)
    if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
    mut host_fences = Array[UInt64].with_capacity(f_handles.size.to_u64)
    mut any_sig = false
    mut all_sig = true
    for hi in 0_u64...f_handles.size.to_u64
      target = f_handles[hi]
      for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
        if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == target
          vh = contexts[ctx_idx].icd_fences[fi].vk_handle
          if vh != 0_u64 then host_fences.push!(vh) end
          if contexts[ctx_idx].icd_fences[fi].signaled then any_sig = true else all_sig = false end
          break
        end
      end
    end
    rc = if vk_dev.alive? && host_fences.size > 0
      vk_dev.wait_for_fences!(host_fences, wait_all, eff_timeout)
    elsif f_handles.size == 0 || (if wait_all then all_sig else any_sig end)
      gpu.VK_SUCCESS
    else
      vk_exec.VK_TIMEOUT
    end
    if rc == gpu.VK_SUCCESS
      for hi in 0_u64...f_handles.size.to_u64
        target = f_handles[hi]
        for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
          if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == target
            vh = contexts[ctx_idx].icd_fences[fi].vk_handle
            if !vk_dev.alive? || vh == 0_u64 || vk_dev.get_fence_status(vh) == gpu.VK_SUCCESS
              dxstate.sb_write_slot!(sb, contexts[ctx_idx].icd_fences[fi].sync_slot, contexts[ctx_idx].icd_fences[fi].pending_epoch)
            end
            break
          end
        end
      end
    end
    poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
    return vk_result_ok_reply(rc)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WaitForFences missing handle") end
  raw_timeout2 = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
  eff_timeout2 = vk_exec.vk_clamp_wait_slice_ns(raw_timeout2)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  f = match contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.wait_for_fence!(f.vk_handle, eff_timeout2) elsif f.signaled then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
  if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
  vk_result_ok_reply(rc)
end

# ============================================================================
# 2. Binary & Timeline Semaphores (`CREATE`, `DESTROY`, `SIGNAL`, `WAIT`, `COUNTER`)
# ============================================================================

def dispatch_vk_create_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut is_timeline = false
  mut init_val: UInt64 = 0_u64
  if payload.size >= 12_u64
    mut r = codec.BinReader.from_bytes(payload)
    sem_type = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    init_val = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    is_timeline = (sem_type == vk_exec.VK_SEMAPHORE_TYPE_TIMELINE)
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_semaphore_typed!(is_timeline, init_val)
      when Ok(s)   then s
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateSemaphore failed")
    end
  end
  match contexts[ctx_idx].semaphores.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_semaphore!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "semaphore handle cap exceeded")
  end
end

def dispatch_vk_destroy_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroySemaphore missing handle") end
  match contexts[ctx_idx].semaphores.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(s)
      if vk_dev.alive? && s.vk_handle != 0_u64 then vk_dev.destroy_semaphore!(s.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid semaphore handle")
  end
end

def dispatch_vk_signal_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  val = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  s = match contexts[ctx_idx].semaphores.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return vk_result_ok_reply(slab.slab_error_vk_result(e))
  end
  rc = if vk_dev.alive? && s.vk_handle != 0_u64 then vk_dev.signal_semaphore!(s.vk_handle, val) else gpu.VK_SUCCESS end
  vk_result_ok_reply(rc)
end

def dispatch_vk_wait_semaphores!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if cnt > 64_u32
  mut host_sems = Array[UInt64].with_capacity(cnt.to_u64)
  mut vals = Array[UInt64].with_capacity(cnt.to_u64)
  for _i in 0_u32...cnt
    sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    sv = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    s = match contexts[ctx_idx].semaphores.get_clone(handle.HeliosHandle.from_raw(sh))
      when Ok(v)  then v
      when Err(e) then return vk_result_ok_reply(slab.slab_error_vk_result(e))
    end
    if s.vk_handle != 0_u64
      host_sems.push!(s.vk_handle)
      vals.push!(sv)
    end
  end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  raw_timeout = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
  eff_timeout = vk_exec.vk_clamp_wait_slice_ns(raw_timeout)
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  rc = if vk_dev.alive? && host_sems.size > 0 then vk_dev.wait_semaphores!(host_sems, vals, flags, eff_timeout) else gpu.VK_SUCCESS end
  vk_result_ok_reply(rc)
end

def dispatch_vk_get_semaphore_counter!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetSemaphoreCounter missing handle") end
  s = match contexts[ctx_idx].semaphores.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid semaphore handle")
  end
  mut w = codec.BinWriter.create
  if vk_dev.alive? && s.vk_handle != 0_u64
    match vk_dev.get_semaphore_counter_value(s.vk_handle)
      when Ok(v)
        w.write_i32!(gpu.VK_SUCCESS)
        w.write_u64!(v)
      when Err(rc)
        w.write_i32!(rc)
        w.write_u64!(0_u64)
    end
  else
    w.write_i32!(gpu.VK_SUCCESS)
    w.write_u64!(0_u64)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

# ============================================================================
# 3. Events & QueryPools (`EVENT_*`, `QUERY_POOL_*`)
# ============================================================================

def dispatch_vk_create_event!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice) -> sa.DispatchOutcome
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_event!
      when Ok(ev)  then ev
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateEvent failed")
    end
  end
  match contexts[ctx_idx].events.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_event!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_event!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "event handle cap exceeded")
  end
end

def dispatch_vk_destroy_event!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyEvent missing handle") end
  match contexts[ctx_idx].events.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(ev)
      _ = contexts[ctx_idx].replay_table.events.remove_val!(raw_h)
      if vk_dev.alive? && ev.vk_handle != 0_u64 then vk_dev.destroy_event!(ev.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid event handle")
  end
end

def dispatch_vk_event_op!(opcode: UInt16, mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  ev = match contexts[ctx_idx].events.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return vk_result_ok_reply(slab.slab_error_vk_result(e))
  end
  rc = if vk_dev.alive? && ev.vk_handle != 0_u64
    if opcode == op.OP_VK_SET_EVENT then vk_dev.set_event!(ev.vk_handle)
    elsif opcode == op.OP_VK_RESET_EVENT then vk_dev.reset_event!(ev.vk_handle)
    else vk_dev.get_event_status(ev.vk_handle)
    end
  elsif opcode == op.OP_VK_GET_EVENT_STATUS
    vk_exec.VK_EVENT_RESET
  else
    gpu.VK_SUCCESS
  end
  vk_result_ok_reply(rc)
end

def dispatch_vk_create_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  qcnt = match r.read_u32! when Ok(v) then v when Err(_) then 2_u32 end
  qtype = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_QUERY_TYPE_TIMESTAMP end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_query_pool_typed!(qtype, qcnt)
      when Ok(qp)  then qp
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::UnsupportedFeature, "vkCreateQueryPool failed or query type unsupported")
    end
  end
  match contexts[ctx_idx].query_pools.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_query_pool!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_query_pool!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "query pool handle cap exceeded")
  end
end

def dispatch_vk_destroy_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyQueryPool missing handle") end
  match contexts[ctx_idx].query_pools.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(qp)
      _ = contexts[ctx_idx].replay_table.query_pools.remove_val!(raw_h)
      if vk_dev.alive? && qp.vk_handle != 0_u64 then vk_dev.destroy_query_pool!(qp.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid query pool handle")
  end
end

def dispatch_vk_reset_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  first = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  qp = match contexts[ctx_idx].query_pools.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return vk_result_ok_reply(slab.slab_error_vk_result(e))
  end
  if vk_dev.alive? && qp.vk_handle != 0_u64 then vk_dev.reset_query_pool!(qp.vk_handle, first, cnt) end
  vk_result_ok_reply(gpu.VK_SUCCESS)
end

def dispatch_vk_get_query_pool_results!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetQueryPoolResults missing handle") end
  first = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  data_sz = match r.read_u64! when Ok(v) then v when Err(_) then 8_u64 end
  stride = match r.read_u64! when Ok(v) then v when Err(_) then 8_u64 end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then 3_u32 end
  qp = match contexts[ctx_idx].query_pools.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid query pool handle")
  end
  return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetQueryPoolResults size cap exceeded") if data_sz > 1_048_576_u64
  mut w = codec.BinWriter.create
  if vk_dev.alive? && qp.vk_handle != 0_u64
    (rc, data) = vk_dev.get_query_pool_results_raw!(qp.vk_handle, first, cnt, data_sz, stride, flags)
    w.write_i32!(rc)
    _ = w.write_bytes!(data.as_bytes)
  else
    zeros = Array[UInt8].filled(data_sz, 0_u8)
    w.write_i32!(gpu.VK_SUCCESS)
    _ = w.write_bytes!(zeros.as_bytes)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

# ============================================================================
# 4. QueueSubmit2 (with Wait/Signal Binary & Timeline Semaphores)
# ============================================================================

def count_hcmd_records_dry_run(stream: Bytes) -> Result[UInt64, Int32]
  mut sr = match cmd_stream.CmdStreamReader.from_bytes(stream)
    when Ok(s)  then s
    when Err(_) then return Err(slab.VK_ERROR_UNKNOWN)
  end
  mut recs: UInt64 = 0_u64
  while recs < sa.MAX_HCMD_RECORDS_PER_SUBMIT
    match sr.next_record!
      when Ok(opt)
        match opt
          when Some(_) then recs += 1_u64
          when None    then break
        end
      when Err(_) then return Err(slab.VK_ERROR_UNKNOWN)
    end
  end
  Ok(recs)
end

def read_sem_submit_entries_track!(
  mut r: codec.BinReader,
  cnt: UInt32,
  contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  track_tl: Bool,
  mut tl_vk: Array[UInt64],
  mut tl_slots: Array[UInt16],
  mut tl_vals: Array[UInt64]
) -> Result[Array[vk_exec.VkSemSubmitEntry], Int32]
  mut out = Array[vk_exec.VkSemSubmitEntry].with_capacity(cnt.to_u64)
  for _i in 0_u32...cnt
    sh = match r.read_u64! when Ok(v) then v when Err(_) then return Err(slab.VK_ERROR_UNKNOWN) end
    sv = match r.read_u64! when Ok(v) then v when Err(_) then return Err(slab.VK_ERROR_UNKNOWN) end
    sm = match r.read_u64! when Ok(v) then v when Err(_) then return Err(slab.VK_ERROR_UNKNOWN) end
    if contexts[ctx_idx].dxvk_proto_mode
      vk_s = contexts[ctx_idx].dxvk.semaphores.get(sh)
      if vk_s != 0_u64
        out.push!(vk_exec.VkSemSubmitEntry.new(semaphore: vk_s, value: sv, stage_mask: sm))
        if track_tl && contexts[ctx_idx].dxvk.sem_is_timeline.get(sh) != 0_u64
          enc_s = contexts[ctx_idx].dxvk.sem_sync_slots.get(sh)
          if enc_s > 0_u64 && (enc_s - 1_u64) < 480_u64
            tl_vk.push!(vk_s); tl_slots.push!((enc_s - 1_u64).to_u16); tl_vals.push!(sv)
          end
        end
      end
    else
      match contexts[ctx_idx].semaphores.get_clone(handle.HeliosHandle.from_raw(sh))
        when Ok(s)
          if s.vk_handle != 0_u64
            out.push!(vk_exec.VkSemSubmitEntry.new(semaphore: s.vk_handle, value: sv, stage_mask: sm))
          end
        when Err(_) then ()
      end
    end
  end
  Ok(take out)
end

def dispatch_vk_queue_submit_icd!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  extra_waits: Array[vk_exec.VkSemSubmitEntry],
  mut counters: sa.GpuExecCounters,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  _qf_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  q_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  fence_epoch = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  wait_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if wait_cnt > 64_u32
  mut dummy_vk = Array[UInt64].new; mut dummy_sl = Array[UInt16].new; mut dummy_va = Array[UInt64].new
  mut waits = match read_sem_submit_entries_track!(mut r, wait_cnt, contexts, ctx_idx, false, mut dummy_vk, mut dummy_sl, mut dummy_va) when Ok(v) then v when Err(e) then return vk_result_ok_reply(e) end
  for ew in 0_u64...extra_waits.size.to_u64
    waits.push!(extra_waits[ew])
  end
  sig_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if sig_cnt > 64_u32
  mut tl_vk = Array[UInt64].new; mut tl_slots = Array[UInt16].new; mut tl_vals = Array[UInt64].new
  signals = match read_sem_submit_entries_track!(mut r, sig_cnt, contexts, ctx_idx, true, mut tl_vk, mut tl_slots, mut tl_vals) when Ok(v) then v when Err(e) then return vk_result_ok_reply(e) end
  cs_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if cs_cnt > 64_u32

  mut fence_vk: UInt64 = 0_u64
  mut fence_slot: UInt16 = 0xFFFF_u16
  mut fence_idx_opt: Option[UInt64] = None
  if fence_h != 0_u64
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == fence_h
        fence_vk = contexts[ctx_idx].icd_fences[fi].vk_handle
        fence_slot = contexts[ctx_idx].icd_fences[fi].sync_slot
        contexts[ctx_idx].icd_fences[fi].pending_epoch = fence_epoch
        fence_idx_opt = Some(fi)
        break
      end
    end
  end

  mut streams = Array[Bytes].with_capacity(cs_cnt.to_u64)
  for _ci in 0_u32...cs_cnt
    cs_bytes = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    streams.push!(cs_bytes)
  end

  mut total_recs: UInt64 = 0_u64
  if vk_dev.alive?
    stats = if contexts[ctx_idx].dxvk_proto_mode
      vk_dev.replay_dxvk_hcmd_batch_async_on_queue!(q_idx, streams, contexts[ctx_idx].replay_table, waits, signals, fence_vk)
    else
      vk_dev.replay_hcmd_batch_async_on_queue!(q_idx, streams, contexts[ctx_idx].replay_table, waits, signals, fence_vk)
    end
    if stats.vk_result != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkQueueSubmit2(ICD)", stats.vk_result, "async HCMD replay failed")
      return vk_result_ok_reply(stats.vk_result)
    end
    total_recs = stats.records_replayed
    counters.draws_executed += stats.draws_executed
    counters.dispatches_executed += stats.dispatches_executed
    counters.copies_executed += stats.copies_executed
    if fence_slot < 480_u16 || tl_slots.size > 0_u64
      if fence_vk != 0_u64 && fence_slot < 480_u16
        _ = vk_dev.wait_for_fence!(fence_vk, 50_000_u64)
      end
      contexts[ctx_idx].dxvk.pending_retires.push!(dxstate.DxvkPendingSyncRetire.new(
        vk_fence: if fence_slot < 480_u16 then fence_vk else 0_u64 end,
        fence_slot: fence_slot, fence_epoch: fence_epoch,
        sem_vk: take tl_vk, sem_slots: take tl_slots, sem_vals: take tl_vals
      ))
      poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    end
  else
    for si in 0_u64...streams.size.to_u64
      match count_hcmd_records_dry_run(streams[si])
        when Ok(n)  then total_recs += n
        when Err(e) then return vk_result_ok_reply(e)
      end
    end
    dxstate.sb_write_slot!(sb, fence_slot, fence_epoch)
    for ti in 0_u64...tl_slots.size
      dxstate.sb_write_slot!(sb, tl_slots[ti], tl_vals[ti])
    end
  end
  match fence_idx_opt
    when Some(fi) then contexts[ctx_idx].icd_fences[fi].signaled = true
    when None     then ()
  end
  contexts[ctx_idx].submitted_batches += 1_u64
  contexts[ctx_idx].submitted_records += total_recs
  counters.queue_submits += 1_u64
  vk_result_ok_reply(gpu.VK_SUCCESS)
end

pub def dispatch_vk_queue_submit_with_waits!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  extra_waits: Array[vk_exec.VkSemSubmitEntry],
  mut counters: sa.GpuExecCounters,
  payload: Bytes,
  throttle_ns: Int64
) -> sa.DispatchOutcome
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_queue_submit_icd!(mut contexts, ctx_idx, mut vk_dev, sb, extra_waits, mut counters, payload)
  end
  out = dispatch_vk_queue_submit_inner!(mut contexts, ctx_idx, mut vk_dev, sb, payload, throttle_ns)
  if (out.reply_flags & op.FLAG_ERROR) == 0_u16
    counters.queue_submits += 1_u64
  end
  out
end

pub def dispatch_vk_queue_submit_inner!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes,
  throttle_ns: Int64
) -> sa.DispatchOutcome
  if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
  if contexts[ctx_idx].icd_wire_mode
    mut dummy_c = sa.GpuExecCounters.zero
    return dispatch_vk_queue_submit_icd!(mut contexts, ctx_idx, mut vk_dev, sb, Array[vk_exec.VkSemSubmitEntry].new, mut dummy_c, payload)
  end
  mut rec_count: UInt64 = 0_u64
  if vk_dev.alive?
    stats = vk_dev.replay_hcmd_and_submit!(payload, contexts[ctx_idx].replay_table)
    if stats.vk_result != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkQueueSubmit2", stats.vk_result, "HCMD replay/submit failed")
      return sa.DispatchOutcome.err_reply(stats.vk_result, op.HeliosErrorCode::DeviceLost, "vkQueueSubmit2 failed")
    end
    rec_count = stats.records_replayed
  else
    match count_hcmd_records_dry_run(payload)
      when Ok(n)  then rec_count = n
      when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed HCMD stream")
    end
  end
  contexts[ctx_idx].submitted_batches += 1_u64
  contexts[ctx_idx].submitted_records += rec_count
  mut w = codec.BinWriter.create
  w.write_u64!(rec_count)
  w.write_i64!(throttle_ns)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

# Dispatches lock-free Vulkan fence, semaphore, event, query pool, and idle-wait ops.
pub def dispatch_vk_sync_local_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  sb: Option[shm_layout.StatusBlockView],
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_CREATE_FENCE then Some(dispatch_vk_create_fence!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_DESTROY_FENCE then Some(dispatch_vk_destroy_fence!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_RESET_FENCES then Some(dispatch_vk_reset_fences!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_WAIT_FOR_FENCES then Some(dispatch_vk_wait_for_fences!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_GET_FENCE_STATUS then Some(dispatch_vk_get_fence_status!(mut contexts, ctx_idx, mut vk_dev, sb, payload))
  elsif opcode == op.OP_VK_CREATE_SEMAPHORE then Some(dispatch_vk_create_semaphore!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_SEMAPHORE then Some(dispatch_vk_destroy_semaphore!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_SIGNAL_SEMAPHORE then Some(dispatch_vk_signal_semaphore!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_WAIT_SEMAPHORES then Some(dispatch_vk_wait_semaphores!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_SEMAPHORE_COUNTER then Some(dispatch_vk_get_semaphore_counter!(mut contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_EVENT then Some(dispatch_vk_create_event!(mut contexts, ctx_idx, mut vk_dev))
  elsif opcode == op.OP_VK_DESTROY_EVENT then Some(dispatch_vk_destroy_event!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_SET_EVENT || opcode == op.OP_VK_RESET_EVENT || opcode == op.OP_VK_GET_EVENT_STATUS
    Some(dispatch_vk_event_op!(opcode, mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_QUERY_POOL then Some(dispatch_vk_create_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_QUERY_POOL then Some(dispatch_vk_destroy_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_RESET_QUERY_POOL then Some(dispatch_vk_reset_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_QUERY_POOL_RESULTS then Some(dispatch_vk_get_query_pool_results!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_QUEUE_WAIT_IDLE
    if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
    rc = if vk_dev.alive? then vk_dev.queue_wait_idle! else gpu.VK_SUCCESS end
    poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    Some(vk_result_ok_reply(rc))
  elsif opcode == op.OP_VK_DEVICE_WAIT_IDLE
    if vk_dev.alive? then _ = vk_dev.flush_ready_deferred_submits! end
    rc = if vk_dev.alive? then vk_dev.device_wait_idle! else gpu.VK_SUCCESS end
    poll_context_sync_slots!(mut contexts, ctx_idx, mut vk_dev, sb)
    Some(vk_result_ok_reply(rc))
  else
    None
  end
end
