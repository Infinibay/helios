# Helios Host — Vulkan Buffer, DeviceMemory, COHERENT_SHM & Memory Range Dispatchers
# Owns:    OP_VK_{CREATE,DESTROY}_BUFFER, GET_BUFFER_MEM_REQS, BIND_BUFFER_MEMORY2, ALLOCATE/FREE/REGISTER_SHM_MEMORY, WRITE/READ_MEMORY_RANGE
# Flow:    session -> session_vk_mem -> vk_exec / vram_ledger / session_resources
# Failure: returns named VkResult/HeliosErrorCode replies and logs Vulkan driver failures via helios_proto.debug_trace
# Debug:   HELIOS_DEBUG=gpu traces memory allocations, COHERENT_SHM bindings, and Vulkan driver errors

module HeliosHostSessionVkMem

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.events as events
import helios_proto.debug_trace as dt
import helios_shm.layout as shm_layout
import std.os.ffi as ffi
import slab as slab
import vram_ledger as ledger
import gpu_backend as gpu
import vk_exec as vk_exec
import session_auth as sa
import session_resources as res

def vk_result_ok_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_vk_failure(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/vk-mem", ctx_id, label, rc, detail))
end

# Zero-copy pinned `BulkArena` fast path for `OP_VK_WRITE_MEMORY_RANGE`.
pub def dispatch_bulk_vk_write_raw!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  slice_addr: UInt64,
  slice_len: UInt64
) -> Option[sa.DispatchOutcome]
  return None if slice_len < 20_u64
  mem_h = Mem.volatile_read_u64(slice_addr)
  off = Mem.volatile_read_u64(slice_addr + 8_u64)
  dlen = Mem.volatile_read_u32(slice_addr + 16_u64).to_u64
  return None if dlen > sa.MAX_SHADER_UPLOAD_BYTES || dlen > (slice_len - 20_u64)

  src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for vk write_memory_range_raw") do
    ffi.u64_to_ptr(slice_addr + 20_u64)
  end
  if contexts[ctx_idx].icd_wire_mode
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
        msz = contexts[ctx_idx].icd_memories[mi].size
        if !contexts[ctx_idx].icd_memories[mi].is_host_visible || off > msz || dlen > (msz - off)
          return Some(vk_result_ok_reply(slab.VK_ERROR_UNKNOWN))
        end
        vh = contexts[ctx_idx].icd_memories[mi].vk_handle
        if vk_dev.alive? && vh != 0_u64
          rc = vk_dev.write_memory_range_raw!(vh, off, src_ptr, dlen)
          if rc != gpu.VK_SUCCESS then log_vk_failure(contexts[ctx_idx].context_id, "write_memory_range_raw(ICD)", rc, "vkMapMemory/write failed") end
          return Some(vk_result_ok_reply(rc))
        end
        return Some(vk_result_ok_reply(gpu.VK_SUCCESS))
      end
    end
    return Some(vk_result_ok_reply(slab.VK_ERROR_UNKNOWN))
  end

  mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h))
    when Ok(m)  then m
    when Err(e) then return Some(sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle"))
  end
  if !mem.is_host_visible || off > mem.size || dlen > (mem.size - off)
    return Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange out of bounds"))
  end
  if vk_dev.alive? && mem.vk_handle != 0_u64
    rc = vk_dev.write_memory_range_raw!(mem.vk_handle, off, src_ptr, dlen)
    if rc != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "write_memory_range_raw", rc, "vkMapMemory/write failed")
      return Some(sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/write failed"))
    end
  end
  Some(sa.DispatchOutcome.ok_reply(Array[UInt8].new))
end

def dispatch_vk_create_buffer_icd!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  conditional_rendering_enabled: Bool,
  bda_allowed: Bool,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  buf_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing handle") end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing flags") end
  size = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing size") end
  usage = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing usage") end
  _sharing = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  qfi_len = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) qfi_len exceeded") if qfi_len > 64_u32
  for _qi in 0_u32...qfi_len
    _ = r.read_u32!
  end
  sanitized = gpu.sanitize_buffer_usage(usage, conditional_rendering_enabled, bda_allowed)
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_buffer!(size, sanitized, flags)
      when Ok(b) then b
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateBuffer(ICD)", rc, "buffer creation failed")
        return vk_result_ok_reply(rc)
    end
  end
  entry_b = res.IcdBufferEntry.new(
    guest_handle: buf_h, alive: true, size: size, sanitized_usage: sanitized, flags: flags, bound_memory: 0_u64, vk_handle: vk_h
  )
  mut placed_b = false
  for bi in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
    if !contexts[ctx_idx].icd_buffers[bi].alive
      contexts[ctx_idx].icd_buffers[bi] = entry_b
      placed_b = true
      break
    end
  end
  if !placed_b then contexts[ctx_idx].icd_buffers.push!(entry_b) end
  if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_buffer!(buf_h, vk_h) end
  vk_result_ok_reply(gpu.VK_SUCCESS)
end

def dispatch_vk_create_buffer!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  conditional_rendering_enabled: Bool,
  bda_allowed: Bool,
  payload: Bytes
) -> sa.DispatchOutcome
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_create_buffer_icd!(mut contexts, ctx_idx, mut vk_dev, conditional_rendering_enabled, bda_allowed, payload)
  end
  mut r = codec.BinReader.from_bytes(payload)
  size = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing size") end
  usage = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing usage") end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing flags") end
  sanitized = gpu.sanitize_buffer_usage(usage, conditional_rendering_enabled, bda_allowed)
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_buffer!(size, sanitized, flags)
      when Ok(b) then b
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateBuffer", rc, "buffer creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateBuffer failed")
    end
  end
  entry = res.BufferResource.new(size: size, sanitized_usage: sanitized, flags: flags, bound_memory: 0_u64, vk_handle: vk_h)
  match contexts[ctx_idx].buffers.insert!(entry)
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_buffer!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      w.write_u32!(sanitized)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_buffer!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "buffer handle cap exceeded")
  end
end

def dispatch_vk_destroy_buffer!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    for bi in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
      if contexts[ctx_idx].icd_buffers[bi].alive && contexts[ctx_idx].icd_buffers[bi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_buffers[bi].vk_handle
        contexts[ctx_idx].icd_buffers[bi].alive = false
        _ = contexts[ctx_idx].replay_table.buffers.remove_val!(raw_h)
        if vk_dev.alive? && vh != 0_u64 then vk_dev.destroy_buffer!(vh) end
        break
      end
    end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyBuffer missing handle") end
  match contexts[ctx_idx].buffers.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(entry)
      _ = contexts[ctx_idx].replay_table.buffers.remove_val!(raw_h)
      if vk_dev.alive? && entry.vk_handle != 0_u64 then vk_dev.destroy_buffer!(entry.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
  end
end

def dispatch_vk_get_buffer_mem_reqs!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetBufferMemReqs missing handle") end
  mut buf_vk: UInt64 = 0_u64
  mut buf_sz: UInt64 = 0_u64
  mut found = false
  if contexts[ctx_idx].icd_wire_mode
    for bi in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
      if contexts[ctx_idx].icd_buffers[bi].alive && contexts[ctx_idx].icd_buffers[bi].guest_handle == raw_h
        buf_vk = contexts[ctx_idx].icd_buffers[bi].vk_handle
        buf_sz = contexts[ctx_idx].icd_buffers[bi].size
        found = true
        break
      end
    end
  end
  if !found
    buf = match contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(b)  then b
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    buf_vk = buf.vk_handle
    buf_sz = buf.size
  end
  mut w = codec.BinWriter.create
  if vk_dev.alive? && buf_vk != 0_u64
    reqs = vk_dev.get_buffer_mem_reqs(buf_vk)
    w.write_u64!(reqs.size)
    w.write_u64!(reqs.alignment)
    w.write_u32!(reqs.memory_type_bits)
  else
    aligned = if buf_sz == 0_u64 then 256_u64 else ((buf_sz + 255_u64) / 256_u64) * 256_u64 end
    w.write_u64!(aligned)
    w.write_u64!(256_u64)
    w.write_u32!(0xFFFF_FFFF_u32)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_vk_get_buffer_device_address!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  vk_dev: vk_exec.VkExecDevice,
  bda_allowed: Bool,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetBufferDeviceAddress missing handle") end
  mut buf_vk: UInt64 = 0_u64
  mut found = false
  if contexts[ctx_idx].icd_wire_mode
    for bi in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
      if contexts[ctx_idx].icd_buffers[bi].alive && contexts[ctx_idx].icd_buffers[bi].guest_handle == raw_h
        buf_vk = contexts[ctx_idx].icd_buffers[bi].vk_handle
        found = true
        break
      end
    end
  end
  if !found
    buf = match contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(b)  then b
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    buf_vk = buf.vk_handle
  end
  addr = if bda_allowed && vk_dev.alive? && buf_vk != 0_u64 then vk_dev.get_buffer_device_address(buf_vk) else 0_u64 end
  mut w = codec.BinWriter.create
  w.write_u64!(addr)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_vk_bind_buffer_memory_icd!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  binds_len = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if binds_len > 4096_u32
  for _bi in 0_u32...binds_len
    buf_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    mut found_buf = false
    mut buf_idx: UInt64 = 0_u64
    mut buf_vk: UInt64 = 0_u64
    for j in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
      if contexts[ctx_idx].icd_buffers[j].alive && contexts[ctx_idx].icd_buffers[j].guest_handle == buf_h
        found_buf = true
        buf_idx = j
        buf_vk = contexts[ctx_idx].icd_buffers[j].vk_handle
        break
      end
    end
    mut found_mem = false
    mut mem_vk: UInt64 = 0_u64
    mut is_shm = false
    mut eff_off: UInt64 = off
    for k in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[k].alive && contexts[ctx_idx].icd_memories[k].guest_handle == mem_h
        found_mem = true
        mem_vk = contexts[ctx_idx].icd_memories[k].vk_handle
        is_shm = contexts[ctx_idx].icd_memories[k].is_shm_suballoc
        if is_shm then eff_off = contexts[ctx_idx].icd_memories[k].shm_slab_offset + off end
        break
      end
    end
    return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if !found_buf || !found_mem
    if vk_dev.alive? && is_shm && mem_vk != 0_u64
      # Recreate host VkBuffer with VkExternalMemoryBufferCreateInfo(HOST_ALLOCATION_BIT_EXT) for COHERENT_SHM!
      bsz = contexts[ctx_idx].icd_buffers[buf_idx].size
      busg = contexts[ctx_idx].icd_buffers[buf_idx].sanitized_usage
      bfl = contexts[ctx_idx].icd_buffers[buf_idx].flags
      match vk_dev.create_buffer_ext_shm!(bsz, busg, bfl)
        when Ok(new_b)
          if buf_vk != 0_u64 then vk_dev.destroy_buffer!(buf_vk) end
          buf_vk = new_b
          contexts[ctx_idx].icd_buffers[buf_idx].vk_handle = new_b
          contexts[ctx_idx].replay_table.add_buffer!(buf_h, new_b)
        when Err(_) then ()
      end
    end
    if vk_dev.alive? && buf_vk != 0_u64 && mem_vk != 0_u64
      rc = vk_dev.bind_buffer_memory2!(buf_vk, mem_vk, eff_off)
      if rc != gpu.VK_SUCCESS
        log_vk_failure(contexts[ctx_idx].context_id, "vkBindBufferMemory2(ICD)", rc, "buffer bind failed")
        return vk_result_ok_reply(rc)
      end
    end
    contexts[ctx_idx].icd_buffers[buf_idx].bound_memory = mem_h
  end
  vk_result_ok_reply(gpu.VK_SUCCESS)
end

def dispatch_vk_bind_buffer_memory!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_bind_buffer_memory_icd!(mut contexts, ctx_idx, mut vk_dev, payload)
  end
  mut r = codec.BinReader.from_bytes(payload)
  buf_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing buffer") end
  mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing memory") end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing offset") end
  buf_h = handle.HeliosHandle.from_raw(buf_h_raw)
  mut buf = match contexts[ctx_idx].buffers.get_clone(buf_h)
    when Ok(b)  then b
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
  end
  mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
    when Ok(m)  then m
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
  end
  if vk_dev.alive? && buf.vk_handle != 0_u64 && mem.vk_handle != 0_u64
    rc = vk_dev.bind_buffer_memory2!(buf.vk_handle, mem.vk_handle, off)
    if rc != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkBindBufferMemory2", rc, "buffer bind failed")
      return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkBindBufferMemory2 failed")
    end
  end
  buf.bound_memory = mem_h_raw
  _ = contexts[ctx_idx].buffers.replace!(buf_h, take buf)
  sa.DispatchOutcome.ok_reply(Array[UInt8].new)
end

def dispatch_vk_allocate_memory_icd!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  alloc_sz = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  mt_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  alloc_flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  ded_img_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  ded_buf_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  ded_img = if ded_img_g != 0_u64 then contexts[ctx_idx].dxvk.images.get(ded_img_g) else 0_u64 end
  ded_buf = if ded_buf_g != 0_u64 then contexts[ctx_idx].replay_table.buffers.get(ded_buf_g) else 0_u64 end
  prop_flags = vk_dev.memory_type_flags(mt_idx)
  is_dev_local = (prop_flags & gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0_u32
  is_host_vis = (prop_flags & gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0_u32
  charge_vram = is_dev_local && !(vk_dev.is_integrated_gpu? && is_host_vis)
  zero_init = gpu.memory_requires_zero_init?(is_host_vis, false)
  mut pressure_evt: Option[events.VramPressureEvent] = None
  if charge_vram
    match vram.try_reserve!(vm_id, alloc_sz)
      when Ok(outcome) then pressure_evt = outcome.pressure_event
      when Err(_)      then return vk_result_ok_reply(-2_i32)
    end
  end
  mut vk_mem: UInt64 = 0_u64
  if vk_dev.alive?
    vk_mem = match vk_dev.allocate_memory_dedicated_by_type!(alloc_sz, mt_idx, alloc_flags, ded_img, ded_buf)
      when Ok(m) then m
      when Err(rc)
        if charge_vram then _ = vram.release!(vm_id, alloc_sz) end
        log_vk_failure(contexts[ctx_idx].context_id, "vkAllocateMemory(ICD)", rc, "allocation failed")
        return vk_result_ok_reply(rc)
    end
  end
  entry_m = res.IcdMemoryEntry.new(
    guest_handle: mem_h, alive: true, size: alloc_sz, is_device_local: charge_vram,
    is_host_visible: is_host_vis, zero_initialized: zero_init, is_shm_suballoc: false,
    shm_slab_offset: 0_u64, vk_handle: vk_mem, owned_by_shared: false
  )
  mut placed_m = false
  for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
    if !contexts[ctx_idx].icd_memories[mi].alive
      contexts[ctx_idx].icd_memories[mi] = entry_m
      placed_m = true
      break
    end
  end
  if !placed_m then contexts[ctx_idx].icd_memories.push!(entry_m) end
  match sb
    when Some(status_view) then _ = vram.mirror_to_status_block(vm_id, status_view)
    when None              then ()
  end
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  match pressure_evt
    when Some(evt) then sa.DispatchOutcome.ok_reply_with_event(w.to_array, op.OP_EVT_VRAM_PRESSURE, sa.pressure_event_to_array(evt))
    when None      then sa.DispatchOutcome.ok_reply(w.to_array)
  end
end

def dispatch_vk_allocate_memory!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
) -> sa.DispatchOutcome
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_allocate_memory_icd!(vm_id, mut contexts, ctx_idx, mut vk_dev, payload, mut vram, sb)
  end
  mut r = codec.BinReader.from_bytes(payload)
  size = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateMemory missing size") end
  prop_flags = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateMemory missing prop_flags") end
  is_dev_local = (prop_flags & gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0_u32
  is_host_vis = (prop_flags & gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0_u32
  charge_vram = is_dev_local && !(vk_dev.is_integrated_gpu? && is_host_vis)
  zero_init = gpu.memory_requires_zero_init?(is_host_vis, false)
  mut pressure_evt: Option[events.VramPressureEvent] = None
  if charge_vram
    match vram.try_reserve!(vm_id, size)
      when Ok(outcome) then pressure_evt = outcome.pressure_event
      when Err(_)      then return sa.DispatchOutcome.err_reply(-2_i32, op.HeliosErrorCode::VramQuotaExceeded, "VM VRAM quota exceeded")
    end
  end
  mut vk_mem: UInt64 = 0_u64
  if vk_dev.alive?
    req_props = if is_host_vis then (vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT) else prop_flags end
    vk_mem = match vk_dev.allocate_memory!(size, 0xFFFF_FFFF_u32, req_props, 0_u64)
      when Ok(m) then m
      when Err(rc)
        if charge_vram then _ = vram.release!(vm_id, size) end
        log_vk_failure(contexts[ctx_idx].context_id, "vkAllocateMemory", rc, "allocation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkAllocateMemory failed")
    end
  end
  mem = res.MemoryResource.new(size: size, is_device_local: charge_vram, is_host_visible: is_host_vis, zero_initialized: zero_init, vk_handle: vk_mem, owned_by_shared: false)
  match contexts[ctx_idx].memories.insert!(mem)
    when Ok(h)
      match sb
        when Some(status_view) then _ = vram.mirror_to_status_block(vm_id, status_view)
        when None              then ()
      end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      w.write_bool!(zero_init)
      match pressure_evt
        when Some(evt) then sa.DispatchOutcome.ok_reply_with_event(w.to_array, op.OP_EVT_VRAM_PRESSURE, sa.pressure_event_to_array(evt))
        when None      then sa.DispatchOutcome.ok_reply(w.to_array)
      end
    when Err(e)
      if vk_dev.alive? && vk_mem != 0_u64 then vk_dev.free_memory!(vk_mem) end
      if charge_vram then _ = vram.release!(vm_id, size) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "device memory handle cap exceeded")
  end
end

def dispatch_vk_free_memory!(
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_memories[mi].vk_handle
        is_dl = contexts[ctx_idx].icd_memories[mi].is_device_local
        is_shm = contexts[ctx_idx].icd_memories[mi].is_shm_suballoc
        is_sh = contexts[ctx_idx].icd_memories[mi].owned_by_shared
        msz = contexts[ctx_idx].icd_memories[mi].size
        contexts[ctx_idx].icd_memories[mi].alive = false
        _ = contexts[ctx_idx].memories.remove!(handle.HeliosHandle.from_raw(raw_h))
        if !is_sh
          if !is_shm && vk_dev.alive? && vh != 0_u64 then vk_dev.free_memory!(vh) end
          if is_dl
            _ = vram.release!(vm_id, msz)
            match sb
              when Some(status_view) then _ = vram.mirror_to_status_block(vm_id, status_view)
              when None              then ()
            end
          end
        end
        break
      end
    end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "FreeMemory missing handle") end
  match contexts[ctx_idx].memories.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(mem)
      if !mem.owned_by_shared
        if vk_dev.alive? && mem.vk_handle != 0_u64 then vk_dev.free_memory!(mem.vk_handle) end
        if mem.is_device_local
          _ = vram.release!(vm_id, mem.size)
          match sb
            when Some(status_view) then _ = vram.mirror_to_status_block(vm_id, status_view)
            when None              then ()
          end
        end
      end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e)
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid device memory handle")
  end
end

def dispatch_vk_register_shm_memory!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  shm_base_addr: UInt64,
  shm_coherent_heap_off: UInt64,
  shm_region_len: UInt64,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  size = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory missing size") end
  raw_ptr_or_off = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory missing host_ptr") end
  type_bits = match r.read_u32! when Ok(v) then v when Err(_) then 0xFFFF_FFFF_u32 end
  host_ptr = vk_exec.vk_resolve_shm_host_ptr(shm_base_addr, shm_coherent_heap_off, shm_region_len, raw_ptr_or_off, size)
  if host_ptr == 0_u64
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory offset/size outside COHERENT_SHM heap bounds")
  end
  req_align = if vk_dev.alive? && vk_dev.min_imported_host_ptr_align >= 4096_u64 && vk_dev.min_imported_host_ptr_align <= 65536_u64 then vk_dev.min_imported_host_ptr_align else 4096_u64 end
  if !vk_exec.vk_host_ptr_aligned?(host_ptr, req_align)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory requires minImportedHostPointerAlignment-aligned host pointer")
  end
  mut vk_mem: UInt64 = 0_u64
  if vk_dev.alive?
    eff_bits = match vk_dev.query_host_pointer_memory_type_bits(host_ptr)
      when Ok(bits)
        masked = bits & type_bits
        if masked == 0_u32
          log_vk_failure(contexts[ctx_idx].context_id, "vkGetMemoryHostPointerPropertiesEXT", -1000072003_i32, "COHERENT_SHM host pointer incompatible with memoryTypeBits")
          return sa.DispatchOutcome.err_reply(-1000072003_i32, op.HeliosErrorCode::InternalError, "COHERENT_SHM host pointer incompatible with requested memoryTypeBits")
        end
        masked
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkGetMemoryHostPointerPropertiesEXT", rc, "COHERENT_SHM host-pointer property query failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "COHERENT_SHM host-pointer property query failed")
    end
    vk_mem = match vk_dev.allocate_memory!(size, eff_bits, vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT, host_ptr)
      when Ok(m) then m
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkAllocateMemory(COHERENT_SHM)", rc, "host-pointer import failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "COHERENT_SHM host-pointer vkAllocateMemory failed")
    end
  end
  zero_init = gpu.memory_requires_zero_init?(true, true)
  is_icd = contexts[ctx_idx].icd_wire_mode
  slab_vk = if is_icd then 0_u64 else vk_mem end
  mem = res.MemoryResource.new(size: size, is_device_local: false, is_host_visible: true, zero_initialized: zero_init, vk_handle: slab_vk, owned_by_shared: false)
  match contexts[ctx_idx].memories.insert!(mem)
    when Ok(h)
      if is_icd
        entry_sm = res.IcdMemoryEntry.new(
          guest_handle: h.raw, alive: true, size: size, is_device_local: false,
          is_host_visible: true, zero_initialized: zero_init, is_shm_suballoc: false,
          shm_slab_offset: 0_u64, vk_handle: vk_mem, owned_by_shared: false
        )
        mut placed_sm = false
        for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
          if !contexts[ctx_idx].icd_memories[mi].alive
            contexts[ctx_idx].icd_memories[mi] = entry_sm
            placed_sm = true
            break
          end
        end
        if !placed_sm then contexts[ctx_idx].icd_memories.push!(entry_sm) end
      end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      w.write_bool!(zero_init)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_mem != 0_u64 then vk_dev.free_memory!(vk_mem) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "device memory handle cap exceeded")
  end
end

def dispatch_vk_write_memory_range!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    data = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
        msz = contexts[ctx_idx].icd_memories[mi].size
        if !contexts[ctx_idx].icd_memories[mi].is_host_visible || off > msz || data.size > (msz - off)
          return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
        end
        vh = contexts[ctx_idx].icd_memories[mi].vk_handle
        if vk_dev.alive? && vh != 0_u64
          rc = vk_dev.write_memory_range!(vh, off, data)
          return vk_result_ok_reply(rc)
        end
        return vk_result_ok_reply(gpu.VK_SUCCESS)
      end
    end
    return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
  end
  mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing handle") end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing offset") end
  data = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing data") end
  mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
    when Ok(m)  then m
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
  end
  if !mem.is_host_visible || off > mem.size || data.size > (mem.size - off)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange out of bounds")
  end
  if vk_dev.alive? && mem.vk_handle != 0_u64
    rc = vk_dev.write_memory_range!(mem.vk_handle, off, data)
    if rc != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "write_memory_range", rc, "vkMapMemory/write failed")
      return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/write failed")
    end
  end
  sa.DispatchOutcome.ok_reply(Array[UInt8].new)
end

def dispatch_vk_read_memory_range_icd!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  sz = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
    if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
      msz = contexts[ctx_idx].icd_memories[mi].size
      if !contexts[ctx_idx].icd_memories[mi].is_host_visible || sz > sa.MAX_SHADER_UPLOAD_BYTES || off > msz || sz > (msz - off)
        mut ew = codec.BinWriter.create
        ew.write_i32!(slab.VK_ERROR_UNKNOWN)
        _ = ew.write_bytes!("".as_bytes)
        return sa.DispatchOutcome.ok_reply(ew.to_array)
      end
      vh = contexts[ctx_idx].icd_memories[mi].vk_handle
      mut w = codec.BinWriter.create
      if vk_dev.alive? && vh != 0_u64
        match vk_dev.read_memory_range!(vh, off, sz)
          when Ok(bytes)
            w.write_i32!(gpu.VK_SUCCESS)
            _ = w.write_bytes!(bytes.as_bytes)
            return sa.DispatchOutcome.ok_reply(w.to_array)
          when Err(rc)
            log_vk_failure(contexts[ctx_idx].context_id, "read_memory_range(ICD)", rc, "vkMapMemory/read failed")
            w.write_i32!(rc)
            _ = w.write_bytes!("".as_bytes)
            return sa.DispatchOutcome.ok_reply(w.to_array)
        end
      end
      zeros = Array[UInt8].filled(sz, 0_u8)
      w.write_i32!(gpu.VK_SUCCESS)
      _ = w.write_bytes!(zeros.as_bytes)
      return sa.DispatchOutcome.ok_reply(w.to_array)
    end
  end
  mut ew2 = codec.BinWriter.create
  ew2.write_i32!(slab.VK_ERROR_UNKNOWN)
  _ = ew2.write_bytes!("".as_bytes)
  sa.DispatchOutcome.ok_reply(ew2.to_array)
end

def dispatch_vk_read_memory_range!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_read_memory_range_icd!(mut contexts, ctx_idx, mut vk_dev, payload)
  end
  mut r = codec.BinReader.from_bytes(payload)
  mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing handle") end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing offset") end
  sz = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing size") end
  mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
    when Ok(m)  then m
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
  end
  if !mem.is_host_visible || sz > sa.MAX_SHADER_UPLOAD_BYTES || off > mem.size || sz > (mem.size - off)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange out of bounds")
  end
  if vk_dev.alive? && mem.vk_handle != 0_u64
    match vk_dev.read_memory_range!(mem.vk_handle, off, sz)
      when Ok(bytes) then return sa.DispatchOutcome.ok_reply(take bytes)
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "read_memory_range", rc, "vkMapMemory/read failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/read failed")
    end
  end
  sa.DispatchOutcome.ok_reply(Array[UInt8].filled(sz, 0_u8))
end

# Zero-alloc H2G `BulkArena` fast path for large `OP_VK_READ_MEMORY_RANGE` replies.
pub def try_fast_h2g_vk_read_memory!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  comp_max_inline: UInt64,
  max_bulk_slice: UInt64
) -> Option[(Array[UInt8], RawPtr, UInt64)]
  return None if !vk_dev.alive? || comp_max_inline < 32_u64
  mut r = codec.BinReader.from_bytes(payload)
  mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return None end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return None end
  sz = match r.read_u64! when Ok(v) then v when Err(_) then return None end
  return None if sz == 0_u64 || sz > sa.MAX_SHADER_UPLOAD_BYTES
  is_icd = contexts[ctx_idx].icd_wire_mode
  hdr_len = if is_icd then 8_u64 else 0_u64 end
  return None if hdr_len + sz <= comp_max_inline - 32_u64 || hdr_len + sz > max_bulk_slice

  mut vh: UInt64 = 0_u64
  mut msz: UInt64 = 0_u64
  mut is_hv = false
  mut found = false
  if is_icd
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
        vh = contexts[ctx_idx].icd_memories[mi].vk_handle
        msz = contexts[ctx_idx].icd_memories[mi].size
        is_hv = contexts[ctx_idx].icd_memories[mi].is_host_visible
        found = true
        break
      end
    end
  else
    match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h))
      when Ok(m)
        vh = m.vk_handle; msz = m.size; is_hv = m.is_host_visible; found = true
      when Err(_) then ()
    end
  end
  return None if !found || !is_hv || vh == 0_u64 || off > msz || sz > (msz - off)
  raw_ptr = match vk_dev.read_memory_range_raw_ptr!(vh, off)
    when Ok(p)  then p
    when Err(_) then return None
  end
  mut hdr = Array[UInt8].with_capacity(hdr_len)
  if is_icd
    mut hw = codec.BinWriter.create
    hw.write_i32!(gpu.VK_SUCCESS)
    hw.write_u32!(sz.to_u32)
    hdr = hw.to_array
  end
  Some((take hdr, raw_ptr, sz))
end

# Dispatches VRAM-ledger-backed memory ops (`OP_VK_ALLOCATE_MEMORY`, `OP_VK_FREE_MEMORY`).
pub def dispatch_vk_mem_service_op!(
  opcode: UInt16,
  vm_id: StrView,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut vram: ledger.HeliosVramLedger,
  sb: Option[shm_layout.StatusBlockView]
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_ALLOCATE_MEMORY
    Some(dispatch_vk_allocate_memory!(vm_id, mut contexts, ctx_idx, mut vk_dev, payload, mut vram, sb))
  elsif opcode == op.OP_VK_FREE_MEMORY
    Some(dispatch_vk_free_memory!(vm_id, mut contexts, ctx_idx, mut vk_dev, payload, mut vram, sb))
  else
    None
  end
end

# Dispatches lock-free buffer/memory ops (`CREATE/DESTROY_BUFFER`, `GET_BUFFER_MEM_REQS`, `BIND_BUFFER_MEMORY2`, `REGISTER_SHM_MEMORY`, `WRITE/READ_MEMORY_RANGE`).
pub def dispatch_vk_mem_local_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  conditional_rendering_enabled: Bool,
  bda_allowed: Bool,
  shm_base_addr: UInt64,
  shm_coherent_heap_off: UInt64,
  shm_region_len: UInt64,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_CREATE_BUFFER
    Some(dispatch_vk_create_buffer!(mut contexts, ctx_idx, mut vk_dev, conditional_rendering_enabled, bda_allowed, payload))
  elsif opcode == op.OP_VK_DESTROY_BUFFER
    Some(dispatch_vk_destroy_buffer!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_BUFFER_MEM_REQS
    Some(dispatch_vk_get_buffer_mem_reqs!(mut contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_GET_BUFFER_DEVICE_ADDRESS
    Some(dispatch_vk_get_buffer_device_address!(mut contexts, ctx_idx, vk_dev, bda_allowed, payload))
  elsif opcode == op.OP_VK_BIND_BUFFER_MEMORY2
    Some(dispatch_vk_bind_buffer_memory!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_REGISTER_SHM_MEMORY
    Some(dispatch_vk_register_shm_memory!(mut contexts, ctx_idx, mut vk_dev, shm_base_addr, shm_coherent_heap_off, shm_region_len, payload))
  elsif opcode == op.OP_VK_WRITE_MEMORY_RANGE
    Some(dispatch_vk_write_memory_range!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_READ_MEMORY_RANGE
    Some(dispatch_vk_read_memory_range!(mut contexts, ctx_idx, mut vk_dev, payload))
  else
    None
  end
end
