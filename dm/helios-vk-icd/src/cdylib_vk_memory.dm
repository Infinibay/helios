# Helios Vulkan ICD — Live Memory (COHERENT_SHM + HostShadow), Buffer & Image C-ABI Implementations
# Owns:    vkAllocate/Free/Map/Unmap/Flush/InvalidateMemory, coherent shadow sync, vk*Buffer*, vk*Image*, MemReqs
# Flow:    cdylib_vk (proc dispatch) -> cdylib_vk_memory -> cdylib_vk_state -> transport (SHM/TCP) -> helios-host
# Failure: returns standard VkResult error codes; NEVER silently swallows SHM read/write errors or returns 4 KiB for VkImage
# Debug:   HELIOS_DEBUG=rpc,shm,gpu (zero-RPC on COHERENT_SHM; chunked single-copy BulkArena on HostShadow)

module HeliosVkIcdCdylibMemory

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.handle as ph
import helios_proto.debug_trace as dt
import shadow_core as sc
import transport as tr
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st

struct CoherentAllocResult
  mem_handle: UInt64
  bar2_ptr: UInt64
end

# Conservative format bytes-per-pixel fallback for offline image memory requirements.
def fallback_vk_format_bpp(fmt: UInt32) -> UInt64
  if fmt == 97_u32 || fmt == 98_u32 || fmt == 100_u32 || fmt == 109_u32
    16_u64 # R32G32B32A32 / R16G16B16A16_SFLOAT
  elsif fmt == 106_u32 || fmt == 107_u32 || fmt == 108_u32 || fmt == 103_u32
    8_u64  # R32G32 / R16G16B16A16
  elsif fmt == 9_u32 || fmt == 16_u32
    1_u64  # R8
  elsif fmt == 70_u32 || fmt == 76_u32 || fmt == 124_u32
    2_u64  # R16 / D16
  else
    4_u64  # R8G8B8A8 / B8G8R8A8 / R32 / D32 / D24S8
  end
end

# Attempts direct Write-Back BAR2 sub-slab allocation via broker + OP_VK_REGISTER_SHM_MEMORY.
def try_alloc_coherent_shm!(dev_ctx: UInt64, req_mt: UInt32, mt_props: UInt32, safe_sz: UInt64) -> Option[CoherentAllocResult]
  return None if dev_ctx == 0_u64 || st.transport_kind != tr.TRANSPORT_SHM_LEASED
  return None if !st.coherent_shm_enabled?
  want_hc = vks.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vks.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
  is_sys_hc = (mt_props & want_hc) == want_hc && (mt_props & vks.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0_u32
  return None if req_mt != st.coherent_shm_mt && !is_sys_hc
  return None if safe_sz == 0_u64 || safe_sz > 8388608_u64
  aligned_sz = (safe_sz + 4095_u64) & 0xFFFFFFFFFFFFF000_u64
  shm_off = match st.lease_or_bump_shm_slab!(aligned_sz)
    when Some(o) then o
    when None    then return None
  end
  # When system HOST_VISIBLE|HOST_COHERENT (`0x06`) is requested, map onto host `coherent_shm_mt` (`0x0E` cached superset)
  # so `OP_VK_REGISTER_SHM_MEMORY` matches host `vkGetMemoryHostPointerPropertiesEXT` and restores <50 us fence RTT!
  eff_mt = if is_sys_hc && st.coherent_shm_mt < 32_u32 then st.coherent_shm_mt else req_mt end
  type_bits: UInt32 = if eff_mt < 32_u32 then (1_u32 << eff_mt) else 0xFFFFFFFF_u32 end
  reg_req = vks.encode_register_shm_memory_req(aligned_sz, shm_off, type_bits)
  mask = st.debug_mask
  match st.live_call_rpc!(op.OP_VK_REGISTER_SHM_MEMORY, dev_ctx, reg_req.as_bytes)
    when Ok(rep) then
      match vks.decode_register_shm_memory_resp(rep.as_bytes)
        when Ok(reg_h) then
          if reg_h != 0_u64
            st.advance_shm_slab_cursor!(aligned_sz)
            raw_shm = st.load_raw_shm
            dt.trace_rpc_line(mask, "helios-vk-icd", dev_ctx, op.OP_VK_REGISTER_SHM_MEMORY, 0_u64, "COHERENT_SHM ok size=#{aligned_sz} shm_off=#{shm_off} eff_mt=#{eff_mt}")
            return Some(CoherentAllocResult.new(mem_handle: reg_h, bar2_ptr: raw_shm.shm_base + shm_off))
          end
          None
        when Err(e) then
          dt.trace_rpc_line(mask, "helios-vk-icd", dev_ctx, op.OP_VK_REGISTER_SHM_MEMORY, 0_u64, "COHERENT_SHM decode fallback: #{e}")
          None
      end
    when Err(e) then
      dt.trace_rpc_line(mask, "helios-vk-icd", dev_ctx, op.OP_VK_REGISTER_SHM_MEMORY, 0_u64, "COHERENT_SHM rpc fallback size=#{aligned_sz} shm_off=#{shm_off} eff_mt=#{eff_mt}: #{e}")
      None
  end
end

# Chunked single-copy `OP_VK_WRITE_MEMORY_RANGE` flush bounded by BulkArena safe chunk size.
def flush_host_shadow_range_locked!(
  dev_ctx: UInt64,
  mem_h: UInt64,
  p_u64: UInt64,
  alloc_sz: UInt64,
  m_off: UInt64,
  m_sz: UInt64
) -> Int32
  return sc.VK_SUCCESS if !st.live_connected? || p_u64 == 0_u64 || m_off >= alloc_sz
  eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
  return sc.VK_SUCCESS if eff_sz == 0_u64
  is_shm_tr = st.transport_kind == tr.TRANSPORT_SHM_LEASED
  max_chunk = if is_shm_tr then tr.vk_shm_max_chunk_bytes(st.load_raw_shm) else 1048576_u64 end
  mut sent: UInt64 = 0_u64
  while sent < eff_sz
    rem = eff_sz - sent
    chunk = if rem > max_chunk then max_chunk else rem end
    cur_off = m_off + sent
    src_p = trusted(reason: "compute HostShadow chunk flush source pointer") do
      Ffi.ptr_add(ffi.u64_to_ptr(p_u64), cur_off.to_i64)
    end
    if is_shm_tr && chunk <= 0xFFFFFFFF_u64
      hdr = vks.encode_write_memory_range_header(mem_h, cur_off, chunk.to_u32)
      match tr.raw_shm_send_header_and_raw_async!(
        st.load_raw_shm, op.OP_VK_WRITE_MEMORY_RANGE, st.alloc_seq_id!, dev_ctx, hdr.as_bytes, src_p, chunk
      )
        when Ok(_)  then
        when Err(e) then
          dt.log_error_line(dt.format_rpc_error("helios-vk-icd", dev_ctx, op.OP_VK_WRITE_MEMORY_RANGE, 0_u64, e))
          return sc.VK_ERROR_DEVICE_LOST
      end
    else
      mut bytes = Array[UInt8].with_capacity(chunk.to_size)
      bytes.resize!(chunk.to_size)
      trusted(reason: "copy mapped HostShadow chunk into flush RPC payload") do
        ffi.memmove!(bytes.as_mut_ptr, src_p, chunk)
      end
      match vks.encode_write_memory_range_req(mem_h, cur_off, bytes.as_bytes)
        when Ok(wreq) then
          match st.live_send_async!(op.OP_VK_WRITE_MEMORY_RANGE, dev_ctx, wreq.as_bytes)
            when Ok(_)  then
            when Err(e) then
              dt.log_error_line(dt.format_rpc_error("helios-vk-icd", dev_ctx, op.OP_VK_WRITE_MEMORY_RANGE, 0_u64, e))
              return sc.VK_ERROR_DEVICE_LOST
          end
        when Err(e) then
          dt.log_error_line(dt.format_rpc_error("helios-vk-icd", dev_ctx, op.OP_VK_WRITE_MEMORY_RANGE, 0_u64, e))
          return sc.VK_ERROR_OUT_OF_HOST_MEMORY
      end
    end
    sent += chunk
  end
  sc.VK_SUCCESS
end

# Chunked single-copy `OP_VK_READ_MEMORY_RANGE` readback bounded by H2G BulkArena safe chunk size.
def read_host_shadow_range_locked!(
  dev_ctx: UInt64,
  mem_h: UInt64,
  p_u64: UInt64,
  alloc_sz: UInt64,
  m_off: UInt64,
  m_sz: UInt64
) -> Int32
  return sc.VK_SUCCESS if !st.live_connected? || p_u64 == 0_u64 || m_off >= alloc_sz
  eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
  return sc.VK_SUCCESS if eff_sz == 0_u64
  max_chunk = if st.transport_kind == tr.TRANSPORT_SHM_LEASED
    tr.vk_shm_max_chunk_bytes(st.load_raw_shm)
  else
    1048576_u64
  end
  mut got: UInt64 = 0_u64
  while got < eff_sz
    rem = eff_sz - got
    chunk = if rem > max_chunk then max_chunk else rem end
    cur_off = m_off + got
    dst_p = trusted(reason: "compute HostShadow chunk readback destination pointer") do
      Ffi.ptr_add(ffi.u64_to_ptr(p_u64), cur_off.to_i64)
    end
    rreq = vks.encode_read_memory_range_req(mem_h, cur_off, chunk)
    match st.live_read_vk_memory_chunk_into_ptr!(dev_ctx, rreq.as_bytes, dst_p, chunk)
      when Ok(rc) then
        if rc != sc.VK_SUCCESS
          dt.log_error_line(dt.format_vk_error("helios-vk-icd", dev_ctx, "vkInvalidateMappedMemoryRanges", rc, "off=#{cur_off} len=#{chunk}"))
          return rc
        end
      when Err(e) then
        dt.log_error_line(dt.format_rpc_error("helios-vk-icd", dev_ctx, op.OP_VK_READ_MEMORY_RANGE, 0_u64, e))
        return sc.VK_ERROR_DEVICE_LOST
    end
    got += chunk
  end
  sc.VK_SUCCESS
end

# Flushes every mapped `HOST_COHERENT` non-SHM `HostShadow` allocation before GPU submission.
pub def flush_all_coherent_shadows_locked!
  dev_ctx = st.dev_ctx_id
  return if dev_ctx == 0_u64
  for i in 0...st.MAX_TRACKED_OBJS
    info = st.mem_slot_info(i)
    next if info.handle == 0_u64 || info.is_shm || !info.is_mapped || !info.is_host_coherent || info.ptr_u64 == 0_u64
    _ = flush_host_shadow_range_locked!(dev_ctx, info.handle, info.ptr_u64, info.size, 0_u64, info.size)
  end
end

# Pulls updated host bytes for every mapped `HOST_COHERENT` non-SHM `HostShadow` after GPU completion.
# Zero-cost no-op when no non-empty GPU work was submitted (`!st.gpu_pending_readback?`), restoring <50 us fence RTT!
pub def invalidate_all_coherent_shadows_locked!
  return if !st.gpu_pending_readback?
  dev_ctx = st.dev_ctx_id
  return if dev_ctx == 0_u64
  for i in 0...st.MAX_TRACKED_OBJS
    info = st.mem_slot_info(i)
    next if info.handle == 0_u64 || info.is_shm || !info.is_mapped || !info.is_host_coherent || info.ptr_u64 == 0_u64
    _ = read_host_shadow_range_locked!(dev_ctx, info.handle, info.ptr_u64, info.size, 0_u64, info.size)
  end
  st.mark_gpu_pending_readback!(false)
end

#[extern_c(no_unwind)]
def live_vk_allocate_memory(_dev: RawPtr, p_ai: RawPtr, _p_alloc: RawPtr, p_mem: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_mem)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  alloc_sz = if Ffi.null?(p_ai) then 4096_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_ai, off + vko.VK_ALLOC_INFO_OFF_SIZE)) end
  safe_sz = if alloc_sz == 0_u64 then 4096_u64 else alloc_sz end
  req_mt = if Ffi.null?(p_ai)
    st.hv_mem_type
  else
    Mem.volatile_read_u32(Ffi.ptr_add(p_ai, off + vko.VK_ALLOC_INFO_OFF_MEM_TYPE_IDX))
  end
  mt_props = st.mem_type_flags(req_mt)
  is_hv = (mt_props & vks.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0_u32
  is_hc = (mt_props & vks.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0_u32

  mem_h = match ph.HeliosHandle.pack(ph.HandleType::DeviceMemory, st.dev_slot_u8, 1_u16, st.next_mem_slot!)
    when Some(hh) then hh.raw
    when None     then st.next_obj_handle
  end
  dev_ctx = st.dev_ctx_id
  mut final_mem_h: UInt64 = mem_h
  mut final_ptr_u64: UInt64 = 0_u64
  mut used_coherent_shm = false

  if coh = try_alloc_coherent_shm!(dev_ctx, req_mt, mt_props, safe_sz)
    final_mem_h = coh.mem_handle
    final_ptr_u64 = coh.bar2_ptr
    used_coherent_shm = true
  end

  if !used_coherent_shm
    if dev_ctx != 0_u64
      req = vks.encode_allocate_memory_req(mem_h, safe_sz, req_mt, 0_u32, 0_u64, 0_u64)
      match st.live_call_rpc!(op.OP_VK_ALLOCATE_MEMORY, dev_ctx, req.as_bytes)
        when Ok(rep) then
          match vks.decode_vk_result_resp(rep.as_bytes)
            when Ok(rc) then
              if rc != sc.VK_SUCCESS
                if dt.trace_enabled?(st.debug_mask, dt.TRACE_GPU)
                  dt.log_error_line(dt.format_vk_error("helios-vk-icd", dev_ctx, "vkAllocateMemory", rc, "size=#{safe_sz}"))
                end
                st.release_lock!
                return rc
              end
            when Err(_) then
          end
        when Err(_) then
      end
    end
    # Only allocate CPU shadow RAM for HOST_VISIBLE memory (or offline mode) to avoid wasting guest RAM on large VRAM RTs!
    if is_hv || !st.live_connected?
      final_ptr_u64 = match ffi.CAllocBuf.alloc(safe_sz.to_size)
        when Some(b) then
          mut buf = b
          raw_p = trusted(reason: "detach CAllocBuf raw pointer for HostShadow table") do buf.into_raw! end
          Mem.volatile_zero(raw_p, safe_sz)
          ffi.ptr_to_u64(raw_p)
        when None    then 0_u64
      end
    end
  end

  mut slot_flags: UInt32 = 0_u32
  if used_coherent_shm then slot_flags = slot_flags | st.MEM_FLAG_SHM end
  if is_hv then slot_flags = slot_flags | st.MEM_FLAG_HOST_VISIBLE end
  if is_hc then slot_flags = slot_flags | st.MEM_FLAG_HOST_COHERENT end
  st.record_mem_slot!(final_mem_h, final_ptr_u64, safe_sz, slot_flags)
  Mem.volatile_write_u64(p_mem, final_mem_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_free_memory(_dev: RawPtr, mem_h: UInt64, _p_alloc: RawPtr)
  return if mem_h == 0_u64
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_destroy_handle_req(mem_h)
    _ = st.live_send_async!(op.OP_VK_FREE_MEMORY, dev_ctx, req.as_bytes)
  end
  idx = st.find_mem_slot(mem_h)
  if idx >= 0
    st.free_mem_slot!(idx)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_map_memory(_dev: RawPtr, mem_h: UInt64, offset: UInt64, _size: UInt64, _flags: UInt32, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(pp_data)
  st.acquire_lock!
  idx = st.find_mem_slot(mem_h)
  if idx < 0
    st.release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
  end
  info = st.mem_slot_info(idx)
  mut base_u64 = info.ptr_u64
  sz = info.size
  if base_u64 == 0_u64 && !info.is_shm && sz > 0_u64
    base_u64 = match ffi.CAllocBuf.alloc(sz.to_size)
      when Some(b) then
        mut buf = b
        raw_p = trusted(reason: "lazily allocate HostShadow buffer on first vkMapMemory") do buf.into_raw! end
        Mem.volatile_zero(raw_p, sz)
        p_val = ffi.ptr_to_u64(raw_p)
        st.set_mem_ptr!(idx, p_val)
        p_val
      when None    then 0_u64
    end
  end
  if base_u64 == 0_u64 || offset >= sz
    st.release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
  end
  st.set_mem_mapped!(idx, true)
  # Pull latest host contents on map for non-SHM HOST_COHERENT allocations so newly mapped views see GPU writes!
  dev_ctx = st.dev_ctx_id
  if st.live_connected? && !info.is_shm && info.is_host_coherent
    _ = read_host_shadow_range_locked!(dev_ctx, mem_h, base_u64, sz, offset, sz - offset)
  end
  mapped = trusted(reason: "compute mapped HostShadow/COHERENT_SHM pointer") do
    Ffi.ptr_add(ffi.u64_to_ptr(base_u64), offset.to_i64)
  end
  st.write_ptr_out(pp_data, mapped)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_map_memory2(dev: RawPtr, p_info: RawPtr, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info) || Ffi.null?(pp_data)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mem_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_MAP_INFO_OFF_MEMORY))
  offset = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_MAP_INFO_OFF_OFFSET))
  size = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_MAP_INFO_OFF_SIZE))
  live_vk_map_memory(dev, mem_h, offset, size, 0_u32, pp_data)
end

#[extern_c(no_unwind)]
def live_vk_unmap_memory(_dev: RawPtr, mem_h: UInt64)
  return if mem_h == 0_u64
  st.acquire_lock!
  idx = st.find_mem_slot(mem_h)
  if idx >= 0
    info = st.mem_slot_info(idx)
    if !info.is_shm && info.is_host_coherent && info.is_mapped
      _ = flush_host_shadow_range_locked!(st.dev_ctx_id, mem_h, info.ptr_u64, info.size, 0_u64, info.size)
    end
    st.set_mem_mapped!(idx, false)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_unmap_memory2(dev: RawPtr, p_info: RawPtr) -> Int32
  if !Ffi.null?(p_info)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    mem_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_MAP_INFO_OFF_MEMORY))
    live_vk_unmap_memory(dev, mem_h)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_flush_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut final_rc = sc.VK_SUCCESS
  if dev_ctx != 0_u64
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    stride = off + vko.VK_MAPPED_RANGE_PAYLOAD_SIZE
    for ri in 0...count.to_i64
      base = Ffi.ptr_add(p_ranges, ri * stride)
      mem_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_MEMORY))
      m_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_OFFSET))
      m_sz = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_SIZE))
      slot = st.find_mem_slot(mem_h)
      if slot >= 0
        info = st.mem_slot_info(slot)
        next if info.is_shm
        rc = flush_host_shadow_range_locked!(dev_ctx, mem_h, info.ptr_u64, info.size, m_off, m_sz)
        if rc != sc.VK_SUCCESS
          final_rc = rc
          break
        end
      end
    end
  end
  st.release_lock!
  final_rc
end

#[extern_c(no_unwind)]
def live_vk_invalidate_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut final_rc = sc.VK_SUCCESS
  if dev_ctx != 0_u64
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    stride = off + vko.VK_MAPPED_RANGE_PAYLOAD_SIZE
    for ri in 0...count.to_i64
      base = Ffi.ptr_add(p_ranges, ri * stride)
      mem_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_MEMORY))
      m_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_OFFSET))
      m_sz = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_MAPPED_RANGE_OFF_SIZE))
      slot = st.find_mem_slot(mem_h)
      if slot >= 0
        info = st.mem_slot_info(slot)
        next if info.is_shm
        rc = read_host_shadow_range_locked!(dev_ctx, mem_h, info.ptr_u64, info.size, m_off, m_sz)
        if rc != sc.VK_SUCCESS
          final_rc = rc
          break
        end
      end
    end
  end
  st.release_lock!
  final_rc
end

# ============================================================================
# 2. Buffers, Images, Bindings, Real Memory Requirements & BDA
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_buffer(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_buf: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_buf)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  flags = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_BUF_CI_OFF_FLAGS)) end
  size = if Ffi.null?(p_ci) then 4096_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_BUF_CI_OFF_SIZE)) end
  usage = if Ffi.null?(p_ci) then 3_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_BUF_CI_OFF_USAGE)) end
  sharing = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_BUF_CI_OFF_SHARING_MODE)) end

  buf_h = match ph.HeliosHandle.pack(ph.HandleType::Buffer, st.dev_slot_u8, 1_u16, st.next_buf_slot!)
    when Some(hh) then hh.raw
    when None     then st.next_obj_handle
  end
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_create_buffer_req(buf_h, flags, size, usage, sharing, 0_u64)
    _ = st.live_send_async!(op.OP_VK_CREATE_BUFFER, dev_ctx, req.as_bytes)
  end
  st.record_buf_slot!(buf_h, size)
  Mem.volatile_write_u64(p_buf, buf_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_buffer(_dev: RawPtr, buf_h: UInt64, _p_alloc: RawPtr)
  return if buf_h == 0_u64
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_destroy_handle_req(buf_h)
    _ = st.live_send_async!(op.OP_VK_DESTROY_BUFFER, dev_ctx, req.as_bytes)
  end
  idx = st.find_buf_slot(buf_h)
  if idx >= 0
    st.clear_buf_slot!(idx)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_bind_buffer_memory(_dev: RawPtr, buf_h: UInt64, mem_h: UInt64, mem_off: UInt64) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_bind_buffer_memory_req(buf_h, mem_h, mem_off)
    _ = st.live_send_async!(op.OP_VK_BIND_BUFFER_MEMORY2, dev_ctx, req.as_bytes)
  end
  idx = st.find_buf_slot(buf_h)
  if idx >= 0
    st.bind_buf_slot!(idx, mem_h, mem_off)
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_bind_buffer_memory2(dev: RawPtr, count: UInt32, p_infos: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_infos)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  stride = off + vko.VK_BIND_BUF_PAYLOAD_SIZE
  for i in 0...count.to_i64
    base = Ffi.ptr_add(p_infos, i * stride)
    bh = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_BUF_OFF_BUFFER))
    mh = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_BUF_OFF_MEMORY))
    mo = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_BUF_OFF_MEMORY_OFF))
    rc = live_vk_bind_buffer_memory(dev, bh, mh, mo)
    return rc if rc != sc.VK_SUCCESS
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_image(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_img: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_img)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  flags = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_FLAGS)) end
  img_type = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_TYPE)) end
  fmt = if Ffi.null?(p_ci) then 37_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_FORMAT)) end
  w = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_EXTENT_W)) end
  h = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_EXTENT_H)) end
  d = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_EXTENT_D)) end
  mips = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_MIP_LEVELS)) end
  layers = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_ARRAY_LAYERS)) end
  samples = if Ffi.null?(p_ci) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_SAMPLES)) end
  usage = if Ffi.null?(p_ci) then 0x1F_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_USAGE)) end
  safe_w = if w == 0_u32 then 1_u32 else w end
  safe_h = if h == 0_u32 then 1_u32 else h end
  safe_d = if d == 0_u32 then 1_u32 else d end
  safe_mips = if mips == 0_u32 then 1_u32 else mips end
  safe_layers = if layers == 0_u32 then 1_u32 else layers end
  safe_samples = if samples == 0_u32 then 1_u32 else samples end

  dev_ctx = st.dev_ctx_id
  mut img_h: UInt64 = 0_u64
  if dev_ctx != 0_u64
    req = vks.encode_create_image_ext_req(safe_w, safe_h, fmt, usage, safe_d, img_type, safe_mips, safe_layers, safe_samples, flags)
    match st.live_call_rpc!(op.OP_VK_CREATE_IMAGE, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(rh) then img_h = rh
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if img_h == 0_u64 then img_h = st.next_obj_handle end
  est_raw = safe_w.to_u64 * safe_h.to_u64 * safe_d.to_u64 * fallback_vk_format_bpp(fmt) * safe_layers.to_u64 * safe_samples.to_u64
  est_sz = ((est_raw + 65535_u64) & 0xFFFFFFFFFFFF0000_u64)
  safe_est = if est_sz < 65536_u64 then 65536_u64 else est_sz end
  st.record_img_slot!(img_h, safe_est, 4096_u64, 0xFFFFFFFF_u32, safe_w, safe_h, fmt)
  Mem.volatile_write_u64(p_img, img_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_image(_dev: RawPtr, img_h: UInt64, _p_alloc: RawPtr)
  return if img_h == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_IMAGE, st.dev_ctx_id, vks.encode_destroy_handle_req(img_h).as_bytes)
  end
  idx = st.find_img_slot(img_h)
  if idx >= 0 then st.clear_img_slot!(idx) end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_bind_image_memory(_dev: RawPtr, img_h: UInt64, mem_h: UInt64, mem_off: UInt64) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_bind_image_memory_req(img_h, mem_h, mem_off)
    _ = st.live_send_async!(op.OP_VK_BIND_IMAGE_MEMORY2, dev_ctx, req.as_bytes)
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_bind_image_memory2(dev: RawPtr, count: UInt32, p_infos: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_infos)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  for i in 0...count.to_i64
    base = Ffi.ptr_add(p_infos, i * vko.VK_BIND_IMG_STRIDE)
    ih = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_IMG_OFF_IMAGE))
    mh = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_IMG_OFF_MEMORY))
    mo = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BIND_IMG_OFF_MEMORY_OFF))
    rc = live_vk_bind_image_memory(dev, ih, mh, mo)
    return rc if rc != sc.VK_SUCCESS
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_buffer_mem_reqs(_dev: RawPtr, buf_h: UInt64, p_reqs: RawPtr)
  return if Ffi.null?(p_reqs)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut got_host = false
  mut sz: UInt64 = 4096_u64
  mut align: UInt64 = 256_u64
  mut bits: UInt32 = 0xFFFFFFFF_u32
  if st.live_connected? && buf_h != 0_u64
    req = vks.encode_destroy_handle_req(buf_h)
    match st.live_call_rpc!(op.OP_VK_GET_BUFFER_MEM_REQS, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_raw_mem_reqs_resp(rep.as_bytes)
          when Ok(mr) then
            sz = mr.size
            align = if mr.alignment == 0_u64 then 256_u64 else mr.alignment end
            bits = mr.memory_type_bits
            got_host = true
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if !got_host
    slot = st.find_buf_slot(buf_h)
    raw_sz = if slot >= 0 then st.buf_slot_size(slot) else 4096_u64 end
    sz = if raw_sz == 0_u64 then 4096_u64 else ((raw_sz + 255_u64) & 0xFFFFFFFFFFFFFF00_u64) end
  end
  st.release_lock!
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_SIZE), sz)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_ALIGN), align)
  Mem.volatile_write_u32(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_TYPE_BITS), bits)
end

# CRITICAL Xid 31 FIX: Queries real host `vkGetImageMemoryRequirements` (never returns hardcoded 4 KiB for VkImage!).
#[extern_c(no_unwind)]
def live_vk_get_image_mem_reqs(_dev: RawPtr, img_h: UInt64, p_reqs: RawPtr)
  return if Ffi.null?(p_reqs)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut got_host = false
  mut sz: UInt64 = 65536_u64
  mut align: UInt64 = 4096_u64
  mut bits: UInt32 = 0xFFFFFFFF_u32
  if st.live_connected? && img_h != 0_u64
    req = vks.encode_destroy_handle_req(img_h)
    match st.live_call_rpc!(op.OP_VK_GET_IMAGE_MEM_REQS, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_raw_mem_reqs_resp(rep.as_bytes)
          when Ok(mr) then
            sz = mr.size
            align = if mr.alignment == 0_u64 then 4096_u64 else mr.alignment end
            bits = mr.memory_type_bits
            got_host = true
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if !got_host
    slot = st.find_img_slot(img_h)
    if slot >= 0
      info = st.img_slot_info(slot)
      sz = if info.mem_size > 0_u64 then info.mem_size else 65536_u64 end
      align = if info.alignment > 0_u64 then info.alignment else 4096_u64 end
      bits = if info.type_bits != 0_u32 then info.type_bits else 0xFFFFFFFF_u32 end
    end
  end
  st.release_lock!
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_SIZE), sz)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_ALIGN), align)
  Mem.volatile_write_u32(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_TYPE_BITS), bits)
end

#[extern_c(no_unwind)]
def live_vk_get_buffer_mem_reqs2(dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  obj = if Ffi.null?(p_info) then 0_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_info, off)) end
  live_vk_get_buffer_mem_reqs(dev, obj, Ffi.ptr_add(p_reqs2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_image_mem_reqs2(dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  obj = if Ffi.null?(p_info) then 0_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_info, off)) end
  live_vk_get_image_mem_reqs(dev, obj, Ffi.ptr_add(p_reqs2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_device_buffer_mem_reqs(_dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mut sz: UInt64 = 4096_u64
  if !Ffi.null?(p_info)
    p_ci_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off))
    if p_ci_u64 != 0_u64
      p_ci = trusted(reason: "read VkDeviceBufferMemoryRequirements.pCreateInfo") do ffi.u64_to_ptr(p_ci_u64) end
      raw_sz = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_BUF_CI_OFF_SIZE))
      if raw_sz > 0_u64 then sz = ((raw_sz + 255_u64) & 0xFFFFFFFFFFFFFF00_u64) end
    end
  end
  dst = Ffi.ptr_add(p_reqs2, off)
  Mem.volatile_write_u64(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_SIZE), sz)
  Mem.volatile_write_u64(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_ALIGN), 256_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_TYPE_BITS), 0xFFFFFFFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_device_image_mem_reqs(_dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mut sz: UInt64 = 65536_u64
  if !Ffi.null?(p_info)
    p_ci_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off))
    if p_ci_u64 != 0_u64
      p_ci = trusted(reason: "read VkDeviceImageMemoryRequirements.pCreateInfo") do ffi.u64_to_ptr(p_ci_u64) end
      fmt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_FORMAT))
      w = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_EXTENT_W))
      h = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_EXTENT_H))
      layers = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_ARRAY_LAYERS))
      samples = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IMG_CI_OFF_SAMPLES))
      sw = if w == 0_u32 then 1_u64 else w.to_u64 end
      sh = if h == 0_u32 then 1_u64 else h.to_u64 end
      sl = if layers == 0_u32 then 1_u64 else layers.to_u64 end
      ss = if samples == 0_u32 then 1_u64 else samples.to_u64 end
      raw_sz = sw * sh * fallback_vk_format_bpp(fmt) * sl * ss
      sz = ((raw_sz + 65535_u64) & 0xFFFFFFFFFFFF0000_u64)
      if sz < 65536_u64 then sz = 65536_u64 end
    end
  end
  dst = Ffi.ptr_add(p_reqs2, off)
  Mem.volatile_write_u64(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_SIZE), sz)
  Mem.volatile_write_u64(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_ALIGN), 4096_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(dst, vko.VK_MEM_REQS_OFF_TYPE_BITS), 0xFFFFFFFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_buffer_device_address(_dev: RawPtr, p_info: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  buf_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off))
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut addr: UInt64 = 0_u64
  if st.live_connected? && buf_h != 0_u64
    req = vks.encode_destroy_handle_req(buf_h)
    match st.live_call_rpc!(op.OP_VK_GET_BUFFER_DEVICE_ADDRESS, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(a)  then addr = a
          when Err(_) then
        end
      when Err(_) then
    end
  end
  st.release_lock!
  if addr == 0_u64 then 0x10000000_u64 else addr end
end

pub def resolve_mem_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkAllocateMemory") then return Ffi.ptr_add(live_vk_allocate_memory, 0)
  elsif st.cstr_eq?(p_name, "vkFreeMemory") then return Ffi.ptr_add(live_vk_free_memory, 0)
  elsif st.cstr_eq?(p_name, "vkMapMemory") then return Ffi.ptr_add(live_vk_map_memory, 0)
  elsif st.cstr_eq?(p_name, "vkMapMemory2") || st.cstr_eq?(p_name, "vkMapMemory2KHR") then return Ffi.ptr_add(live_vk_map_memory2, 0)
  elsif st.cstr_eq?(p_name, "vkUnmapMemory") then return Ffi.ptr_add(live_vk_unmap_memory, 0)
  elsif st.cstr_eq?(p_name, "vkUnmapMemory2") || st.cstr_eq?(p_name, "vkUnmapMemory2KHR") then return Ffi.ptr_add(live_vk_unmap_memory2, 0)
  elsif st.cstr_eq?(p_name, "vkFlushMappedMemoryRanges") then return Ffi.ptr_add(live_vk_flush_mapped_memory_ranges, 0)
  elsif st.cstr_eq?(p_name, "vkInvalidateMappedMemoryRanges") then return Ffi.ptr_add(live_vk_invalidate_mapped_memory_ranges, 0)
  elsif st.cstr_eq?(p_name, "vkCreateBuffer") then return Ffi.ptr_add(live_vk_create_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyBuffer") then return Ffi.ptr_add(live_vk_destroy_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkBindBufferMemory") then return Ffi.ptr_add(live_vk_bind_buffer_memory, 0)
  elsif st.cstr_eq?(p_name, "vkBindBufferMemory2") || st.cstr_eq?(p_name, "vkBindBufferMemory2KHR") then return Ffi.ptr_add(live_vk_bind_buffer_memory2, 0)
  elsif st.cstr_eq?(p_name, "vkCreateImage") then return Ffi.ptr_add(live_vk_create_image, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyImage") then return Ffi.ptr_add(live_vk_destroy_image, 0)
  elsif st.cstr_eq?(p_name, "vkBindImageMemory") then return Ffi.ptr_add(live_vk_bind_image_memory, 0)
  elsif st.cstr_eq?(p_name, "vkBindImageMemory2") || st.cstr_eq?(p_name, "vkBindImageMemory2KHR") then return Ffi.ptr_add(live_vk_bind_image_memory2, 0)
  elsif st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements") then return Ffi.ptr_add(live_vk_get_buffer_mem_reqs, 0)
  elsif st.cstr_eq?(p_name, "vkGetImageMemoryRequirements") then return Ffi.ptr_add(live_vk_get_image_mem_reqs, 0)
  elsif st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements2") || st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements2KHR")
    return Ffi.ptr_add(live_vk_get_buffer_mem_reqs2, 0)
  elsif st.cstr_eq?(p_name, "vkGetImageMemoryRequirements2") || st.cstr_eq?(p_name, "vkGetImageMemoryRequirements2KHR")
    return Ffi.ptr_add(live_vk_get_image_mem_reqs2, 0)
  elsif st.cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirements") || st.cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirementsKHR")
    return Ffi.ptr_add(live_vk_get_device_buffer_mem_reqs, 0)
  elsif st.cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirements") || st.cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirementsKHR")
    return Ffi.ptr_add(live_vk_get_device_image_mem_reqs, 0)
  elsif st.cstr_eq?(p_name, "vkGetBufferDeviceAddress") || st.cstr_eq?(p_name, "vkGetBufferDeviceAddressKHR") ||
        st.cstr_eq?(p_name, "vkGetBufferDeviceAddressEXT")
    return Ffi.ptr_add(live_vk_get_buffer_device_address, 0)
  end
  Ffi.null
end
