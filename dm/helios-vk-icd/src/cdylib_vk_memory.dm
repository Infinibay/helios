# Helios Vulkan ICD — Live Memory (COHERENT_SHM + HostShadow) & Buffer C-ABI Implementations
# Owns:    vkAllocateMemory, vkFreeMemory, vkMapMemory[2], vkFlush/InvalidateMappedMemoryRanges, vk*Buffer*
# Flow:    cdylib_vk (proc dispatch) -> cdylib_vk_memory -> cdylib_vk_state -> transport (SHM/TCP) -> helios-host
# Failure: returns standard VkResult error codes; falls back cleanly from COHERENT_SHM to HostShadow
# Debug:   HELIOS_DEBUG=rpc,shm,gpu (zero-RPC flush/invalidate on COHERENT_SHM; single-copy async BulkArena on HostShadow)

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

# Attempts direct Write-Back BAR2 sub-slab allocation via broker + OP_VK_REGISTER_SHM_MEMORY.
def try_alloc_coherent_shm!(dev_ctx: UInt64, req_mt: UInt32, safe_sz: UInt64) -> Option[CoherentAllocResult]
  return None if dev_ctx == 0_u64 || st.transport_kind != tr.TRANSPORT_SHM_LEASED
  return None if !st.coherent_shm_enabled? || req_mt != st.coherent_shm_mt
  return None if safe_sz < 4096_u64 || safe_sz > 8388608_u64
  aligned_sz = (safe_sz + 4095_u64) & 0xFFFFFFFFFFFFF000_u64
  shm_off = match st.lease_or_bump_shm_slab!(aligned_sz)
    when Some(o) then o
    when None    then return None
  end
  type_bits: UInt32 = if req_mt < 32_u32 then (1_u32 << req_mt) else 0xFFFFFFFF_u32 end
  reg_req = vks.encode_register_shm_memory_req(aligned_sz, shm_off, type_bits)
  match st.live_call_rpc!(op.OP_VK_REGISTER_SHM_MEMORY, dev_ctx, reg_req.as_bytes)
    when Ok(rep) then
      match vks.decode_register_shm_memory_resp(rep.as_bytes)
        when Ok(reg_h) then
          if reg_h != 0_u64
            st.advance_shm_slab_cursor!(aligned_sz)
            raw_shm = st.load_raw_shm
            return Some(CoherentAllocResult.new(mem_handle: reg_h, bar2_ptr: raw_shm.shm_base + shm_off))
          end
          None
        when Err(_) then None
      end
    when Err(_) then None
  end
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

  mem_h = match ph.HeliosHandle.pack(ph.HandleType::DeviceMemory, st.dev_slot_u8, 1_u16, st.next_mem_slot!)
    when Some(hh) then hh.raw
    when None     then st.next_obj_handle
  end
  dev_ctx = st.dev_ctx_id
  mut final_mem_h: UInt64 = mem_h
  mut final_ptr_u64: UInt64 = 0_u64
  mut used_coherent_shm = false

  if coh = try_alloc_coherent_shm!(dev_ctx, req_mt, safe_sz)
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
    final_ptr_u64 = match ffi.CAllocBuf.alloc(safe_sz.to_size)
      when Some(b) then
        mut buf = b
        raw_p = trusted(reason: "detach CAllocBuf raw pointer for HostShadow table") do buf.into_raw! end
        Mem.volatile_zero(raw_p, safe_sz)
        ffi.ptr_to_u64(raw_p)
      when None    then 0_u64
    end
  end

  st.record_mem_slot!(final_mem_h, final_ptr_u64, safe_sz, used_coherent_shm)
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
  base_u64 = info.ptr_u64
  sz = info.size
  if base_u64 == 0_u64 || offset >= sz
    st.release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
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
def live_vk_unmap_memory(_dev: RawPtr, _mem_h: UInt64)
end

#[extern_c(no_unwind)]
def live_vk_unmap_memory2(_dev: RawPtr, _p_info: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_flush_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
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
        p_u64 = info.ptr_u64
        alloc_sz = info.size
        if p_u64 != 0_u64 && m_off < alloc_sz
          eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
          src_p = trusted(reason: "compute HostShadow flush source pointer") do
            Ffi.ptr_add(ffi.u64_to_ptr(p_u64), m_off.to_i64)
          end
          if st.transport_kind == tr.TRANSPORT_SHM_LEASED && eff_sz <= 0xFFFFFFFF_u64
            hdr = vks.encode_write_memory_range_header(mem_h, m_off, eff_sz.to_u32)
            _ = tr.raw_shm_send_header_and_raw_async!(
              st.load_raw_shm, op.OP_VK_WRITE_MEMORY_RANGE, st.alloc_seq_id!, dev_ctx, hdr.as_bytes, src_p, eff_sz
            )
          else
            mut bytes = Array[UInt8].with_capacity(eff_sz.to_size)
            if eff_sz > 0_u64
              bytes.resize!(eff_sz.to_size)
              trusted(reason: "copy mapped HostShadow range into flush RPC payload") do
                ffi.memmove!(bytes.as_mut_ptr, src_p, eff_sz)
              end
            end
            match vks.encode_write_memory_range_req(mem_h, m_off, bytes.as_bytes)
              when Ok(wreq) then _ = st.live_send_async!(op.OP_VK_WRITE_MEMORY_RANGE, dev_ctx, wreq.as_bytes)
              when Err(_)   then
            end
          end
        end
      end
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_invalidate_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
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
        p_u64 = info.ptr_u64
        alloc_sz = info.size
        if p_u64 != 0_u64 && m_off < alloc_sz
          eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
          rreq = vks.encode_read_memory_range_req(mem_h, m_off, eff_sz)
          match st.live_call_rpc!(op.OP_VK_READ_MEMORY_RANGE, dev_ctx, rreq.as_bytes)
            when Ok(rep) then
              match vks.decode_read_memory_range_resp(rep.as_bytes)
                when Ok(rr) then
                  if rr.vk_result == sc.VK_SUCCESS
                    dst_p = trusted(reason: "compute HostShadow invalidate destination pointer") do
                      Ffi.ptr_add(ffi.u64_to_ptr(p_u64), m_off.to_i64)
                    end
                    n_copy = if rr.data.size.to_u64 < eff_sz then rr.data.size.to_i64 else eff_sz.to_i64 end
                    if n_copy > 0
                      trusted(reason: "copy host readback bytes into mapped HostShadow") do
                        ffi.memmove!(dst_p, rr.data.as_ptr, n_copy.to_u64)
                      end
                    end
                  end
                when Err(_) then
              end
            when Err(_) then
          end
        end
      end
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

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
def live_vk_get_mem_reqs(_dev: RawPtr, obj: UInt64, p_reqs: RawPtr)
  return if Ffi.null?(p_reqs)
  st.acquire_lock!
  slot = st.find_buf_slot(obj)
  raw_sz = if slot >= 0 then st.buf_slot_size(slot) else 4096_u64 end
  st.release_lock!
  aligned_sz = if raw_sz == 0_u64 then 4096_u64 else ((raw_sz + 255_u64) & 0xFFFFFFFFFFFFFF00_u64) end
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_SIZE), aligned_sz)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_ALIGN), 256_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(p_reqs, vko.VK_MEM_REQS_OFF_TYPE_BITS), 0xFFFFFFFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_mem_reqs2(dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  obj = if Ffi.null?(p_info) then 0_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_info, off)) end
  live_vk_get_mem_reqs(dev, obj, Ffi.ptr_add(p_reqs2, off))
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
  elsif st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements") || st.cstr_eq?(p_name, "vkGetImageMemoryRequirements")
    return Ffi.ptr_add(live_vk_get_mem_reqs, 0)
  elsif st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements2") || st.cstr_eq?(p_name, "vkGetBufferMemoryRequirements2KHR") ||
        st.cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirements") || st.cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirementsKHR") ||
        st.cstr_eq?(p_name, "vkGetImageMemoryRequirements2") || st.cstr_eq?(p_name, "vkGetImageMemoryRequirements2KHR") ||
        st.cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirements") || st.cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirementsKHR")
    return Ffi.ptr_add(live_vk_get_mem_reqs2, 0)
  end
  Ffi.null
end
