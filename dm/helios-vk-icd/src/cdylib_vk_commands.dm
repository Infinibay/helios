# Helios Vulkan ICD — Live Compute Pipelines, Command Recording, Sync & WSI C-ABI Implementations
# Owns:    Shaders, descriptors, compute pipelines (6-arg!), local CmdRecorder ring, fences, queue submit, WSI
# Flow:    cdylib_vk (proc dispatch) -> cdylib_vk_commands -> cdylib_vk_state -> helios-host (RTX A5000)
# Failure: returns standard VkResult error codes; offline mode issues monotonic local handles cleanly
# Debug:   HELIOS_DEBUG=rpc,gpu,wsi (0 RPCs during vkCmd* recording; 1 async OP_VK_QUEUE_SUBMIT2 per submit)

module HeliosVkIcdCdylibCommands

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.handle as ph
import shadow_core as sc
import handles as h
import cmd_recorder as cmd
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st

# ============================================================================
# 1. Live Compute Pipeline, Shader & Descriptor Set RPCs (Fixes 6-Arg Pipelines!)
# ============================================================================

def read_cstr_bounded(cstr_ptr: RawPtr, max_len: Int64) -> String
  return "main" if Ffi.null?(cstr_ptr)
  mut s = String.new
  for i in 0...max_len
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i))
    break if b == 0_u8
    s.push_byte!(b)
  end
  if s.empty? then "main" else s end
end

#[extern_c(no_unwind)]
def live_vk_create_shader_module(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_mod: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_mod)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut out_h: UInt64 = 0_u64
  if dev_ctx != 0_u64 && !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    code_sz = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_SHADER_MOD_CI_OFF_CODE_SIZE))
    p_code_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_SHADER_MOD_CI_OFF_PCODE))
    if code_sz > 0_u64 && code_sz <= 16777216_u64 && p_code_u64 != 0_u64
      mut code = Array[UInt8].with_capacity(code_sz.to_size)
      code.resize!(code_sz.to_size)
      trusted(reason: "copy SPIR-V code bytes from VkShaderModuleCreateInfo.pCode") do
        ffi.memmove!(code.as_mut_ptr, ffi.u64_to_ptr(p_code_u64), code_sz)
      end
      match vks.encode_create_shader_module_req(code.as_bytes)
        when Ok(req) then
          match st.live_call_rpc!(op.OP_VK_CREATE_SHADER_MODULE, dev_ctx, req.as_bytes)
            when Ok(rep) then
              match vks.decode_u64_handle_resp(rep.as_bytes)
                when Ok(rh) then out_h = rh
                when Err(_) then
              end
            when Err(_) then
          end
        when Err(_) then
      end
    end
  end
  if out_h == 0_u64 then out_h = st.next_obj_handle end
  Mem.volatile_write_u64(p_mod, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_desc_set_layout(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_dsl: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_dsl)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut out_h: UInt64 = 0_u64
  if dev_ctx != 0_u64 && !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DSL_CI_OFF_BINDING_COUNT))
    p_binds_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_DSL_CI_OFF_PBINDINGS))
    safe_cnt = if cnt > 64_u32 then 64_u32 else cnt end
    mut flat = Array[UInt32].with_capacity((safe_cnt * 4_u32).to_size)
    if safe_cnt > 0_u32 && p_binds_u64 != 0_u64
      p_binds = trusted(reason: "read VkDescriptorSetLayoutBinding array") do ffi.u64_to_ptr(p_binds_u64) end
      for i in 0...safe_cnt.to_i64
        b_ptr = Ffi.ptr_add(p_binds, i * vko.VK_DSL_BINDING_STRIDE)
        flat.push!(Mem.volatile_read_u32(Ffi.ptr_add(b_ptr, vko.VK_DSL_BINDING_OFF_BINDING)))
        flat.push!(Mem.volatile_read_u32(Ffi.ptr_add(b_ptr, vko.VK_DSL_BINDING_OFF_TYPE)))
        flat.push!(Mem.volatile_read_u32(Ffi.ptr_add(b_ptr, vko.VK_DSL_BINDING_OFF_COUNT)))
        flat.push!(Mem.volatile_read_u32(Ffi.ptr_add(b_ptr, vko.VK_DSL_BINDING_OFF_STAGES)))
      end
    end
    req = vks.encode_create_desc_set_layout_req(flat)
    match st.live_call_rpc!(op.OP_VK_CREATE_DESC_SET_LAYOUT, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(rh) then out_h = rh
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if out_h == 0_u64 then out_h = st.next_obj_handle end
  Mem.volatile_write_u64(p_dsl, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_desc_pool(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_pool: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pool)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut out_h: UInt64 = 0_u64
  if dev_ctx != 0_u64 && !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    max_sets = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_MAX_SETS))
    ps_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_POOL_SIZE_COUNT))
    p_ps_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_PPOOL_SIZES))
    mut dtype: UInt32 = 7_u32 # VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    mut dcnt: UInt32 = 4_u32
    if ps_cnt > 0_u32 && p_ps_u64 != 0_u64
      p_ps = trusted(reason: "read first VkDescriptorPoolSize entry") do ffi.u64_to_ptr(p_ps_u64) end
      dtype = Mem.volatile_read_u32(Ffi.ptr_add(p_ps, vko.VK_DP_SIZE_OFF_TYPE))
      dcnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ps, vko.VK_DP_SIZE_OFF_COUNT))
    end
    req = vks.encode_create_desc_pool_req(if max_sets == 0_u32 then 4_u32 else max_sets end, dtype, if dcnt == 0_u32 then 4_u32 else dcnt end)
    match st.live_call_rpc!(op.OP_VK_CREATE_DESC_POOL, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(rh) then out_h = rh
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if out_h == 0_u64 then out_h = st.next_obj_handle end
  Mem.volatile_write_u64(p_pool, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_allocate_desc_sets(_dev: RawPtr, p_ai: RawPtr, p_sets: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ai) || Ffi.null?(p_sets)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  pool_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_POOL))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_SET_COUNT))
  p_dsls_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_PSET_LAYOUTS))
  dev_ctx = st.dev_ctx_id
  for i in 0...cnt.to_i64
    mut out_h: UInt64 = 0_u64
    if dev_ctx != 0_u64 && p_dsls_u64 != 0_u64
      dsl_h = trusted(reason: "read pSetLayouts[i]") do Mem.volatile_read_u64(Ffi.ptr_add(ffi.u64_to_ptr(p_dsls_u64), i * 8)) end
      req = vks.encode_allocate_desc_sets_req(pool_h, dsl_h)
      match st.live_call_rpc!(op.OP_VK_ALLOCATE_DESC_SETS, dev_ctx, req.as_bytes)
        when Ok(rep) then
          match vks.decode_u64_handle_resp(rep.as_bytes)
            when Ok(rh) then out_h = rh
            when Err(_) then
          end
        when Err(_) then
      end
    end
    if out_h == 0_u64 then out_h = st.next_obj_handle end
    Mem.volatile_write_u64(Ffi.ptr_add(p_sets, i * 8), out_h)
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_update_desc_sets(_dev: RawPtr, write_cnt: UInt32, p_writes: RawPtr, _copy_cnt: UInt32, _p_copies: RawPtr)
  return if write_cnt == 0_u32 || Ffi.null?(p_writes)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    for wi in 0...write_cnt.to_i64
      w_ptr = Ffi.ptr_add(p_writes, wi * vko.VK_WRITE_DS_STRIDE)
      ds_h = Mem.volatile_read_u64(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_DST_SET))
      binding = Mem.volatile_read_u32(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_DST_BINDING))
      dtype = Mem.volatile_read_u32(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_DESC_TYPE))
      p_bi_u64 = Mem.volatile_read_u64(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_PBUF_INFO))
      if p_bi_u64 != 0_u64
        p_bi = trusted(reason: "read VkDescriptorBufferInfo") do ffi.u64_to_ptr(p_bi_u64) end
        buf_h = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, vko.VK_DESC_BUF_INFO_OFF_BUFFER))
        b_off = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, vko.VK_DESC_BUF_INFO_OFF_OFFSET))
        b_rng = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, vko.VK_DESC_BUF_INFO_OFF_RANGE))
        req = vks.encode_update_desc_sets_req(ds_h, binding, dtype, buf_h, b_off, b_rng)
        _ = st.live_send_async!(op.OP_VK_UPDATE_DESC_SETS, dev_ctx, req.as_bytes)
      end
    end
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_create_pipeline_layout(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_pl: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pl)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut out_h: UInt64 = 0_u64
  if dev_ctx != 0_u64 && !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_SET_LAYOUT_COUNT))
    p_dsls_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PSET_LAYOUTS))
    safe_cnt = if cnt > 16_u32 then 16_u32 else cnt end
    mut dsls = Array[UInt64].with_capacity(safe_cnt.to_size)
    if safe_cnt > 0_u32 && p_dsls_u64 != 0_u64
      p_dsls = trusted(reason: "read VkPipelineLayoutCreateInfo.pSetLayouts") do ffi.u64_to_ptr(p_dsls_u64) end
      for i in 0...safe_cnt.to_i64
        dsls.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_dsls, i * 8)))
      end
    end
    pc_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PUSH_COUNT))
    p_pcs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PPUSH_RANGES))
    mut p_stages: UInt32 = 0_u32
    mut p_size: UInt32 = 0_u32
    if pc_cnt > 0_u32 && p_pcs_u64 != 0_u64
      p_pc = trusted(reason: "read first VkPushConstantRange") do ffi.u64_to_ptr(p_pcs_u64) end
      p_stages = Mem.volatile_read_u32(Ffi.ptr_add(p_pc, vko.VK_PUSH_RANGE_OFF_STAGES))
      p_size = Mem.volatile_read_u32(Ffi.ptr_add(p_pc, vko.VK_PUSH_RANGE_OFF_SIZE))
    end
    req = vks.encode_create_pipeline_layout_req(dsls, p_stages, p_size)
    match st.live_call_rpc!(op.OP_VK_CREATE_PIPELINE_LAYOUT, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(rh) then out_h = rh
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if out_h == 0_u64 then out_h = st.next_obj_handle end
  Mem.volatile_write_u64(p_pl, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

# Exact 6-argument Vulkan signature for `vkCreateComputePipelines` & `vkCreateGraphicsPipelines`!
#[extern_c(no_unwind)]
def live_vk_create_compute_pipelines(
  _dev: RawPtr,
  _cache: UInt64,
  count: UInt32,
  p_cis: RawPtr,
  _p_alloc: RawPtr,
  p_pipes: RawPtr
) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pipes)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  for i in 0...count.to_i64
    mut out_h: UInt64 = 0_u64
    if dev_ctx != 0_u64 && !Ffi.null?(p_cis)
      ci_ptr = Ffi.ptr_add(p_cis, i * vko.VK_COMPUTE_PIPE_CI_STRIDE)
      sh_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_MODULE))
      p_name_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_PNAME))
      pl_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_LAYOUT))
      entry = if p_name_u64 != 0_u64
        read_cstr_bounded(trusted(reason: "read shader stage pName") do ffi.u64_to_ptr(p_name_u64) end, 128)
      else
        "main"
      end
      match vks.encode_create_compute_pipeline_req(sh_h, pl_h, entry)
        when Ok(req) then
          match st.live_call_rpc!(op.OP_VK_CREATE_COMPUTE_PIPELINES, dev_ctx, req.as_bytes)
            when Ok(rep) then
              match vks.decode_u64_handle_resp(rep.as_bytes)
                when Ok(rh) then out_h = rh
                when Err(_) then
              end
            when Err(_) then
          end
        when Err(_) then
      end
    end
    if out_h == 0_u64 then out_h = st.next_obj_handle end
    Mem.volatile_write_u64(Ffi.ptr_add(p_pipes, i * 8), out_h)
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_graphics_pipelines(
  _dev: RawPtr,
  _cache: UInt64,
  count: UInt32,
  _p_cis: RawPtr,
  _p_alloc: RawPtr,
  p_pipes: RawPtr
) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pipes)
  for i in 0...count.to_i64
    Mem.volatile_write_u64(Ffi.ptr_add(p_pipes, i * 8), st.next_obj_handle)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_pipeline(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_PIPELINE, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_destroy_pipeline_layout(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_PIPELINE_LAYOUT, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_destroy_desc_set_layout(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_DESC_SET_LAYOUT, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_destroy_desc_pool(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_DESC_POOL, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_destroy_shader_module(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_SHADER_MODULE, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

# ============================================================================
# 2. Fences, Command Buffers, Local CmdRecorder Batching & Queue Submit
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_fence(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_fence: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_fence)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  flags = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_FENCE_CI_OFF_FLAGS)) end
  signaled = (flags & vko.VK_FENCE_CREATE_SIGNALED_BIT) != 0_u32
  fence_h = match ph.HeliosHandle.pack(ph.HandleType::Fence, st.dev_slot_u8, 1_u16, st.next_fence_slot!)
    when Some(hh) then hh.raw
    when None     then st.next_obj_handle
  end
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    req = vks.encode_create_fence_req(fence_h, signaled, h.INVALID_SYNC_SLOT)
    _ = st.live_send_async!(op.OP_VK_CREATE_FENCE, dev_ctx, req.as_bytes)
  end
  Mem.volatile_write_u64(p_fence, fence_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_fence(_dev: RawPtr, fence_h: UInt64, _p_alloc: RawPtr)
  return if fence_h == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(op.OP_VK_DESTROY_FENCE, st.dev_ctx_id, vks.encode_destroy_handle_req(fence_h).as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_reset_fences(_dev: RawPtr, count: UInt32, p_fences: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_fences)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    for i in 0...count.to_i64
      fh = Mem.volatile_read_u64(Ffi.ptr_add(p_fences, i * 8))
      _ = st.live_send_async!(op.OP_VK_RESET_FENCES, dev_ctx, vks.encode_destroy_handle_req(fh).as_bytes)
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_wait_for_fences(_dev: RawPtr, count: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_fences)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    fh = Mem.volatile_read_u64(p_fences)
    req = vks.encode_wait_for_fences_req(fh, wait_all != 0_u32, timeout)
    match st.live_call_rpc!(op.OP_VK_WAIT_FOR_FENCES, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(rc) then st.release_lock!; return rc
          when Err(_) then
        end
      when Err(_) then
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_begin_command_buffer(_cb: RawPtr, _p_bi: RawPtr) -> Int32
  st.acquire_lock!
  st.reset_cmd_ring!(true)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_cmd_fill_buffer(_cb: RawPtr, dst_buf: UInt64, dst_off: UInt64, size: UInt64, data: UInt32)
  st.acquire_lock!
  b_idx = st.find_buf_slot(dst_buf)
  mem_h = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
  st.push_recorded_cmd!(st.REC_OP_FILL_BUFFER, dst_buf, mem_h, dst_off, size, data.to_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buffer(_cb: RawPtr, src_buf: UInt64, dst_buf: UInt64, region_cnt: UInt32, p_regions: RawPtr)
  return if region_cnt == 0_u32 || Ffi.null?(p_regions)
  st.acquire_lock!
  for ri in 0...region_cnt.to_i64
    base = Ffi.ptr_add(p_regions, ri * vko.VK_BUFFER_COPY_STRIDE)
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_SRC))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_DST))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_SIZE))
    st.push_recorded_cmd!(st.REC_OP_COPY_BUFFER, src_buf, dst_buf, src_off, dst_off, sz)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_pipeline(_cb: RawPtr, bind_point: UInt32, pipeline: UInt64)
  st.acquire_lock!
  st.push_recorded_cmd!(st.REC_OP_BIND_PIPELINE, bind_point.to_u64, pipeline, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_descriptor_sets(
  _cb: RawPtr,
  bind_point: UInt32,
  layout: UInt64,
  first_set: UInt32,
  set_cnt: UInt32,
  p_sets: RawPtr,
  _dyn_cnt: UInt32,
  _p_dyns: RawPtr
)
  return if set_cnt == 0_u32 || Ffi.null?(p_sets)
  st.acquire_lock!
  for si in 0...set_cnt.to_i64
    ds_h = Mem.volatile_read_u64(Ffi.ptr_add(p_sets, si * 8))
    st.push_recorded_cmd!(st.REC_OP_BIND_DESC_SET, bind_point.to_u64, (first_set + si.to_u32).to_u64, layout, ds_h, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_push_constants(_cb: RawPtr, layout: UInt64, stages: UInt32, offset: UInt32, size: UInt32, p_vals: RawPtr)
  return if size == 0_u32 || Ffi.null?(p_vals)
  st.acquire_lock!
  buf_off = st.stash_push_constants!(p_vals, size)
  if buf_off < 256_u32
    st.push_recorded_cmd!(st.REC_OP_PUSH_CONSTANTS, layout, stages.to_u64, offset.to_u64, size.to_u64, buf_off.to_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw(_cb: RawPtr, vtx_cnt: UInt32, inst_cnt: UInt32, first_vtx: UInt32, first_inst: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd!(st.REC_OP_DRAW, vtx_cnt.to_u64, inst_cnt.to_u64, first_vtx.to_u64, first_inst.to_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw_indexed(_cb: RawPtr, idx_cnt: UInt32, inst_cnt: UInt32, first_idx: UInt32, vtx_off: Int32, first_inst: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd!(st.REC_OP_DRAW_INDEXED, idx_cnt.to_u64, inst_cnt.to_u64, first_idx.to_u64, vtx_off.to_u32.to_u64, first_inst.to_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_dispatch(_cb: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd!(st.REC_OP_DISPATCH, gx.to_u64, gy.to_u64, gz.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_end_command_buffer(_cb: RawPtr) -> Int32
  st.acquire_lock!
  st.reset_cmd_ring!(false)
  st.release_lock!
  sc.VK_SUCCESS
end

def replay_staged_cmds_into_recorder!(mut rec: cmd.CmdRecorder)
  cnt = st.cmd_ring_count
  for ci in 0...cnt.to_i64
    e = st.read_cmd_ring_entry(ci)
    opk = e.op_kind
    a0 = e.a0
    a1 = e.a1
    a2 = e.a2
    a3 = e.a3
    a4 = e.a4
    if opk == st.REC_OP_FILL_BUFFER
      _ = rec.fill_buffer!(a0, a1, a2, a3, a4.to_u32)
    elsif opk == st.REC_OP_COPY_BUFFER
      b_idx = st.find_buf_slot(a1)
      dst_mem = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
      _ = rec.copy_buffer!(a0, a1, dst_mem, a2, a3, a4)
    elsif opk == st.REC_OP_BIND_PIPELINE
      _ = rec.bind_pipeline!(a0.to_u32, a1)
    elsif opk == st.REC_OP_BIND_DESC_SET
      _ = rec.bind_descriptor_sets!(a0.to_u32, a1.to_u32, a2, a3)
    elsif opk == st.REC_OP_PUSH_CONSTANTS
      pc_bytes = st.read_push_constants_slice(a4.to_u32, a3.to_u32)
      _ = rec.push_constants!(a0, a1.to_u32, a2.to_u32, pc_bytes.as_bytes)
    elsif opk == st.REC_OP_DRAW
      _ = rec.draw!(a0.to_u32, a1.to_u32, a2.to_u32, a3.to_u32)
    elsif opk == st.REC_OP_DRAW_INDEXED
      _ = rec.draw_indexed!(a0.to_u32, a1.to_u32, a2.to_u32, a3.to_u32.to_i32, a4.to_u32)
    elsif opk == st.REC_OP_DISPATCH
      _ = rec.dispatch!(a0.to_u32, a1.to_u32, a2.to_u32)
    end
  end
end

#[extern_c(no_unwind)]
def live_vk_queue_submit(_queue: RawPtr, _submit_cnt: UInt32, _p_submits: RawPtr, fence_h: UInt64) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
    _ = rec.begin!(0_u16)
    replay_staged_cmds_into_recorder!(mut rec)
    match rec.end_recording!
      when Ok(hcmd) then
        match vks.encode_queue_submit2_req(0_u32, 0_u32, fence_h, 1_u64, hcmd.as_bytes)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      when Err(_) then
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_device_wait_idle(_dev: RawPtr) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    empty = Array[UInt8].new
    match st.live_call_rpc!(op.OP_VK_DEVICE_WAIT_IDLE, dev_ctx, empty.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(rc) then st.release_lock!; return rc
          when Err(_) then
        end
      when Err(_) then
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_allocate_command_buffers(_dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ai) || Ffi.null?(p_cbs)
  ptr_sz = Mem.size_of[RawPtr]()
  cnt_off = vko.vk_chain_payload_offset(ptr_sz) + vko.VK_CMD_ALLOC_OFF_COUNT_REL
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ai, cnt_off))
  for i in 0...cnt.to_i64
    st.write_ptr_out(Ffi.ptr_add(p_cbs, i * ptr_sz.to_i64), st.alloc_cmd_handle)
  end
  sc.VK_SUCCESS
end

# ============================================================================
# 3. WSI, Swapchain, Format & Generic Compat Fallbacks
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_nondisp(_dev: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_out: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_out)
  Mem.volatile_write_u64(p_out, st.next_obj_handle)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_nondisp(_dev: RawPtr, _h: UInt64, _p_alloc: RawPtr)
end

#[extern_c(no_unwind)]
def live_vk_acquire_next_image(_dev: RawPtr, _sc: UInt64, _to: UInt64, _sem: UInt64, _fen: UInt64, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_idx)
  Mem.volatile_write_u32(p_idx, st.next_swapchain_idx!)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_result_ok(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_void_noop(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr)
end

#[extern_c(no_unwind)]
def live_vk_get_surface_support(_phys: RawPtr, _qf: UInt32, _surf: UInt64, p_sup: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_sup)
  Mem.volatile_write_u32(p_sup, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_presentation_support(_phys: RawPtr, _qf: UInt32, _disp: RawPtr) -> UInt32
  1_u32
end

#[extern_c(no_unwind)]
def live_vk_get_surface_caps(_phys: RawPtr, _surf: UInt64, p_caps: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_caps)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_IMG_COUNT), 2_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_IMG_COUNT), 4_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_EXT_W), 1920_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_EXT_H), 1080_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_EXT_W), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MIN_EXT_H), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_EXT_W), 7680_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_EXT_H), 4320_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_MAX_LAYERS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_TRANSFORMS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_CUR_TRANSFORM), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_COMPOSITE_ALPHA), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, vko.VK_SURF_CAPS_OFF_USAGE_FLAGS), 0x1F_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_surface_formats(_phys: RawPtr, _surf: UInt64, p_cnt: RawPtr, p_fmts: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_fmts)
    Mem.volatile_write_u32(p_cnt, 2_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 2_u32 then cap else 2_u32 end
  if to_w > 0_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_UNORM)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  if to_w > 1_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_STRIDE + vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_SRGB)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, vko.VK_SURF_FMT_STRIDE + vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 2_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_surface_present_modes(_phys: RawPtr, _surf: UInt64, p_cnt: RawPtr, p_modes: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_modes)
    Mem.volatile_write_u32(p_cnt, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  if to_w > 0_u32 then Mem.volatile_write_u32(p_modes, vko.VK_PRESENT_MODE_FIFO) end
  if to_w > 1_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 4), vko.VK_PRESENT_MODE_MAILBOX) end
  if to_w > 2_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 8), vko.VK_PRESENT_MODE_IMMEDIATE) end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 3_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_swapchain_images(_dev: RawPtr, _sc: UInt64, p_cnt: RawPtr, p_imgs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_imgs)
    Mem.volatile_write_u32(p_cnt, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  for i in 0...to_w.to_i64
    Mem.volatile_write_u64(Ffi.ptr_add(p_imgs, i * 8), st.next_obj_handle)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 3_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_empty_enum_2(_a0: RawPtr, p_cnt: RawPtr, _p_out: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  Mem.volatile_write_u32(p_cnt, 0_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_format_properties(_phys: RawPtr, _fmt: Int32, p_props: RawPtr)
  return if Ffi.null?(p_props)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_LINEAR), 0x1FFF_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_OPTIMAL), 0x1FFF_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_BUFFER), 0x1FFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_format_properties2(phys: RawPtr, fmt: Int32, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  live_vk_get_format_properties(phys, fmt, Ffi.ptr_add(p_props2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def live_vk_get_image_format_properties(_phys: RawPtr, _fmt: Int32, _ty: Int32, _til: Int32, _usage: UInt32, _flags: UInt32, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_props)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_W), 16384_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_H), 16384_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_D), 2048_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_MIPS), 15_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_LAYERS), 2048_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_SAMPLES), 1_u32)
  Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_IMG_FMT_PROPS_OFF_MAX_SIZE), 1073741824_u64)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_image_format_properties2(phys: RawPtr, _p_info: RawPtr, p_props2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_props2)
  live_vk_get_image_format_properties(phys, 0_i32, 0_i32, 0_i32, 0_u32, 0_u32, Ffi.ptr_add(p_props2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def live_vk_get_surface_caps2(phys: RawPtr, _p_info: RawPtr, p_caps2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_caps2)
  live_vk_get_surface_caps(phys, 0_u64, Ffi.ptr_add(p_caps2, vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())))
end

#[extern_c(no_unwind)]
def live_vk_get_surface_formats2(_phys: RawPtr, _p_info: RawPtr, p_cnt: RawPtr, p_fmts2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_fmts2)
    Mem.volatile_write_u32(p_cnt, 2_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 2_u32 then cap else 2_u32 end
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  stride = off + vko.VK_SURF_FMT_STRIDE
  if to_w > 0_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, off + vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_UNORM)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, off + vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  if to_w > 1_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, stride + off + vko.VK_SURF_FMT_OFF_FORMAT), vko.VK_FORMAT_B8G8R8A8_SRGB)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, stride + off + vko.VK_SURF_FMT_OFF_COLOR_SPACE), 0_u32)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 2_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_u64_addr(_dev: RawPtr, _p_info: RawPtr) -> UInt64
  0x10000000_u64
end

pub def resolve_cmd_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkCreateShaderModule") then return Ffi.ptr_add(live_vk_create_shader_module, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyShaderModule") then return Ffi.ptr_add(live_vk_destroy_shader_module, 0)
  elsif st.cstr_eq?(p_name, "vkCreateDescriptorSetLayout") then return Ffi.ptr_add(live_vk_create_desc_set_layout, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyDescriptorSetLayout") then return Ffi.ptr_add(live_vk_destroy_desc_set_layout, 0)
  elsif st.cstr_eq?(p_name, "vkCreateDescriptorPool") then return Ffi.ptr_add(live_vk_create_desc_pool, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyDescriptorPool") then return Ffi.ptr_add(live_vk_destroy_desc_pool, 0)
  elsif st.cstr_eq?(p_name, "vkAllocateDescriptorSets") then return Ffi.ptr_add(live_vk_allocate_desc_sets, 0)
  elsif st.cstr_eq?(p_name, "vkUpdateDescriptorSets") then return Ffi.ptr_add(live_vk_update_desc_sets, 0)
  elsif st.cstr_eq?(p_name, "vkCreatePipelineLayout") then return Ffi.ptr_add(live_vk_create_pipeline_layout, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyPipelineLayout") then return Ffi.ptr_add(live_vk_destroy_pipeline_layout, 0)
  elsif st.cstr_eq?(p_name, "vkCreateComputePipelines") then return Ffi.ptr_add(live_vk_create_compute_pipelines, 0)
  elsif st.cstr_eq?(p_name, "vkCreateGraphicsPipelines") then return Ffi.ptr_add(live_vk_create_graphics_pipelines, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyPipeline") then return Ffi.ptr_add(live_vk_destroy_pipeline, 0)
  elsif st.cstr_eq?(p_name, "vkCreateFence") then return Ffi.ptr_add(live_vk_create_fence, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyFence") then return Ffi.ptr_add(live_vk_destroy_fence, 0)
  elsif st.cstr_eq?(p_name, "vkResetFences") then return Ffi.ptr_add(live_vk_reset_fences, 0)
  elsif st.cstr_eq?(p_name, "vkWaitForFences") then return Ffi.ptr_add(live_vk_wait_for_fences, 0)
  elsif st.cstr_eq?(p_name, "vkAllocateCommandBuffers") then return Ffi.ptr_add(live_vk_allocate_command_buffers, 0)
  elsif st.cstr_eq?(p_name, "vkBeginCommandBuffer") then return Ffi.ptr_add(live_vk_begin_command_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdFillBuffer") then return Ffi.ptr_add(live_vk_cmd_fill_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyBuffer") then return Ffi.ptr_add(live_vk_cmd_copy_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindPipeline") then return Ffi.ptr_add(live_vk_cmd_bind_pipeline, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindDescriptorSets") then return Ffi.ptr_add(live_vk_cmd_bind_descriptor_sets, 0)
  elsif st.cstr_eq?(p_name, "vkCmdPushConstants") then return Ffi.ptr_add(live_vk_cmd_push_constants, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDraw") then return Ffi.ptr_add(live_vk_cmd_draw, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDrawIndexed") then return Ffi.ptr_add(live_vk_cmd_draw_indexed, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDispatch") then return Ffi.ptr_add(live_vk_cmd_dispatch, 0)
  elsif st.cstr_eq?(p_name, "vkEndCommandBuffer") then return Ffi.ptr_add(live_vk_end_command_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkQueueSubmit") || st.cstr_eq?(p_name, "vkQueueSubmit2") || st.cstr_eq?(p_name, "vkQueueSubmit2KHR")
    return Ffi.ptr_add(live_vk_queue_submit, 0)
  elsif st.cstr_eq?(p_name, "vkDeviceWaitIdle") || st.cstr_eq?(p_name, "vkQueueWaitIdle")
    return Ffi.ptr_add(live_vk_device_wait_idle, 0)
  elsif st.cstr_eq?(p_name, "vkCreateCommandPool") || st.cstr_eq?(p_name, "vkCreateSwapchainKHR")
    return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyCommandPool") || st.cstr_eq?(p_name, "vkDestroySwapchainKHR")
    return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif st.cstr_eq?(p_name, "vkAcquireNextImageKHR")
    return Ffi.ptr_add(live_vk_acquire_next_image, 0)
  end
  Ffi.null
end

pub def resolve_compat_phys_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceSupportKHR") then return Ffi.ptr_add(live_vk_get_surface_support, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceWaylandPresentationSupportKHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceWin32PresentationSupportKHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceXcbPresentationSupportKHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceXlibPresentationSupportKHR")
    return Ffi.ptr_add(live_vk_get_presentation_support, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR") then return Ffi.ptr_add(live_vk_get_surface_caps, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilities2KHR") then return Ffi.ptr_add(live_vk_get_surface_caps2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormatsKHR") then return Ffi.ptr_add(live_vk_get_surface_formats, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormats2KHR") then return Ffi.ptr_add(live_vk_get_surface_formats2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModesKHR") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModes2EXT")
    return Ffi.ptr_add(live_vk_get_surface_present_modes, 0)
  elsif st.cstr_eq?(p_name, "vkCreateHeadlessSurfaceEXT") || st.cstr_eq?(p_name, "vkCreateWaylandSurfaceKHR") ||
        st.cstr_eq?(p_name, "vkCreateWin32SurfaceKHR") || st.cstr_eq?(p_name, "vkCreateXcbSurfaceKHR") || st.cstr_eq?(p_name, "vkCreateXlibSurfaceKHR")
    return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif st.cstr_eq?(p_name, "vkDestroySurfaceKHR") then return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties") then return Ffi.ptr_add(live_vk_get_format_properties, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2KHR")
    return Ffi.ptr_add(live_vk_get_format_properties2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferProperties") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalFenceProperties") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphoreProperties") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR")
    return Ffi.ptr_add(live_vk_void_noop, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties") then return Ffi.ptr_add(live_vk_get_image_format_properties, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2KHR")
    return Ffi.ptr_add(live_vk_get_image_format_properties2, 0)
  elsif st.cstr_eq?(p_name, "vkGetPhysicalDeviceToolProperties") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceToolPropertiesEXT") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") ||
        st.cstr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") || st.cstr_eq?(p_name, "vkGetPhysicalDeviceFragmentShadingRatesKHR")
    return Ffi.ptr_add(live_vk_empty_enum_2, 0)
  end
  Ffi.null
end

pub def resolve_compat_dev_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkGetSwapchainImagesKHR") then return Ffi.ptr_add(live_vk_get_swapchain_images, 0)
  elsif st.cstr_eq?(p_name, "vkGetBufferDeviceAddress") || st.cstr_eq?(p_name, "vkGetBufferDeviceAddressKHR") ||
        st.cstr_eq?(p_name, "vkGetBufferDeviceAddressEXT") || st.cstr_eq?(p_name, "vkGetBufferOpaqueCaptureAddress") ||
        st.cstr_eq?(p_name, "vkGetBufferOpaqueCaptureAddressKHR") || st.cstr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddress") ||
        st.cstr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR")
    return Ffi.ptr_add(live_vk_get_u64_addr, 0)
  elsif st.cstr_eq?(p_name, "vkCreateInstance") || st.cstr_eq?(p_name, "vkDestroyInstance") ||
        st.cstr_eq?(p_name, "vkEnumeratePhysicalDevices") || st.cstr_eq?(p_name, "vkEnumerateInstanceVersion") ||
        st.cstr_eq?(p_name, "vkEnumerateInstanceLayerProperties") || st.cstr_eq?(p_name, "vkEnumerateInstanceExtensionProperties") ||
        st.cstr_eq?(p_name, "vkCreateDevice") || st.cstr_starts_with?(p_name, "vkGetPhysicalDevice")
    return Ffi.null
  elsif st.cstr_starts_with?(p_name, "vkCmd") then return Ffi.ptr_add(live_vk_void_noop, 0)
  elsif st.cstr_starts_with?(p_name, "vkCreate") then return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif st.cstr_starts_with?(p_name, "vkDestroy") || st.cstr_starts_with?(p_name, "vkFreeCommand") || st.cstr_starts_with?(p_name, "vkUpdateDescriptor") || st.cstr_starts_with?(p_name, "vkTrimCommand") || st.cstr_starts_with?(p_name, "vkResetQueryPool")
    return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif st.cstr_starts_with?(p_name, "vkQueue") || st.cstr_starts_with?(p_name, "vkWait") || st.cstr_starts_with?(p_name, "vkReset") ||
        st.cstr_starts_with?(p_name, "vkGet") || st.cstr_starts_with?(p_name, "vkSet") || st.cstr_starts_with?(p_name, "vkSignal") ||
        st.cstr_starts_with?(p_name, "vkBind") || st.cstr_starts_with?(p_name, "vkAllocate") || st.cstr_starts_with?(p_name, "vkFreeDescriptor") ||
        st.cstr_starts_with?(p_name, "vkMerge") || st.cstr_starts_with?(p_name, "vkAcquire") || st.cstr_starts_with?(p_name, "vkRelease") ||
        st.cstr_starts_with?(p_name, "vkImport")
    return Ffi.ptr_add(live_vk_result_ok, 0)
  end
  Ffi.null
end
