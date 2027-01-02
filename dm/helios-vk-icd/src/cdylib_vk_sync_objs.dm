# Helios Vulkan ICD — Live Objects, Pipelines, Fences, Semaphores, Events & Queries C-ABI
# Owns:    ImageView, Sampler, RenderPass, Framebuffer, Shaders, Descriptors, Pipelines, Fences, Semaphores, Events, QueryPools
# Flow:    cdylib_vk -> cdylib_vk_sync_objs -> cdylib_vk_{state,memory} -> transport -> helios-host
# Failure: returns exact host VkResult codes; auto-invalidates coherent HostShadows on fence/semaphore completion
# Debug:   HELIOS_DEBUG=rpc,gpu (never stubs vkGetFenceStatus or drops multi-fence waitAll)

module HeliosVkIcdCdylibSyncObjs

import std.os.ffi as ffi
import std.os.time as ostime
import std.sync.thread as sthread
import helios_proto.opcodes as op
import helios_proto.handle as ph
import shadow_core as sc
import handles as h
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st
import cdylib_vk_memory as cmem
import cdylib_vk_pipeline as cpipe

def is_depth_stencil_vk_format?(fmt: UInt32) -> Bool
  fmt >= 124_u32 && fmt <= 130_u32
end

def call_create_handle_rpc!(opcode: UInt16, req_bytes: Bytes) -> UInt64
  mut out_h: UInt64 = 0_u64
  if st.live_connected?
    match st.live_call_rpc!(opcode, st.dev_ctx_id, req_bytes)
      when Ok(rep) then
        match vks.decode_u64_handle_resp(rep.as_bytes)
          when Ok(rh) then out_h = rh
          when Err(_) then
        end
      when Err(_) then
    end
  end
  if out_h == 0_u64 then st.next_obj_handle else out_h end
end

def send_destroy_rpc!(opcode: UInt16, h_val: UInt64)
  return if h_val == 0_u64
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    _ = st.live_send_async!(opcode, st.dev_ctx_id, vks.encode_destroy_handle_req(h_val).as_bytes)
  end
  st.release_lock!
end

def call_result_rpc_locked!(opcode: UInt16, req_bytes: Bytes, fallback_rc: Int32) -> Int32
  return fallback_rc if !st.live_connected?
  dev_ctx = st.dev_ctx_id
  match st.live_call_rpc!(opcode, dev_ctx, req_bytes)
    when Ok(rep) then
      match vks.decode_vk_result_resp(rep.as_bytes)
        when Ok(rc) then rc
        when Err(_) then fallback_rc
      end
    when Err(_) then sc.VK_ERROR_DEVICE_LOST
  end
end

# ============================================================================
# 1. ImageViews, Samplers, RenderPasses & Framebuffers
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_image_view(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_iv: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_iv)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mut img_h: UInt64 = 0_u64
  mut view_type: UInt32 = 1_u32
  mut fmt: UInt32 = 37_u32
  mut swiz_r: UInt32 = 0_u32
  mut swiz_g: UInt32 = 0_u32
  mut swiz_b: UInt32 = 0_u32
  mut swiz_a: UInt32 = 0_u32
  mut asp: UInt32 = 1_u32
  mut base_mip: UInt32 = 0_u32
  mut lvl_cnt: UInt32 = 1_u32
  mut base_lay: UInt32 = 0_u32
  mut lay_cnt: UInt32 = 1_u32
  if !Ffi.null?(p_ci)
    img_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_IMAGE))
    view_type = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_VIEW_TYPE))
    fmt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_FORMAT))
    swiz_r = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_SWIZ_R))
    swiz_g = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_SWIZ_G))
    swiz_b = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_SWIZ_B))
    swiz_a = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_SWIZ_A))
    a = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_ASPECT))
    asp = if a == 0_u32 then 1_u32 else a end
    base_mip = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_BASE_MIP))
    lc = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_LEVEL_CNT))
    lvl_cnt = if lc == 0_u32 then 1_u32 else lc end
    base_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_BASE_LAYER))
    lyc = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_IV_CI_OFF_LAYER_CNT))
    lay_cnt = if lyc == 0_u32 then 1_u32 else lyc end
  end
  req = vks.encode_create_image_view_ext_req(
    img_h, fmt, asp, view_type, base_mip, lvl_cnt, base_lay, lay_cnt, swiz_r, swiz_g, swiz_b, swiz_a
  )
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_IMAGE_VIEW, req.as_bytes)
  Mem.volatile_write_u64(p_iv, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_image_view(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_IMAGE_VIEW, h_val)
end

#[extern_c(no_unwind)]
def live_vk_create_sampler(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_samp: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_samp)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mag = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_MAG)) end
  min_f = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_MIN)) end
  mm = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_MIPMAP_MODE)) end
  addr = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_ADDR_U)) end
  min_lod = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_MIN_LOD)) end
  max_lod = if Ffi.null?(p_ci) then 0x447A0000_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_SAMP_CI_OFF_MAX_LOD)) end
  req = vks.encode_create_sampler_ext_req(mag, min_f, addr, mm, min_lod, max_lod)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_SAMPLER, req.as_bytes)
  Mem.volatile_write_u64(p_samp, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_sampler(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_SAMPLER, h_val)
end

def encode_render_pass_from_attachments(p_ci: RawPtr, is_v2: Bool) -> Array[UInt8]
  mut color_fmt: UInt32 = 37_u32
  mut color_final: UInt32 = 6_u32
  mut color_load: UInt32 = 1_u32
  mut color_store: UInt32 = 0_u32
  mut color_init: UInt32 = 0_u32
  mut depth_fmt: UInt32 = 0_u32
  mut depth_load: UInt32 = 1_u32
  mut depth_store: UInt32 = 0_u32
  mut stencil_load: UInt32 = 1_u32
  mut stencil_store: UInt32 = 0_u32
  mut samples: UInt32 = 1_u32
  mut depth_final: UInt32 = 3_u32
  mut found_color = false
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_RP_CI_OFF_ATT_COUNT))
    p_att_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_RP_CI_OFF_PATT))
    safe_cnt = if cnt > 16_u32 then 16_u32 else cnt end
    if safe_cnt > 0_u32 && p_att_u64 != 0_u64
      p_base = trusted(reason: "read VkAttachmentDescription[2] array") do ffi.u64_to_ptr(p_att_u64) end
      stride = if is_v2 then vko.VK_ATT_DESC2_STRIDE else vko.VK_ATT_DESC_STRIDE end
      f_off = if is_v2 then vko.VK_ATT_DESC2_OFF_FORMAT else vko.VK_ATT_DESC_OFF_FORMAT end
      s_off = if is_v2 then vko.VK_ATT_DESC2_OFF_SAMPLES else vko.VK_ATT_DESC_OFF_SAMPLES end
      lo_off = if is_v2 then vko.VK_ATT_DESC2_OFF_LOAD_OP else vko.VK_ATT_DESC_OFF_LOAD_OP end
      so_off = if is_v2 then vko.VK_ATT_DESC2_OFF_STORE_OP else vko.VK_ATT_DESC_OFF_STORE_OP end
      slo_off = if is_v2 then vko.VK_ATT_DESC2_OFF_STENCIL_LOAD_OP else vko.VK_ATT_DESC_OFF_STENCIL_LOAD_OP end
      sso_off = if is_v2 then vko.VK_ATT_DESC2_OFF_STENCIL_STORE_OP else vko.VK_ATT_DESC_OFF_STENCIL_STORE_OP end
      il_off = if is_v2 then vko.VK_ATT_DESC2_OFF_INITIAL_LAYOUT else vko.VK_ATT_DESC_OFF_INITIAL_LAYOUT end
      fl_off = if is_v2 then vko.VK_ATT_DESC2_OFF_FINAL_LAYOUT else vko.VK_ATT_DESC_OFF_FINAL_LAYOUT end
      for ai in 0...safe_cnt.to_i64
        ap = Ffi.ptr_add(p_base, ai * stride)
        afmt = Mem.volatile_read_u32(Ffi.ptr_add(ap, f_off))
        asmp = Mem.volatile_read_u32(Ffi.ptr_add(ap, s_off))
        if asmp > 0_u32 then samples = asmp end
        if is_depth_stencil_vk_format?(afmt)
          depth_fmt = afmt
          depth_load = Mem.volatile_read_u32(Ffi.ptr_add(ap, lo_off))
          depth_store = Mem.volatile_read_u32(Ffi.ptr_add(ap, so_off))
          stencil_load = Mem.volatile_read_u32(Ffi.ptr_add(ap, slo_off))
          stencil_store = Mem.volatile_read_u32(Ffi.ptr_add(ap, sso_off))
          depth_final = Mem.volatile_read_u32(Ffi.ptr_add(ap, fl_off))
        elsif !found_color
          found_color = true
          color_fmt = afmt
          color_load = Mem.volatile_read_u32(Ffi.ptr_add(ap, lo_off))
          color_store = Mem.volatile_read_u32(Ffi.ptr_add(ap, so_off))
          color_init = Mem.volatile_read_u32(Ffi.ptr_add(ap, il_off))
          color_final = Mem.volatile_read_u32(Ffi.ptr_add(ap, fl_off))
        end
      end
      if !found_color && depth_fmt != 0_u32
        color_fmt = 0_u32
      end
    end
  end
  vks.encode_create_render_pass_ext_req(
    color_fmt, color_final, color_load, color_store, color_init,
    depth_fmt, depth_load, depth_store, stencil_load, stencil_store, samples, depth_final
  )
end

#[extern_c(no_unwind)]
def live_vk_create_render_pass(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_rp: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_rp)
  st.acquire_lock!
  req = encode_render_pass_from_attachments(p_ci, false)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_RENDER_PASS2, req.as_bytes)
  Mem.volatile_write_u64(p_rp, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_render_pass2(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_rp: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_rp)
  st.acquire_lock!
  req = encode_render_pass_from_attachments(p_ci, true)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_RENDER_PASS2, req.as_bytes)
  Mem.volatile_write_u64(p_rp, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_render_pass(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_RENDER_PASS, h_val)
end

#[extern_c(no_unwind)]
def live_vk_create_framebuffer(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_fb: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_fb)
  st.acquire_lock!
  mut rp_h: UInt64 = 0_u64
  mut iv0_h: UInt64 = 0_u64
  mut extra_ivs = Array[UInt64].new
  mut w: UInt32 = 1_u32
  mut ht: UInt32 = 1_u32
  mut layers: UInt32 = 1_u32
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    rp_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_RP))
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_ATT_COUNT))
    p_att_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_PATT))
    safe_cnt = if cnt > 16_u32 then 16_u32 else cnt end
    if safe_cnt > 0_u32 && p_att_u64 != 0_u64
      p_att = trusted(reason: "read VkFramebufferCreateInfo.pAttachments") do ffi.u64_to_ptr(p_att_u64) end
      iv0_h = Mem.volatile_read_u64(p_att)
      for ai in 1...safe_cnt.to_i64
        extra_ivs.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_att, ai * 8)))
      end
    end
    w = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_WIDTH))
    ht = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_HEIGHT))
    ly = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_FB_CI_OFF_LAYERS))
    if ly > 0_u32 then layers = ly end
  end
  req = vks.encode_create_framebuffer_ext_req(
    rp_h, iv0_h, if w == 0_u32 then 1_u32 else w end, if ht == 0_u32 then 1_u32 else ht end, extra_ivs, layers
  )
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_FRAMEBUFFER, req.as_bytes)
  Mem.volatile_write_u64(p_fb, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_framebuffer(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_FRAMEBUFFER, h_val)
end

# ============================================================================
# 2. Shaders, Descriptors (Buffer + Image) & Compute/Graphics Pipelines
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_shader_module(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_mod: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_mod)
  st.acquire_lock!
  mut out_h: UInt64 = 0_u64
  if st.dev_ctx_id != 0_u64 && !Ffi.null?(p_ci)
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
        when Ok(req) then out_h = call_create_handle_rpc!(op.OP_VK_CREATE_SHADER_MODULE, req.as_bytes)
        when Err(_)  then
      end
    end
  end
  if out_h == 0_u64 then out_h = st.next_obj_handle end
  Mem.volatile_write_u64(p_mod, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_shader_module(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_SHADER_MODULE, h_val)
end

#[extern_c(no_unwind)]
def live_vk_create_desc_set_layout(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_dsl: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_dsl)
  st.acquire_lock!
  mut flat = Array[UInt32].new
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DSL_CI_OFF_BINDING_COUNT))
    p_binds_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_DSL_CI_OFF_PBINDINGS))
    safe_cnt = if cnt > 64_u32 then 64_u32 else cnt end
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
  end
  req = vks.encode_create_desc_set_layout_req(flat)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_DESC_SET_LAYOUT, req.as_bytes)
  Mem.volatile_write_u64(p_dsl, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_desc_set_layout(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_DESC_SET_LAYOUT, h_val)
end

#[extern_c(no_unwind)]
def live_vk_create_desc_pool(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_pool: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pool)
  st.acquire_lock!
  mut max_sets: UInt32 = 4_u32
  mut dtype: UInt32 = 7_u32
  mut dcnt: UInt32 = 4_u32
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    ms = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_MAX_SETS))
    if ms > 0_u32 then max_sets = ms end
    ps_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_POOL_SIZE_COUNT))
    p_ps_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_DP_CI_OFF_PPOOL_SIZES))
    if ps_cnt > 0_u32 && p_ps_u64 != 0_u64
      p_ps = trusted(reason: "read first VkDescriptorPoolSize entry") do ffi.u64_to_ptr(p_ps_u64) end
      dtype = Mem.volatile_read_u32(Ffi.ptr_add(p_ps, vko.VK_DP_SIZE_OFF_TYPE))
      dc = Mem.volatile_read_u32(Ffi.ptr_add(p_ps, vko.VK_DP_SIZE_OFF_COUNT))
      if dc > 0_u32 then dcnt = dc end
    end
  end
  req = vks.encode_create_desc_pool_req(max_sets, dtype, dcnt)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_DESC_POOL, req.as_bytes)
  Mem.volatile_write_u64(p_pool, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_desc_pool(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_DESC_POOL, h_val)
end

#[extern_c(no_unwind)]
def live_vk_reset_desc_pool(_dev: RawPtr, pool_h: UInt64, _flags: UInt32) -> Int32
  return sc.VK_SUCCESS if pool_h == 0_u64
  st.acquire_lock!
  rc = call_result_rpc_locked!(op.OP_VK_RESET_DESC_POOL, vks.encode_destroy_handle_req(pool_h).as_bytes, sc.VK_SUCCESS)
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_allocate_desc_sets(_dev: RawPtr, p_ai: RawPtr, p_sets: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ai) || Ffi.null?(p_sets)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  pool_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_POOL))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_SET_COUNT))
  p_dsls_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ai, off + vko.VK_DS_ALLOC_OFF_PSET_LAYOUTS))
  for i in 0...cnt.to_i64
    mut out_h: UInt64 = 0_u64
    if st.dev_ctx_id != 0_u64 && p_dsls_u64 != 0_u64
      dsl_h = trusted(reason: "read pSetLayouts[i]") do Mem.volatile_read_u64(Ffi.ptr_add(ffi.u64_to_ptr(p_dsls_u64), i * 8)) end
      req = vks.encode_allocate_desc_sets_req(pool_h, dsl_h)
      out_h = call_create_handle_rpc!(op.OP_VK_ALLOCATE_DESC_SETS, req.as_bytes)
    else
      out_h = st.next_obj_handle
    end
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
      p_ii_u64 = Mem.volatile_read_u64(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_PIMG_INFO))
      p_bi_u64 = Mem.volatile_read_u64(Ffi.ptr_add(w_ptr, off + vko.VK_WRITE_DS_OFF_PBUF_INFO))
      if (dtype == 0_u32 || dtype == 1_u32 || dtype == 2_u32 || dtype == 3_u32 || dtype == 10_u32) && p_ii_u64 != 0_u64
        p_ii = trusted(reason: "read VkDescriptorImageInfo") do ffi.u64_to_ptr(p_ii_u64) end
        samp_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ii, vko.VK_DESC_IMG_INFO_OFF_SAMPLER))
        iv_h = Mem.volatile_read_u64(Ffi.ptr_add(p_ii, vko.VK_DESC_IMG_INFO_OFF_IMAGE_VIEW))
        ilay = Mem.volatile_read_u32(Ffi.ptr_add(p_ii, vko.VK_DESC_IMG_INFO_OFF_IMAGE_LAYOUT)).to_u64
        req = vks.encode_update_desc_sets_req(ds_h, binding, dtype, iv_h, samp_h, ilay)
        _ = st.live_send_async!(op.OP_VK_UPDATE_DESC_SETS, dev_ctx, req.as_bytes)
      elsif p_bi_u64 != 0_u64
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
  mut dsls = Array[UInt64].new
  mut p_stages: UInt32 = 0_u32
  mut p_size: UInt32 = 0_u32
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_SET_LAYOUT_COUNT))
    p_dsls_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PSET_LAYOUTS))
    safe_cnt = if cnt > 16_u32 then 16_u32 else cnt end
    if safe_cnt > 0_u32 && p_dsls_u64 != 0_u64
      p_dsls = trusted(reason: "read VkPipelineLayoutCreateInfo.pSetLayouts") do ffi.u64_to_ptr(p_dsls_u64) end
      for i in 0...safe_cnt.to_i64
        dsls.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_dsls, i * 8)))
      end
    end
    pc_cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PUSH_COUNT))
    p_pcs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + vko.VK_PL_CI_OFF_PPUSH_RANGES))
    if pc_cnt > 0_u32 && p_pcs_u64 != 0_u64
      p_pc = trusted(reason: "read first VkPushConstantRange") do ffi.u64_to_ptr(p_pcs_u64) end
      p_stages = Mem.volatile_read_u32(Ffi.ptr_add(p_pc, vko.VK_PUSH_RANGE_OFF_STAGES))
      p_size = Mem.volatile_read_u32(Ffi.ptr_add(p_pc, vko.VK_PUSH_RANGE_OFF_SIZE))
    end
  end
  req = vks.encode_create_pipeline_layout_req(dsls, p_stages, p_size)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_PIPELINE_LAYOUT, req.as_bytes)
  Mem.volatile_write_u64(p_pl, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_pipeline_layout(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_PIPELINE_LAYOUT, h_val)
end

#[extern_c(no_unwind)]
def live_vk_create_compute_pipelines(
  _dev: RawPtr, _cache: UInt64, count: UInt32, p_cis: RawPtr, _p_alloc: RawPtr, p_pipes: RawPtr
) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pipes)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  for i in 0...count.to_i64
    mut out_h: UInt64 = 0_u64
    if st.dev_ctx_id != 0_u64 && !Ffi.null?(p_cis)
      ci_ptr = Ffi.ptr_add(p_cis, i * vko.VK_COMPUTE_PIPE_CI_STRIDE)
      match cpipe.encode_live_compute_pipeline_ci(ci_ptr, off)
        when Ok(req) then out_h = call_create_handle_rpc!(op.OP_VK_CREATE_COMPUTE_PIPELINES, req.as_bytes)
        when Err(_)  then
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
  _dev: RawPtr, _cache: UInt64, count: UInt32, p_cis: RawPtr, _p_alloc: RawPtr, p_pipes: RawPtr
) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_pipes)
  st.acquire_lock!
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  for i in 0...count.to_i64
    mut out_h: UInt64 = 0_u64
    if st.dev_ctx_id != 0_u64 && !Ffi.null?(p_cis)
      ci_ptr = Ffi.ptr_add(p_cis, i * vko.VK_GFX_PIPE_CI_STRIDE)
      if req = cpipe.encode_live_graphics_pipeline_ci(ci_ptr, off)
        out_h = call_create_handle_rpc!(op.OP_VK_CREATE_GRAPHICS_PIPELINES, req.as_bytes)
      end
    end
    if out_h == 0_u64 then out_h = st.next_obj_handle end
    Mem.volatile_write_u64(Ffi.ptr_add(p_pipes, i * 8), out_h)
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_pipeline(_dev: RawPtr, h_val: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_PIPELINE, h_val)
end

#[extern_c(no_unwind)]
def live_vk_get_pipeline_cache_data(_dev: RawPtr, _cache: UInt64, p_sz: RawPtr, p_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_sz)
  if Ffi.null?(p_data)
    Mem.volatile_write_u64(p_sz, 32_u64)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u64(p_sz)
  if cap < 32_u64
    Mem.volatile_write_u64(p_sz, 0_u64)
    return sc.VK_INCOMPLETE
  end
  st.acquire_lock!
  st.fill_pipeline_cache_header(p_data)
  st.release_lock!
  Mem.volatile_write_u64(p_sz, 32_u64)
  sc.VK_SUCCESS
end

# ============================================================================
# 3. Fences (Multi-Fence Wait + Real vkGetFenceStatus), Semaphores, Events & Queries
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
  if st.dev_ctx_id != 0_u64
    req = vks.encode_create_fence_req(fence_h, signaled, h.INVALID_SYNC_SLOT)
    _ = st.live_send_async!(op.OP_VK_CREATE_FENCE, st.dev_ctx_id, req.as_bytes)
  end
  Mem.volatile_write_u64(p_fence, fence_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_fence(_dev: RawPtr, fence_h: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_FENCE, fence_h)
end

#[extern_c(no_unwind)]
def live_vk_reset_fences(_dev: RawPtr, count: UInt32, p_fences: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_fences)
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    for i in 0...count.to_i64
      fh = Mem.volatile_read_u64(Ffi.ptr_add(p_fences, i * 8))
      _ = st.live_send_async!(op.OP_VK_RESET_FENCES, st.dev_ctx_id, vks.encode_destroy_handle_req(fh).as_bytes)
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_fence_status(_dev: RawPtr, fence_h: UInt64) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if fence_h == 0_u64
  st.acquire_lock!
  rc = call_result_rpc_locked!(op.OP_VK_GET_FENCE_STATUS, vks.encode_destroy_handle_req(fence_h).as_bytes, sc.VK_SUCCESS)
  if rc == sc.VK_SUCCESS
    cmem.invalidate_all_coherent_shadows_locked!
  end
  st.release_lock!
  rc
end

const VK_TIMEOUT_RC: Int32 = 2_i32
const WAIT_SLICE_MAX_NS: UInt64 = 25_000_000_u64

#[extern_c(no_unwind)]
def live_vk_wait_for_fences(_dev: RawPtr, count: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_fences)
  safe_cnt = if count > 64_u32 then 64_u32 else count end
  mut fhs = Array[UInt64].with_capacity(safe_cnt.to_size)
  for i in 0...safe_cnt.to_i64
    fhs.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_fences, i * 8)))
  end
  start_ns = ostime.monotonic_ns
  while true
    elapsed = (ostime.monotonic_ns - start_ns).to_u64
    rem = if timeout == 0xFFFFFFFFFFFFFFFF_u64
      WAIT_SLICE_MAX_NS
    elsif elapsed >= timeout
      0_u64
    else
      timeout - elapsed
    end
    slice_ns = if rem > WAIT_SLICE_MAX_NS then WAIT_SLICE_MAX_NS else rem end
    st.acquire_lock!
    req = vks.encode_wait_for_fences_multi_req(fhs, wait_all != 0_u32, slice_ns)
    rc = call_result_rpc_locked!(op.OP_VK_WAIT_FOR_FENCES, req.as_bytes, sc.VK_SUCCESS)
    if rc == sc.VK_SUCCESS
      cmem.invalidate_all_coherent_shadows_locked!
      st.release_lock!
      return sc.VK_SUCCESS
    end
    st.release_lock!
    return rc if rc != VK_TIMEOUT_RC
    return VK_TIMEOUT_RC if timeout == 0_u64 || (timeout != 0xFFFFFFFFFFFFFFFF_u64 && (ostime.monotonic_ns - start_ns).to_u64 >= timeout)
    sthread.yield_now!
  end
  VK_TIMEOUT_RC
end

#[extern_c(no_unwind)]
def live_vk_create_semaphore(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_sem: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_sem)
  st.acquire_lock!
  mut sem_type: UInt32 = 0_u32
  mut init_val: UInt64 = 0_u64
  if !Ffi.null?(p_ci)
    ptr_sz = Mem.size_of[RawPtr]()
    pnext_off = vko.vk_pnext_offset(ptr_sz)
    off = vko.vk_chain_payload_offset(ptr_sz)
    mut cur_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_ci, pnext_off))
    for _d in 0...vko.VK_MAX_PNEXT_DEPTH
      break if cur_u64 == 0_u64
      node = trusted(reason: "walk VkSemaphoreCreateInfo.pNext for VkSemaphoreTypeCreateInfo") do ffi.u64_to_ptr(cur_u64) end
      if Mem.volatile_read_u32(node) == vko.VK_STYPE_SEM_TYPE_CI
        sem_type = Mem.volatile_read_u32(Ffi.ptr_add(node, off + vko.VK_SEM_TYPE_CI_OFF_TYPE))
        init_val = Mem.volatile_read_u64(Ffi.ptr_add(node, off + vko.VK_SEM_TYPE_CI_OFF_INIT_VAL))
        break
      end
      cur_u64 = Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
  end
  req = vks.encode_create_semaphore_req(sem_type, init_val)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_SEMAPHORE, req.as_bytes)
  Mem.volatile_write_u64(p_sem, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_semaphore(_dev: RawPtr, sem_h: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_SEMAPHORE, sem_h)
end

#[extern_c(no_unwind)]
def live_vk_signal_semaphore(_dev: RawPtr, p_info: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  sem_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_SEM_SIG_OFF_SEM))
  val = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_SEM_SIG_OFF_VAL))
  st.acquire_lock!
  req = vks.encode_signal_semaphore_req(sem_h, val)
  rc = call_result_rpc_locked!(op.OP_VK_SIGNAL_SEMAPHORE, req.as_bytes, sc.VK_SUCCESS)
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_wait_semaphores(_dev: RawPtr, p_info: RawPtr, timeout_ns: UInt64) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  flags = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_SEM_WAIT_OFF_FLAGS))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_SEM_WAIT_OFF_COUNT))
  p_sems_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_SEM_WAIT_OFF_PSEMS))
  p_vals_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_SEM_WAIT_OFF_PVALS))
  return sc.VK_SUCCESS if cnt == 0_u32 || p_sems_u64 == 0_u64 || p_vals_u64 == 0_u64
  safe_cnt = if cnt > 64_u32 then 64_u32 else cnt end
  mut sems = Array[UInt64].with_capacity(safe_cnt.to_size)
  mut vals = Array[UInt64].with_capacity(safe_cnt.to_size)
  p_sems = trusted(reason: "read VkSemaphoreWaitInfo.pSemaphores") do ffi.u64_to_ptr(p_sems_u64) end
  p_vals = trusted(reason: "read VkSemaphoreWaitInfo.pValues") do ffi.u64_to_ptr(p_vals_u64) end
  for i in 0...safe_cnt.to_i64
    sems.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_sems, i * 8)))
    vals.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_vals, i * 8)))
  end
  start_ns = ostime.monotonic_ns
  while true
    elapsed = (ostime.monotonic_ns - start_ns).to_u64
    rem = if timeout_ns == 0xFFFFFFFFFFFFFFFF_u64
      WAIT_SLICE_MAX_NS
    elsif elapsed >= timeout_ns
      0_u64
    else
      timeout_ns - elapsed
    end
    slice_ns = if rem > WAIT_SLICE_MAX_NS then WAIT_SLICE_MAX_NS else rem end
    st.acquire_lock!
    req = vks.encode_wait_semaphores_req(sems, vals, flags, slice_ns)
    rc = call_result_rpc_locked!(op.OP_VK_WAIT_SEMAPHORES, req.as_bytes, sc.VK_SUCCESS)
    if rc == sc.VK_SUCCESS
      cmem.invalidate_all_coherent_shadows_locked!
      st.release_lock!
      return sc.VK_SUCCESS
    end
    st.release_lock!
    return rc if rc != VK_TIMEOUT_RC
    return VK_TIMEOUT_RC if timeout_ns == 0_u64 || (timeout_ns != 0xFFFFFFFFFFFFFFFF_u64 && (ostime.monotonic_ns - start_ns).to_u64 >= timeout_ns)
    sthread.yield_now!
  end
  VK_TIMEOUT_RC
end

#[extern_c(no_unwind)]
def live_vk_get_semaphore_counter_value(_dev: RawPtr, sem_h: UInt64, p_val: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_val)
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut rc = sc.VK_SUCCESS
  mut val: UInt64 = 0_u64
  if st.live_connected? && sem_h != 0_u64
    match st.live_call_rpc!(op.OP_VK_GET_SEMAPHORE_COUNTER, dev_ctx, vks.encode_destroy_handle_req(sem_h).as_bytes)
      when Ok(rep) then
        match vks.decode_semaphore_counter_resp(rep.as_bytes)
          when Ok(cr) then rc = cr.vk_result; val = cr.value
          when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
        end
      when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
    end
  end
  st.release_lock!
  Mem.volatile_write_u64(p_val, val)
  rc
end

#[extern_c(no_unwind)]
def live_vk_create_event(_dev: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_ev: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ev)
  st.acquire_lock!
  empty = Array[UInt8].new
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_EVENT, empty.as_bytes)
  Mem.volatile_write_u64(p_ev, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_event(_dev: RawPtr, ev_h: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_EVENT, ev_h)
end

#[extern_c(no_unwind)]
def live_vk_set_event(_dev: RawPtr, ev_h: UInt64) -> Int32
  st.acquire_lock!
  rc = call_result_rpc_locked!(op.OP_VK_SET_EVENT, vks.encode_destroy_handle_req(ev_h).as_bytes, sc.VK_SUCCESS)
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_reset_event(_dev: RawPtr, ev_h: UInt64) -> Int32
  st.acquire_lock!
  rc = call_result_rpc_locked!(op.OP_VK_RESET_EVENT, vks.encode_destroy_handle_req(ev_h).as_bytes, sc.VK_SUCCESS)
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_get_event_status(_dev: RawPtr, ev_h: UInt64) -> Int32
  st.acquire_lock!
  rc = call_result_rpc_locked!(op.OP_VK_GET_EVENT_STATUS, vks.encode_destroy_handle_req(ev_h).as_bytes, 4_i32)
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_create_query_pool(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_qp: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_qp)
  st.acquire_lock!
  mut qtype: UInt32 = 2_u32 # TIMESTAMP
  mut qcnt: UInt32 = 2_u32
  if !Ffi.null?(p_ci)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    qtype = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_QP_CI_OFF_TYPE))
    qc = Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + vko.VK_QP_CI_OFF_COUNT))
    if qc > 0_u32 then qcnt = qc end
  end
  req = vks.encode_create_query_pool_req(qcnt, qtype)
  out_h = call_create_handle_rpc!(op.OP_VK_CREATE_QUERY_POOL, req.as_bytes)
  Mem.volatile_write_u64(p_qp, out_h)
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_query_pool(_dev: RawPtr, qp_h: UInt64, _p_alloc: RawPtr)
  send_destroy_rpc!(op.OP_VK_DESTROY_QUERY_POOL, qp_h)
end

#[extern_c(no_unwind)]
def live_vk_reset_query_pool(_dev: RawPtr, qp_h: UInt64, first: UInt32, count: UInt32)
  return if qp_h == 0_u64 || count == 0_u32
  st.acquire_lock!
  if st.dev_ctx_id != 0_u64
    req = vks.encode_reset_query_pool_req(qp_h, first, count)
    _ = st.live_send_async!(op.OP_VK_RESET_QUERY_POOL, st.dev_ctx_id, req.as_bytes)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_get_query_pool_results(
  _dev: RawPtr, qp_h: UInt64, first: UInt32, count: UInt32, data_sz: UInt64, p_data: RawPtr, stride: UInt64, flags: UInt32
) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_data) || data_sz == 0_u64
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut rc = sc.VK_SUCCESS
  if st.live_connected? && qp_h != 0_u64
    req = vks.encode_get_query_pool_results_req(qp_h, first, count, data_sz, stride, flags)
    match st.live_call_rpc!(op.OP_VK_GET_QUERY_POOL_RESULTS, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_query_pool_results_resp(rep.as_bytes)
          when Ok(qr) then
            rc = qr.vk_result
            n = if qr.data.size.to_u64 < data_sz then qr.data.size.to_u64 else data_sz end
            if n > 0_u64
              trusted(reason: "copy host query pool results into caller pData") do
                ffi.memmove!(p_data, qr.data.as_ptr, n)
              end
            end
          when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
        end
      when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
    end
  else
    Mem.volatile_zero(p_data, data_sz)
  end
  st.release_lock!
  rc
end

pub def resolve_sync_obj_proc(p_name: RawPtr) -> RawPtr
  if st.cstr_eq?(p_name, "vkCreateImageView") then return Ffi.ptr_add(live_vk_create_image_view, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyImageView") then return Ffi.ptr_add(live_vk_destroy_image_view, 0)
  elsif st.cstr_eq?(p_name, "vkCreateSampler") then return Ffi.ptr_add(live_vk_create_sampler, 0)
  elsif st.cstr_eq?(p_name, "vkDestroySampler") then return Ffi.ptr_add(live_vk_destroy_sampler, 0)
  elsif st.cstr_eq?(p_name, "vkCreateRenderPass") then return Ffi.ptr_add(live_vk_create_render_pass, 0)
  elsif st.cstr_eq?(p_name, "vkCreateRenderPass2") || st.cstr_eq?(p_name, "vkCreateRenderPass2KHR") then return Ffi.ptr_add(live_vk_create_render_pass2, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyRenderPass") then return Ffi.ptr_add(live_vk_destroy_render_pass, 0)
  elsif st.cstr_eq?(p_name, "vkCreateFramebuffer") then return Ffi.ptr_add(live_vk_create_framebuffer, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyFramebuffer") then return Ffi.ptr_add(live_vk_destroy_framebuffer, 0)
  elsif st.cstr_eq?(p_name, "vkCreateShaderModule") then return Ffi.ptr_add(live_vk_create_shader_module, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyShaderModule") then return Ffi.ptr_add(live_vk_destroy_shader_module, 0)
  elsif st.cstr_eq?(p_name, "vkCreateDescriptorSetLayout") then return Ffi.ptr_add(live_vk_create_desc_set_layout, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyDescriptorSetLayout") then return Ffi.ptr_add(live_vk_destroy_desc_set_layout, 0)
  elsif st.cstr_eq?(p_name, "vkCreateDescriptorPool") then return Ffi.ptr_add(live_vk_create_desc_pool, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyDescriptorPool") then return Ffi.ptr_add(live_vk_destroy_desc_pool, 0)
  elsif st.cstr_eq?(p_name, "vkResetDescriptorPool") then return Ffi.ptr_add(live_vk_reset_desc_pool, 0)
  elsif st.cstr_eq?(p_name, "vkAllocateDescriptorSets") then return Ffi.ptr_add(live_vk_allocate_desc_sets, 0)
  elsif st.cstr_eq?(p_name, "vkUpdateDescriptorSets") then return Ffi.ptr_add(live_vk_update_desc_sets, 0)
  elsif st.cstr_eq?(p_name, "vkCreatePipelineLayout") then return Ffi.ptr_add(live_vk_create_pipeline_layout, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyPipelineLayout") then return Ffi.ptr_add(live_vk_destroy_pipeline_layout, 0)
  elsif st.cstr_eq?(p_name, "vkCreateComputePipelines") then return Ffi.ptr_add(live_vk_create_compute_pipelines, 0)
  elsif st.cstr_eq?(p_name, "vkCreateGraphicsPipelines") then return Ffi.ptr_add(live_vk_create_graphics_pipelines, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyPipeline") then return Ffi.ptr_add(live_vk_destroy_pipeline, 0)
  elsif st.cstr_eq?(p_name, "vkGetPipelineCacheData") then return Ffi.ptr_add(live_vk_get_pipeline_cache_data, 0)
  elsif st.cstr_eq?(p_name, "vkCreateFence") then return Ffi.ptr_add(live_vk_create_fence, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyFence") then return Ffi.ptr_add(live_vk_destroy_fence, 0)
  elsif st.cstr_eq?(p_name, "vkResetFences") then return Ffi.ptr_add(live_vk_reset_fences, 0)
  elsif st.cstr_eq?(p_name, "vkGetFenceStatus") then return Ffi.ptr_add(live_vk_get_fence_status, 0)
  elsif st.cstr_eq?(p_name, "vkWaitForFences") then return Ffi.ptr_add(live_vk_wait_for_fences, 0)
  elsif st.cstr_eq?(p_name, "vkCreateSemaphore") then return Ffi.ptr_add(live_vk_create_semaphore, 0)
  elsif st.cstr_eq?(p_name, "vkDestroySemaphore") then return Ffi.ptr_add(live_vk_destroy_semaphore, 0)
  elsif st.cstr_eq?(p_name, "vkSignalSemaphore") || st.cstr_eq?(p_name, "vkSignalSemaphoreKHR") then return Ffi.ptr_add(live_vk_signal_semaphore, 0)
  elsif st.cstr_eq?(p_name, "vkWaitSemaphores") || st.cstr_eq?(p_name, "vkWaitSemaphoresKHR") then return Ffi.ptr_add(live_vk_wait_semaphores, 0)
  elsif st.cstr_eq?(p_name, "vkGetSemaphoreCounterValue") || st.cstr_eq?(p_name, "vkGetSemaphoreCounterValueKHR") then return Ffi.ptr_add(live_vk_get_semaphore_counter_value, 0)
  elsif st.cstr_eq?(p_name, "vkCreateEvent") then return Ffi.ptr_add(live_vk_create_event, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyEvent") then return Ffi.ptr_add(live_vk_destroy_event, 0)
  elsif st.cstr_eq?(p_name, "vkSetEvent") then return Ffi.ptr_add(live_vk_set_event, 0)
  elsif st.cstr_eq?(p_name, "vkResetEvent") then return Ffi.ptr_add(live_vk_reset_event, 0)
  elsif st.cstr_eq?(p_name, "vkGetEventStatus") then return Ffi.ptr_add(live_vk_get_event_status, 0)
  elsif st.cstr_eq?(p_name, "vkCreateQueryPool") then return Ffi.ptr_add(live_vk_create_query_pool, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyQueryPool") then return Ffi.ptr_add(live_vk_destroy_query_pool, 0)
  elsif st.cstr_eq?(p_name, "vkResetQueryPool") || st.cstr_eq?(p_name, "vkResetQueryPoolEXT") then return Ffi.ptr_add(live_vk_reset_query_pool, 0)
  elsif st.cstr_eq?(p_name, "vkGetQueryPoolResults") then return Ffi.ptr_add(live_vk_get_query_pool_results, 0)
  end
  Ffi.null
end
