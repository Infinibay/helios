# Helios Vulkan ICD — Live Per-CB Command Recording, QueueSubmit[2], WaitIdle & WSI C-ABI
# Owns:    Per-CB vkCmd* staging -> HCMD encoding, vkQueueSubmit/2 (with semaphores), vkQueue/DeviceWaitIdle, WSI fallbacks
# Flow:    cdylib_vk -> cdylib_vk_commands -> cdylib_vk_{state,memory} & cmd_recorder -> helios-host
# Failure: returns standard VkResult error codes; flushes coherent shadows pre-submit & pulls post-WaitIdle
# Debug:   HELIOS_DEBUG=rpc,gpu,wsi (0 RPCs during vkCmd* recording; 1 OP_VK_QUEUE_SUBMIT2 per submit)

module HeliosVkIcdCdylibCommands

import std.os.ffi as ffi
import std.core.endian as endian
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_proto.cmd_stream as cs
import shadow_core as sc
import cmd_recorder as cmd
import vk_session as vks
import vk_struct_offsets as vko
import cdylib_vk_state as st
import cdylib_vk_memory as cmem

def stage_ext_hcmd_for!(cb_slot: Int64, hcmd_op: UInt16, payload: Bytes, dst_mem: UInt64, write_len: UInt64)
  off = st.stash_ext_cmd_bytes!(payload)
  if off.to_u64 < st.EXT_CMD_STAGE_CAP
    st.push_recorded_cmd_for!(cb_slot, st.REC_OP_EXT_RECORD, hcmd_op.to_u64, off.to_u64, payload.size.to_u64, dst_mem, write_len)
  end
end

def stage_buf_img_copy_region!(
  cb_slot: Int64, hcmd_op: UInt16, a_h: UInt64, b_h: UInt64, layout: UInt32,
  reg_ptr: RawPtr, is_v2: Bool, dst_mem: UInt64
)
  bo = if is_v2 then vko.VK_BIC2_OFF_BUF_OFF else vko.VK_BIC_OFF_BUF_OFF end
  rl = if is_v2 then vko.VK_BIC2_OFF_ROW_LEN else vko.VK_BIC_OFF_ROW_LEN end
  ih = if is_v2 then vko.VK_BIC2_OFF_IMG_H else vko.VK_BIC_OFF_IMG_H end
  ao = if is_v2 then vko.VK_BIC2_OFF_ASPECT else vko.VK_BIC_OFF_ASPECT end
  mo = if is_v2 then vko.VK_BIC2_OFF_MIP_LVL else vko.VK_BIC_OFF_MIP_LVL end
  bl = if is_v2 then vko.VK_BIC2_OFF_BASE_LAYER else vko.VK_BIC_OFF_BASE_LAYER end
  lc = if is_v2 then vko.VK_BIC2_OFF_LAYER_CNT else vko.VK_BIC_OFF_LAYER_CNT end
  ox = if is_v2 then vko.VK_BIC2_OFF_OFF_X else vko.VK_BIC_OFF_OFF_X end
  oy = if is_v2 then vko.VK_BIC2_OFF_OFF_Y else vko.VK_BIC_OFF_OFF_Y end
  oz = if is_v2 then vko.VK_BIC2_OFF_OFF_Z else vko.VK_BIC_OFF_OFF_Z end
  ew = if is_v2 then vko.VK_BIC2_OFF_EXTENT_W else vko.VK_BIC_OFF_EXTENT_W end
  eh = if is_v2 then vko.VK_BIC2_OFF_EXTENT_H else vko.VK_BIC_OFF_EXTENT_H end
  ed = if is_v2 then vko.VK_BIC2_OFF_EXTENT_D else vko.VK_BIC_OFF_EXTENT_D end
  buf_off = Mem.volatile_read_u64(Ffi.ptr_add(reg_ptr, bo))
  row_len = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, rl))
  img_h = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, ih))
  asp = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, ao))
  mip = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, mo))
  base_lay = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, bl))
  lay_cnt = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, lc))
  off_x = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, ox))
  off_y = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, oy))
  off_z = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, oz))
  w = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, ew))
  h = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, eh))
  d = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, ed))
  safe_lc = if lay_cnt == 0_u32 then 1_u32 else lay_cnt end
  safe_d = if d == 0_u32 then 1_u32 else d end
  mut bw = pcodec.BinWriter.with_capacity(76_u64)
  bw.write_u64!(a_h); bw.write_u64!(b_h)
  bw.write_u32!(layout); bw.write_u32!(w); bw.write_u32!(h); bw.write_u32!(if asp == 0_u32 then 1_u32 else asp end)
  bw.write_u64!(buf_off); bw.write_u32!(row_len); bw.write_u32!(img_h)
  bw.write_u32!(mip); bw.write_u32!(base_lay); bw.write_u32!(safe_lc)
  bw.write_u32!(off_x); bw.write_u32!(off_y); bw.write_u32!(off_z); bw.write_u32!(safe_d)
  wlen = if dst_mem != 0_u64 then w.to_u64 * h.to_u64 * safe_d.to_u64 * safe_lc.to_u64 * 4_u64 else 0_u64 end
  stage_ext_hcmd_for!(cb_slot, hcmd_op, bw.buf.as_bytes, dst_mem, wlen)
end

def stage_img_copy_region!(
  cb_slot: Int64, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, reg_ptr: RawPtr, base_off: Int64
)
  asp = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_ASPECT))
  smip = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_MIP))
  sbase = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_LAYER))
  slays = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_LAYER_CNT))
  sx = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_X))
  sy = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_Y))
  sz = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_SRC_Z))
  dmip = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_MIP))
  dbase = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_LAYER))
  dlays = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_LAYER_CNT))
  dx = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_X))
  dy = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_Y))
  dz = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_DST_Z))
  w = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_EXTENT_W))
  h = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_EXTENT_H))
  d = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_COPY_OFF_EXTENT_D))
  mut bw = pcodec.BinWriter.with_capacity(88_u64)
  bw.write_u64!(src_img); bw.write_u64!(dst_img)
  bw.write_u32!(src_lay); bw.write_u32!(dst_lay)
  bw.write_u32!(w); bw.write_u32!(h)
  bw.write_u32!(if asp == 0_u32 then 1_u32 else asp end)
  bw.write_u32!(if d == 0_u32 then 1_u32 else d end)
  bw.write_u32!(smip); bw.write_u32!(sbase); bw.write_u32!(if slays == 0_u32 then 1_u32 else slays end)
  bw.write_u32!(sx); bw.write_u32!(sy); bw.write_u32!(sz)
  bw.write_u32!(dmip); bw.write_u32!(dbase); bw.write_u32!(if dlays == 0_u32 then 1_u32 else dlays end)
  bw.write_u32!(dx); bw.write_u32!(dy); bw.write_u32!(dz)
  stage_ext_hcmd_for!(cb_slot, cs.CMD_OP_COPY_IMAGE2, bw.buf.as_bytes, 0_u64, 0_u64)
end

def stage_img_blit_region!(
  cb_slot: Int64, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, filter: UInt32, reg_ptr: RawPtr, base_off: Int64
)
  asp = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_ASPECT))
  smip = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC_MIP))
  slay = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC_LAYER))
  lcnt = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_LAYER_CNT))
  sx0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC0_X))
  sy0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC0_Y))
  sz0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC0_Z))
  sx1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC1_X))
  sy1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC1_Y))
  sz1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_SRC1_Z))
  dmip = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST_MIP))
  dlay = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST_LAYER))
  dx0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST0_X))
  dy0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST0_Y))
  dz0 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST0_Z))
  dx1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST1_X))
  dy1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST1_Y))
  dz1 = Mem.volatile_read_u32(Ffi.ptr_add(reg_ptr, base_off + vko.VK_IMG_BLIT_OFF_DST1_Z))
  sw = if sx1.to_i32 > sx0.to_i32 then (sx1.to_i32 - sx0.to_i32).to_u32 else (sx0.to_i32 - sx1.to_i32).to_u32 end
  sh = if sy1.to_i32 > sy0.to_i32 then (sy1.to_i32 - sy0.to_i32).to_u32 else (sy0.to_i32 - sy1.to_i32).to_u32 end
  dw = if dx1.to_i32 > dx0.to_i32 then (dx1.to_i32 - dx0.to_i32).to_u32 else (dx0.to_i32 - dx1.to_i32).to_u32 end
  dh = if dy1.to_i32 > dy0.to_i32 then (dy1.to_i32 - dy0.to_i32).to_u32 else (dy0.to_i32 - dy1.to_i32).to_u32 end
  mut bw = pcodec.BinWriter.with_capacity(116_u64)
  bw.write_u64!(src_img); bw.write_u64!(dst_img)
  bw.write_u32!(src_lay); bw.write_u32!(dst_lay)
  bw.write_u32!(if sw == 0_u32 then 1_u32 else sw end); bw.write_u32!(if sh == 0_u32 then 1_u32 else sh end)
  bw.write_u32!(if dw == 0_u32 then 1_u32 else dw end); bw.write_u32!(if dh == 0_u32 then 1_u32 else dh end)
  bw.write_u32!(if asp == 0_u32 then 1_u32 else asp end); bw.write_u32!(filter)
  bw.write_u32!(sx0); bw.write_u32!(sy0); bw.write_u32!(sz0)
  bw.write_u32!(sx1); bw.write_u32!(sy1); bw.write_u32!(sz1)
  bw.write_u32!(dx0); bw.write_u32!(dy0); bw.write_u32!(dz0)
  bw.write_u32!(dx1); bw.write_u32!(dy1); bw.write_u32!(dz1)
  bw.write_u32!(smip); bw.write_u32!(dmip); bw.write_u32!(slay); bw.write_u32!(dlay)
  bw.write_u32!(if lcnt == 0_u32 then 1_u32 else lcnt end)
  stage_ext_hcmd_for!(cb_slot, cs.CMD_OP_BLIT_IMAGE2, bw.buf.as_bytes, 0_u64, 0_u64)
end

def stage_img_barrier_ext!(
  cb_slot: Int64, src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32,
  img_h: UInt64, old_l: UInt32, new_l: UInt32, subres_ptr: RawPtr
)
  asp = Mem.volatile_read_u32(Ffi.ptr_add(subres_ptr, vko.VK_SUBRES_RANGE_OFF_ASPECT))
  bmip = Mem.volatile_read_u32(Ffi.ptr_add(subres_ptr, vko.VK_SUBRES_RANGE_OFF_BASE_MIP))
  lcnt = Mem.volatile_read_u32(Ffi.ptr_add(subres_ptr, vko.VK_SUBRES_RANGE_OFF_LEVEL_CNT))
  blay = Mem.volatile_read_u32(Ffi.ptr_add(subres_ptr, vko.VK_SUBRES_RANGE_OFF_BASE_LAYER))
  lycnt = Mem.volatile_read_u32(Ffi.ptr_add(subres_ptr, vko.VK_SUBRES_RANGE_OFF_LAYER_CNT))
  mut bw = pcodec.BinWriter.with_capacity(52_u64)
  bw.write_u32!(src_st); bw.write_u32!(dst_st)
  bw.write_u32!(src_ac); bw.write_u32!(dst_ac)
  bw.write_u64!(img_h)
  bw.write_u32!(old_l); bw.write_u32!(new_l)
  bw.write_u32!(if asp == 0_u32 then 1_u32 else asp end)
  bw.write_u32!(bmip); bw.write_u32!(if lcnt == 0_u32 then 0xFFFFFFFF_u32 else lcnt end)
  bw.write_u32!(blay); bw.write_u32!(if lycnt == 0_u32 then 0xFFFFFFFF_u32 else lycnt end)
  stage_ext_hcmd_for!(cb_slot, cs.CMD_OP_PIPELINE_BARRIER2, bw.buf.as_bytes, 0_u64, 0_u64)
end

# ============================================================================
# 1. Per-Command-Buffer Local Recording (0 RPCs during vkCmd*!)
# ============================================================================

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

#[extern_c(no_unwind)]
def live_vk_begin_command_buffer(cb: RawPtr, _p_bi: RawPtr) -> Int32
  st.acquire_lock!
  st.reset_cb_ring!(st.cb_slot_from_ptr(cb))
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_reset_command_buffer(cb: RawPtr, _flags: UInt32) -> Int32
  st.acquire_lock!
  st.reset_cb_ring!(st.cb_slot_from_ptr(cb))
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_end_command_buffer(_cb: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_cmd_fill_buffer(cb: RawPtr, dst_buf: UInt64, dst_off: UInt64, size: UInt64, data: UInt32)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  b_idx = st.find_buf_slot(dst_buf)
  mem_h = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
  st.push_recorded_cmd_for!(s, st.REC_OP_FILL_BUFFER, dst_buf, mem_h, dst_off, size, data.to_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buffer(cb: RawPtr, src_buf: UInt64, dst_buf: UInt64, region_cnt: UInt32, p_regions: RawPtr)
  return if region_cnt == 0_u32 || Ffi.null?(p_regions)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...region_cnt.to_i64
    base = Ffi.ptr_add(p_regions, ri * vko.VK_BUFFER_COPY_STRIDE)
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_SRC))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_DST))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(base, vko.VK_BUFFER_COPY_OFF_SIZE))
    st.push_recorded_cmd_for!(s, st.REC_OP_COPY_BUFFER, src_buf, dst_buf, src_off, dst_off, sz)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buffer2(cb: RawPtr, p_info: RawPtr)
  return if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  src_buf = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BUF2_OFF_SRC))
  dst_buf = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BUF2_OFF_DST))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_BUF2_OFF_CNT))
  p_reg_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BUF2_OFF_PREG))
  return if cnt == 0_u32 || p_reg_u64 == 0_u64
  p_reg = trusted(reason: "read VkCopyBufferInfo2.pRegions") do ffi.u64_to_ptr(p_reg_u64) end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    base = Ffi.ptr_add(p_reg, ri * vko.VK_BUF_COPY2_STRIDE)
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BUFFER_COPY_OFF_SRC))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BUFFER_COPY_OFF_DST))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_BUFFER_COPY_OFF_SIZE))
    st.push_recorded_cmd_for!(s, st.REC_OP_COPY_BUFFER, src_buf, dst_buf, src_off, dst_off, sz)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buf_to_img(cb: RawPtr, src_buf: UInt64, dst_img: UInt64, dst_lay: UInt32, cnt: UInt32, p_regs: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_regs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_buf_img_copy_region!(s, cs.CMD_OP_COPY_BUFFER_TO_IMAGE2, src_buf, dst_img, dst_lay, Ffi.ptr_add(p_regs, ri * vko.VK_BIC_STRIDE), false, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buf_to_img2(cb: RawPtr, p_info: RawPtr)
  return if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  src_buf = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BTI2_OFF_SRC))
  dst_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BTI2_OFF_DST))
  dst_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_BTI2_OFF_LAY))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_BTI2_OFF_CNT))
  p_reg_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_BTI2_OFF_PREG))
  return if cnt == 0_u32 || p_reg_u64 == 0_u64
  p_reg = trusted(reason: "read VkCopyBufferToImageInfo2.pRegions") do ffi.u64_to_ptr(p_reg_u64) end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_buf_img_copy_region!(s, cs.CMD_OP_COPY_BUFFER_TO_IMAGE2, src_buf, dst_img, dst_lay, Ffi.ptr_add(p_reg, ri * vko.VK_BIC2_STRIDE), true, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_img_to_buf(cb: RawPtr, src_img: UInt64, src_lay: UInt32, dst_buf: UInt64, cnt: UInt32, p_regs: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_regs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  b_idx = st.find_buf_slot(dst_buf)
  dst_mem = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
  for ri in 0...cnt.to_i64
    stage_buf_img_copy_region!(s, cs.CMD_OP_COPY_IMAGE_TO_BUFFER2, src_img, dst_buf, src_lay, Ffi.ptr_add(p_regs, ri * vko.VK_BIC_STRIDE), false, dst_mem)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_img_to_buf2(cb: RawPtr, p_info: RawPtr)
  return if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  src_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_ITB2_OFF_SRC))
  src_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_ITB2_OFF_LAY))
  dst_buf = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_ITB2_OFF_DST))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_ITB2_OFF_CNT))
  p_reg_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_ITB2_OFF_PREG))
  return if cnt == 0_u32 || p_reg_u64 == 0_u64
  p_reg = trusted(reason: "read VkCopyImageToBufferInfo2.pRegions") do ffi.u64_to_ptr(p_reg_u64) end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  b_idx = st.find_buf_slot(dst_buf)
  dst_mem = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
  for ri in 0...cnt.to_i64
    stage_buf_img_copy_region!(s, cs.CMD_OP_COPY_IMAGE_TO_BUFFER2, src_img, dst_buf, src_lay, Ffi.ptr_add(p_reg, ri * vko.VK_BIC2_STRIDE), true, dst_mem)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_image(cb: RawPtr, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, cnt: UInt32, p_regs: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_regs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_img_copy_region!(s, src_img, src_lay, dst_img, dst_lay, Ffi.ptr_add(p_regs, ri * vko.VK_IMG_COPY_STRIDE), 0)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_image2(cb: RawPtr, p_info: RawPtr)
  return if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  src_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_SRC))
  src_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_SRC_LAY))
  dst_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_DST))
  dst_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_DST_LAY))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_CNT))
  p_reg_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_PREG))
  return if cnt == 0_u32 || p_reg_u64 == 0_u64
  p_reg = trusted(reason: "read VkCopyImageInfo2.pRegions") do ffi.u64_to_ptr(p_reg_u64) end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_img_copy_region!(s, src_img, src_lay, dst_img, dst_lay, Ffi.ptr_add(p_reg, ri * vko.VK_IMG_COPY2_STRIDE), off)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_blit_image(cb: RawPtr, src_img: UInt64, src_lay: UInt32, dst_img: UInt64, dst_lay: UInt32, cnt: UInt32, p_regs: RawPtr, filter: UInt32)
  return if cnt == 0_u32 || Ffi.null?(p_regs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_img_blit_region!(s, src_img, src_lay, dst_img, dst_lay, filter, Ffi.ptr_add(p_regs, ri * vko.VK_IMG_BLIT_STRIDE), 0)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_blit_image2(cb: RawPtr, p_info: RawPtr)
  return if Ffi.null?(p_info)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  src_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_SRC))
  src_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_SRC_LAY))
  dst_img = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_DST))
  dst_lay = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_DST_LAY))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_CNT))
  p_reg_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + vko.VK_COPY_IMG2_OFF_PREG))
  flt = Mem.volatile_read_u32(Ffi.ptr_add(p_info, off + vko.VK_BLIT_IMG2_OFF_FILTER))
  return if cnt == 0_u32 || p_reg_u64 == 0_u64
  p_reg = trusted(reason: "read VkBlitImageInfo2.pRegions") do ffi.u64_to_ptr(p_reg_u64) end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...cnt.to_i64
    stage_img_blit_region!(s, src_img, src_lay, dst_img, dst_lay, flt, Ffi.ptr_add(p_reg, ri * vko.VK_IMG_BLIT2_STRIDE), off)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_clear_color_image(cb: RawPtr, img_h: UInt64, layout: UInt32, p_col: RawPtr, rcnt: UInt32, p_ranges: RawPtr)
  return if img_h == 0_u64 || Ffi.null?(p_col)
  c0 = Mem.volatile_read_u32(Ffi.ptr_add(p_col, vko.VK_CLEAR_VAL_OFF_C0))
  c1 = Mem.volatile_read_u32(Ffi.ptr_add(p_col, vko.VK_CLEAR_VAL_OFF_C1))
  c2 = Mem.volatile_read_u32(Ffi.ptr_add(p_col, vko.VK_CLEAR_VAL_OFF_C2))
  c3 = Mem.volatile_read_u32(Ffi.ptr_add(p_col, vko.VK_CLEAR_VAL_OFF_C3))
  n_rng = if rcnt == 0_u32 || Ffi.null?(p_ranges) then 1_u32 else rcnt end
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for ri in 0...n_rng.to_i64
    mut asp: UInt32 = 1_u32
    mut bmip: UInt32 = 0_u32
    mut lcnt: UInt32 = 1_u32
    mut blay: UInt32 = 0_u32
    mut lycnt: UInt32 = 1_u32
    if !Ffi.null?(p_ranges)
      rp = Ffi.ptr_add(p_ranges, ri * vko.VK_SUBRES_RANGE_STRIDE)
      asp = Mem.volatile_read_u32(Ffi.ptr_add(rp, vko.VK_SUBRES_RANGE_OFF_ASPECT))
      bmip = Mem.volatile_read_u32(Ffi.ptr_add(rp, vko.VK_SUBRES_RANGE_OFF_BASE_MIP))
      lcnt = Mem.volatile_read_u32(Ffi.ptr_add(rp, vko.VK_SUBRES_RANGE_OFF_LEVEL_CNT))
      blay = Mem.volatile_read_u32(Ffi.ptr_add(rp, vko.VK_SUBRES_RANGE_OFF_BASE_LAYER))
      lycnt = Mem.volatile_read_u32(Ffi.ptr_add(rp, vko.VK_SUBRES_RANGE_OFF_LAYER_CNT))
    end
    mut bw = pcodec.BinWriter.with_capacity(48_u64)
    bw.write_u64!(img_h); bw.write_u32!(layout)
    bw.write_u32!(c0); bw.write_u32!(c1); bw.write_u32!(c2); bw.write_u32!(c3)
    bw.write_u32!(if asp == 0_u32 then 1_u32 else asp end)
    bw.write_u32!(bmip); bw.write_u32!(if lcnt == 0_u32 then 1_u32 else lcnt end)
    bw.write_u32!(blay); bw.write_u32!(if lycnt == 0_u32 then 1_u32 else lycnt end)
    stage_ext_hcmd_for!(s, cs.CMD_OP_CLEAR_COLOR_IMAGE, bw.buf.as_bytes, 0_u64, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_pipeline_barrier(
  cb: RawPtr, src_st: UInt32, dst_st: UInt32, _dep: UInt32,
  mc: UInt32, pm: RawPtr, _bc: UInt32, _pb: RawPtr, ic: UInt32, pi: RawPtr
)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  if ic > 0_u32 && !Ffi.null?(pi)
    for i in 0...ic.to_i64
      base = Ffi.ptr_add(pi, i * vko.VK_IMG_BAR_STRIDE)
      src_ac = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_SRC_AC))
      dst_ac = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_DST_AC))
      old_l = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_OLD_LAY))
      new_l = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_NEW_LAY))
      img_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_IMG))
      stage_img_barrier_ext!(s, src_st, dst_st, src_ac, dst_ac, img_h, old_l, new_l, Ffi.ptr_add(base, off + vko.VK_IMG_BAR_OFF_SUBRES))
    end
  else
    mut src_ac: UInt32 = 0x10000_u32 # MEMORY_WRITE
    mut dst_ac: UInt32 = 0x18000_u32 # MEMORY_READ|WRITE
    if mc > 0_u32 && !Ffi.null?(pm)
      src_ac = Mem.volatile_read_u32(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR_OFF_SRC_AC))
      dst_ac = Mem.volatile_read_u32(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR_OFF_DST_AC))
    end
    st.push_recorded_cmd_for!(
      s, st.REC_OP_BARRIER_GLOBAL,
      (src_st.to_u64 | (dst_st.to_u64 << 32_u64)),
      (src_ac.to_u64 | (dst_ac.to_u64 << 32_u64)),
      0_u64, 0_u64, 0_u64
    )
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_pipeline_barrier2(cb: RawPtr, p_dep: RawPtr)
  return if Ffi.null?(p_dep)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  mc = Mem.volatile_read_u32(Ffi.ptr_add(p_dep, off + vko.VK_DEP_INFO_OFF_MEM_CNT))
  pm_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_dep, off + vko.VK_DEP_INFO_OFF_PMEM))
  ic = Mem.volatile_read_u32(Ffi.ptr_add(p_dep, off + vko.VK_DEP_INFO_OFF_IMG_CNT))
  pi_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_dep, off + vko.VK_DEP_INFO_OFF_PIMG))
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  if ic > 0_u32 && pi_u64 != 0_u64
    pi = trusted(reason: "read VkDependencyInfo.pImageMemoryBarriers") do ffi.u64_to_ptr(pi_u64) end
    for i in 0...ic.to_i64
      base = Ffi.ptr_add(pi, i * vko.VK_IMG_BAR2_STRIDE)
      src_st = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_SRC_ST)).to_u32
      src_ac = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_SRC_AC)).to_u32
      dst_st = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_DST_ST)).to_u32
      dst_ac = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_DST_AC)).to_u32
      old_l = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_OLD_LAY))
      new_l = Mem.volatile_read_u32(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_NEW_LAY))
      img_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_IMG))
      stage_img_barrier_ext!(s, src_st, dst_st, src_ac, dst_ac, img_h, old_l, new_l, Ffi.ptr_add(base, off + vko.VK_IMG_BAR2_OFF_SUBRES))
    end
  else
    mut src_st: UInt32 = 0x10000_u32
    mut dst_st: UInt32 = 0x10000_u32
    mut src_ac: UInt32 = 0x10000_u32
    mut dst_ac: UInt32 = 0x18000_u32
    if mc > 0_u32 && pm_u64 != 0_u64
      pm = trusted(reason: "read VkDependencyInfo.pMemoryBarriers") do ffi.u64_to_ptr(pm_u64) end
      src_st = Mem.volatile_read_u64(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR2_OFF_SRC_ST)).to_u32
      src_ac = Mem.volatile_read_u64(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR2_OFF_SRC_AC)).to_u32
      dst_st = Mem.volatile_read_u64(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR2_OFF_DST_ST)).to_u32
      dst_ac = Mem.volatile_read_u64(Ffi.ptr_add(pm, off + vko.VK_MEM_BAR2_OFF_DST_AC)).to_u32
    end
    st.push_recorded_cmd_for!(
      s, st.REC_OP_BARRIER_GLOBAL,
      (src_st.to_u64 | (dst_st.to_u64 << 32_u64)),
      (src_ac.to_u64 | (dst_ac.to_u64 << 32_u64)),
      0_u64, 0_u64, 0_u64
    )
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_begin_render_pass(cb: RawPtr, p_bi: RawPtr, _contents: UInt32)
  return if Ffi.null?(p_bi)
  off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
  rp_h = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_RP))
  fb_h = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_FB))
  w = Mem.volatile_read_u32(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_EXT_W))
  ht = Mem.volatile_read_u32(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_EXT_H))
  cc = Mem.volatile_read_u32(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_CLR_CNT))
  p_cl_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_bi, off + vko.VK_RP_BEGIN_OFF_PCLRS))
  mut c0: UInt32 = 0_u32
  mut c1: UInt32 = 0_u32
  mut c2: UInt32 = 0_u32
  mut c3: UInt32 = vko.VK_F32_ONE_BITS
  mut has_dc: UInt32 = 0_u32
  mut d_bits: UInt32 = vko.VK_F32_ONE_BITS
  mut s_u32: UInt32 = 0_u32
  if cc > 0_u32 && p_cl_u64 != 0_u64
    p_cl = trusted(reason: "read VkClearValue array") do ffi.u64_to_ptr(p_cl_u64) end
    c0 = Mem.volatile_read_u32(Ffi.ptr_add(p_cl, vko.VK_CLEAR_VAL_OFF_C0))
    c1 = Mem.volatile_read_u32(Ffi.ptr_add(p_cl, vko.VK_CLEAR_VAL_OFF_C1))
    c2 = Mem.volatile_read_u32(Ffi.ptr_add(p_cl, vko.VK_CLEAR_VAL_OFF_C2))
    c3 = Mem.volatile_read_u32(Ffi.ptr_add(p_cl, vko.VK_CLEAR_VAL_OFF_C3))
    if cc >= 2_u32
      p_cl1 = Ffi.ptr_add(p_cl, vko.VK_CLEAR_VAL_STRIDE)
      has_dc = 1_u32
      d_bits = Mem.volatile_read_u32(Ffi.ptr_add(p_cl1, vko.VK_CLEAR_VAL_OFF_C0))
      s_u32 = Mem.volatile_read_u32(Ffi.ptr_add(p_cl1, vko.VK_CLEAR_VAL_OFF_C1))
    end
  end
  mut bw = pcodec.BinWriter.with_capacity(52_u64)
  bw.write_u64!(rp_h); bw.write_u64!(fb_h)
  bw.write_u32!(w); bw.write_u32!(ht)
  bw.write_u32!(c0); bw.write_u32!(c1); bw.write_u32!(c2); bw.write_u32!(c3)
  bw.write_u32!(has_dc); bw.write_u32!(d_bits); bw.write_u32!(s_u32)
  st.acquire_lock!
  stage_ext_hcmd_for!(st.cb_slot_from_ptr(cb), cs.CMD_OP_BEGIN_RENDER_PASS2, bw.buf.as_bytes, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_end_render_pass(cb: RawPtr)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_END_RP, 0_u64, 0_u64, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_viewport(cb: RawPtr, _first: UInt32, cnt: UInt32, p_vps: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_vps)
  x = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_X))
  y = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_Y))
  w = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_W))
  ht = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_H))
  mn = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_MIN_D))
  mx = Mem.volatile_read_u32(Ffi.ptr_add(p_vps, vko.VK_VIEWPORT_OFF_MAX_D))
  st.acquire_lock!
  st.push_recorded_cmd_for!(
    st.cb_slot_from_ptr(cb), st.REC_OP_SET_VIEWPORT,
    (x.to_u64 | (y.to_u64 << 32_u64)), (w.to_u64 | (ht.to_u64 << 32_u64)), (mn.to_u64 | (mx.to_u64 << 32_u64)), 0_u64, 0_u64
  )
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_viewport_with_count(cb: RawPtr, cnt: UInt32, p_vps: RawPtr)
  live_vk_cmd_set_viewport(cb, 0_u32, cnt, p_vps)
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_scissor(cb: RawPtr, _first: UInt32, cnt: UInt32, p_scs: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_scs)
  x = Mem.volatile_read_u32(Ffi.ptr_add(p_scs, vko.VK_SCISSOR_OFF_X))
  y = Mem.volatile_read_u32(Ffi.ptr_add(p_scs, vko.VK_SCISSOR_OFF_Y))
  w = Mem.volatile_read_u32(Ffi.ptr_add(p_scs, vko.VK_SCISSOR_OFF_W))
  ht = Mem.volatile_read_u32(Ffi.ptr_add(p_scs, vko.VK_SCISSOR_OFF_H))
  st.acquire_lock!
  st.push_recorded_cmd_for!(
    st.cb_slot_from_ptr(cb), st.REC_OP_SET_SCISSOR,
    (x.to_u64 | (y.to_u64 << 32_u64)), (w.to_u64 | (ht.to_u64 << 32_u64)), 0_u64, 0_u64, 0_u64
  )
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_scissor_with_count(cb: RawPtr, cnt: UInt32, p_scs: RawPtr)
  live_vk_cmd_set_scissor(cb, 0_u32, cnt, p_scs)
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_vertex_buffers(cb: RawPtr, first: UInt32, cnt: UInt32, p_bufs: RawPtr, p_offs: RawPtr)
  return if cnt == 0_u32 || Ffi.null?(p_bufs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for i in 0...cnt.to_i64
    bh = Mem.volatile_read_u64(Ffi.ptr_add(p_bufs, i * 8))
    bo = if Ffi.null?(p_offs) then 0_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_offs, i * 8)) end
    st.push_recorded_cmd_for!(s, st.REC_OP_BIND_VTX_BUF, (first + i.to_u32).to_u64, bh, bo, 0_u64, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_index_buffer(cb: RawPtr, buf_h: UInt64, offset: UInt64, idx_type: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_BIND_IDX_BUF, buf_h, offset, idx_type.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_index_buffer2(cb: RawPtr, buf_h: UInt64, offset: UInt64, _size: UInt64, idx_type: UInt32)
  live_vk_cmd_bind_index_buffer(cb, buf_h, offset, idx_type)
end

#[extern_c(no_unwind)]
def live_vk_get_rendering_area_granularity(_dev: RawPtr, _p_info: RawPtr, p_gran: RawPtr)
  return if Ffi.null?(p_gran)
  Mem.volatile_write_u32(p_gran, 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_gran, 4), 1_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_descriptor_set_layout_support(_dev: RawPtr, _p_ci: RawPtr, p_support: RawPtr)
  return if Ffi.null?(p_support)
  ptr_sz = Mem.size_of[RawPtr]()
  off = vko.vk_chain_payload_offset(ptr_sz)
  pnext_off = vko.vk_pnext_offset(ptr_sz)
  Mem.volatile_write_u32(Ffi.ptr_add(p_support, off), 1_u32)
  mut cur_u64 = if ptr_sz == 4_u64
    Mem.volatile_read_u32(Ffi.ptr_add(p_support, pnext_off)).to_u64
  else
    Mem.volatile_read_u64(Ffi.ptr_add(p_support, pnext_off))
  end
  for _depth in 0...vko.VK_MAX_PNEXT_DEPTH
    break if cur_u64 == 0_u64
    node = trusted(reason: "walk VkDescriptorSetLayoutSupport pNext chain") do ffi.u64_to_ptr(cur_u64) end
    if Mem.volatile_read_u32(node) == vko.VK_STYPE_DSL_VAR_COUNT_SUPPORT
      Mem.volatile_write_u32(Ffi.ptr_add(node, off), 65536_u32)
    end
    cur_u64 = if ptr_sz == 4_u64
      Mem.volatile_read_u32(Ffi.ptr_add(node, pnext_off)).to_u64
    else
      Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
  end
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_pipeline(cb: RawPtr, bind_point: UInt32, pipeline: UInt64)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_BIND_PIPELINE, bind_point.to_u64, pipeline, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_update_buffer(cb: RawPtr, dst_buf: UInt64, dst_off: UInt64, data_sz: UInt64, p_data: RawPtr)
  return if dst_buf == 0_u64 || data_sz == 0_u64 || data_sz > 65536_u64 || (data_sz % 4_u64) != 0_u64 || Ffi.null?(p_data)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  b_idx = st.find_buf_slot(dst_buf)
  mem_h = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
  stage_off = st.stash_update_buf_bytes!(p_data, data_sz.to_u32)
  if stage_off < 131072_u32
    st.push_recorded_cmd_for!(s, st.REC_OP_UPDATE_BUFFER, dst_buf, mem_h, dst_off, data_sz, stage_off.to_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_dispatch_indirect(cb: RawPtr, buf_h: UInt64, offset: UInt64)
  return if buf_h == 0_u64
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DISPATCH_INDIRECT, buf_h, offset, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_descriptor_sets(
  cb: RawPtr, bind_point: UInt32, layout: UInt64, first_set: UInt32, set_cnt: UInt32, p_sets: RawPtr, dyn_cnt: UInt32, p_dyns: RawPtr
)
  return if set_cnt == 0_u32 || Ffi.null?(p_sets)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  mut dyn_packed: UInt64 = 0_u64
  if dyn_cnt > 0_u32 && !Ffi.null?(p_dyns)
    safe_dc = if dyn_cnt > 32_u32 then 32_u32 else dyn_cnt end
    dyn_off = st.stash_push_constants!(p_dyns, safe_dc * 4_u32)
    if dyn_off < st.PUSH_CONST_STAGE_CAP.to_u32
      dyn_packed = safe_dc.to_u64 | (dyn_off.to_u64 << 32_u64)
    end
  end
  for si in 0...set_cnt.to_i64
    ds_h = Mem.volatile_read_u64(Ffi.ptr_add(p_sets, si * 8))
    per_set_dyn = if si == 0 then dyn_packed else 0_u64 end
    st.push_recorded_cmd_for!(s, st.REC_OP_BIND_DESC_SET, bind_point.to_u64, (first_set + si.to_u32).to_u64, layout, ds_h, per_set_dyn)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_push_constants(cb: RawPtr, layout: UInt64, stages: UInt32, offset: UInt32, size: UInt32, p_vals: RawPtr)
  return if size == 0_u32 || Ffi.null?(p_vals)
  st.acquire_lock!
  buf_off = st.stash_push_constants!(p_vals, size)
  if buf_off < st.PUSH_CONST_STAGE_CAP.to_u32
    st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_PUSH_CONSTANTS, layout, stages.to_u64, offset.to_u64, size.to_u64, buf_off.to_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw(cb: RawPtr, vtx_cnt: UInt32, inst_cnt: UInt32, first_vtx: UInt32, first_inst: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DRAW, vtx_cnt.to_u64, inst_cnt.to_u64, first_vtx.to_u64, first_inst.to_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw_indexed(cb: RawPtr, idx_cnt: UInt32, inst_cnt: UInt32, first_idx: UInt32, vtx_off: Int32, first_inst: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DRAW_INDEXED, idx_cnt.to_u64, inst_cnt.to_u64, first_idx.to_u64, vtx_off.to_u32.to_u64, first_inst.to_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_dispatch(cb: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DISPATCH, gx.to_u64, gy.to_u64, gz.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_reset_query_pool(cb: RawPtr, qp_h: UInt64, first: UInt32, count: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_RESET_QP, qp_h, first.to_u64, count.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_write_timestamp(cb: RawPtr, stage: UInt32, qp_h: UInt64, query: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_WRITE_TS, qp_h, stage.to_u64, query.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_write_timestamp2(cb: RawPtr, stage: UInt64, qp_h: UInt64, query: UInt32)
  live_vk_cmd_write_timestamp(cb, stage.to_u32, qp_h, query)
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_event(cb: RawPtr, ev_h: UInt64, stage: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_EVENT, ev_h, stage.to_u64, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_reset_event(cb: RawPtr, ev_h: UInt64, stage: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_RESET_EVENT, ev_h, stage.to_u64, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_wait_events(cb: RawPtr, ev_cnt: UInt32, p_evs: RawPtr, src_st: UInt32, dst_st: UInt32, _mc: UInt32, _pm: RawPtr, _bc: UInt32, _pb: RawPtr, _ic: UInt32, _pi: RawPtr)
  return if ev_cnt == 0_u32 || Ffi.null?(p_evs)
  st.acquire_lock!
  s = st.cb_slot_from_ptr(cb)
  for i in 0...ev_cnt.to_i64
    ev_h = Mem.volatile_read_u64(Ffi.ptr_add(p_evs, i * 8))
    st.push_recorded_cmd_for!(s, st.REC_OP_WAIT_EVENT, ev_h, src_st.to_u64, dst_st.to_u64, 0_u64, 0_u64)
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_event2(cb: RawPtr, ev_h: UInt64, _p_dep: RawPtr)
  live_vk_cmd_set_event(cb, ev_h, 0x10000_u32)
end

#[extern_c(no_unwind)]
def live_vk_cmd_reset_event2(cb: RawPtr, ev_h: UInt64, stage_mask: UInt64)
  st_u32 = if stage_mask.to_u32 == 0_u32 then 0x10000_u32 else stage_mask.to_u32 end
  live_vk_cmd_reset_event(cb, ev_h, st_u32)
end

#[extern_c(no_unwind)]
def live_vk_cmd_wait_events2(cb: RawPtr, ev_cnt: UInt32, p_evs: RawPtr, _p_deps: RawPtr)
  live_vk_cmd_wait_events(cb, ev_cnt, p_evs, 0x10000_u32, 0x10000_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 0_u32, Ffi.null)
end

#[extern_c(no_unwind)]
def live_vk_cmd_begin_query(cb: RawPtr, qp_h: UInt64, query: UInt32, flags: UInt32)
  return if qp_h == 0_u64
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_BEGIN_END_QUERY, qp_h, query.to_u64, (flags & 0x7FFFFFFF_u32).to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_end_query(cb: RawPtr, qp_h: UInt64, query: UInt32)
  return if qp_h == 0_u64
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_BEGIN_END_QUERY, qp_h, query.to_u64, 0x80000000_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_execute_commands(cb: RawPtr, sec_cnt: UInt32, p_sec_cbs: RawPtr)
  return if sec_cnt == 0_u32 || Ffi.null?(p_sec_cbs)
  st.acquire_lock!
  pri_slot = st.cb_slot_from_ptr(cb)
  safe_cnt = if sec_cnt > 64_u32 then 64_u32 else sec_cnt end
  for i in 0...safe_cnt.to_i64
    sec_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_sec_cbs, i * 8))
    if sec_u64 != 0_u64
      sec_slot = st.cb_slot_from_ptr(trusted(reason: "decode secondary VkCommandBuffer handle") do ffi.u64_to_ptr(sec_u64) end)
      st.copy_cb_cmds_into!(sec_slot, pri_slot)
    end
  end
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw_indirect(cb: RawPtr, buf_h: UInt64, offset: UInt64, draw_cnt: UInt32, stride: UInt32)
  return if buf_h == 0_u64 || draw_cnt == 0_u32
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DRAW_INDIRECT, buf_h, offset, draw_cnt.to_u64, stride.to_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw_indexed_indirect(cb: RawPtr, buf_h: UInt64, offset: UInt64, draw_cnt: UInt32, stride: UInt32)
  return if buf_h == 0_u64 || draw_cnt == 0_u32
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_DRAW_INDEXED_INDIRECT, buf_h, offset, draw_cnt.to_u64, stride.to_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_depth_bias(cb: RawPtr, const_f: Float32, clamp_f: Float32, slope_f: Float32)
  c_bits = const_f.to_bits
  cl_bits = clamp_f.to_bits
  s_bits = slope_f.to_bits
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_DEPTH_BIAS, c_bits.to_u64, cl_bits.to_u64, s_bits.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_blend_constants(cb: RawPtr, p_consts: RawPtr)
  return if Ffi.null?(p_consts)
  c0 = Mem.volatile_read_u32(Ffi.ptr_add(p_consts, vko.VK_CLEAR_VAL_OFF_C0))
  c1 = Mem.volatile_read_u32(Ffi.ptr_add(p_consts, vko.VK_CLEAR_VAL_OFF_C1))
  c2 = Mem.volatile_read_u32(Ffi.ptr_add(p_consts, vko.VK_CLEAR_VAL_OFF_C2))
  c3 = Mem.volatile_read_u32(Ffi.ptr_add(p_consts, vko.VK_CLEAR_VAL_OFF_C3))
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_BLEND_CONSTANTS, (c0.to_u64 | (c1.to_u64 << 32_u64)), (c2.to_u64 | (c3.to_u64 << 32_u64)), 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_stencil_compare_mask(cb: RawPtr, face: UInt32, mask: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_STENCIL_MASK_REF, 0_u64, face.to_u64, mask.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_stencil_write_mask(cb: RawPtr, face: UInt32, mask: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_STENCIL_MASK_REF, 1_u64, face.to_u64, mask.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_stencil_reference(cb: RawPtr, face: UInt32, ref_val: UInt32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_STENCIL_MASK_REF, 2_u64, face.to_u64, ref_val.to_u64, 0_u64, 0_u64)
  st.release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_set_line_width(cb: RawPtr, width_f: Float32)
  st.acquire_lock!
  st.push_recorded_cmd_for!(st.cb_slot_from_ptr(cb), st.REC_OP_SET_LINE_WIDTH, width_f.to_bits.to_u64, 0_u64, 0_u64, 0_u64, 0_u64)
  st.release_lock!
end

# ============================================================================
# 2. HCMD Stream Materialization, QueueSubmit[2] & Queue/DeviceWaitIdle
# ============================================================================

def replay_staged_cmd_extra!(mut rec: cmd.CmdRecorder, e: st.StagedCmdEntry)
  opk = e.op_kind
  if opk == st.REC_OP_CLEAR_COLOR_IMG
    _ = rec.clear_color_image!(e.a0, e.a1.to_u32, e.a2.to_u32, (e.a2 >> 32_u64).to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32)
  elsif opk == st.REC_OP_BEGIN_RP
    _ = rec.begin_render_pass!(e.a0, e.a1, e.a2.to_u32, (e.a2 >> 32_u64).to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32, (e.a4 >> 32_u64).to_u32)
  elsif opk == st.REC_OP_END_RP
    _ = rec.end_render_pass!
  elsif opk == st.REC_OP_SET_VIEWPORT
    _ = rec.set_viewport_raw!(e.a0.to_u32, (e.a0 >> 32_u64).to_u32, e.a1.to_u32, (e.a1 >> 32_u64).to_u32, e.a2.to_u32, (e.a2 >> 32_u64).to_u32)
  elsif opk == st.REC_OP_SET_SCISSOR
    _ = rec.set_scissor_raw!(e.a0.to_u32, (e.a0 >> 32_u64).to_u32, e.a1.to_u32, (e.a1 >> 32_u64).to_u32)
  elsif opk == st.REC_OP_BIND_VTX_BUF
    _ = rec.bind_vertex_buffer!(e.a0.to_u32, e.a1, e.a2)
  elsif opk == st.REC_OP_BIND_IDX_BUF
    _ = rec.bind_index_buffer!(e.a0, e.a1, e.a2.to_u32)
  elsif opk == st.REC_OP_RESET_QP
    _ = rec.reset_query_pool!(e.a0, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_WRITE_TS
    _ = rec.write_timestamp_replay!(e.a0, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_SET_EVENT
    _ = rec.set_event!(e.a0, e.a1.to_u32)
  elsif opk == st.REC_OP_RESET_EVENT
    _ = rec.reset_event!(e.a0, e.a1.to_u32)
  elsif opk == st.REC_OP_WAIT_EVENT
    _ = rec.wait_event!(e.a0, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_UPDATE_BUFFER
    ub_bytes = st.read_update_buf_slice(e.a4.to_u32, e.a3.to_u32)
    _ = rec.update_buffer!(e.a0, e.a1, e.a2, ub_bytes)
  elsif opk == st.REC_OP_DISPATCH_INDIRECT
    _ = rec.dispatch_indirect!(e.a0, e.a1)
  elsif opk == st.REC_OP_BEGIN_END_QUERY
    _ = rec.begin_end_query!(e.a0, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_DRAW_INDIRECT
    _ = rec.draw_indirect!(e.a0, e.a1, e.a2.to_u32, e.a3.to_u32)
  elsif opk == st.REC_OP_DRAW_INDEXED_INDIRECT
    _ = rec.draw_indexed_indirect!(e.a0, e.a1, e.a2.to_u32, e.a3.to_u32)
  elsif opk == st.REC_OP_SET_DEPTH_BIAS
    _ = rec.set_depth_bias!(e.a0.to_u32, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_SET_BLEND_CONSTANTS
    _ = rec.set_blend_constants!(e.a0.to_u32, (e.a0 >> 32_u64).to_u32, e.a1.to_u32, (e.a1 >> 32_u64).to_u32)
  elsif opk == st.REC_OP_SET_STENCIL_MASK_REF
    _ = rec.set_stencil_mask_ref!(e.a0.to_u32, e.a1.to_u32, e.a2.to_u32)
  elsif opk == st.REC_OP_SET_LINE_WIDTH
    _ = rec.set_line_width!(e.a0.to_u32)
  elsif opk == st.REC_OP_EXT_RECORD
    ext_bytes = st.read_ext_cmd_slice(e.a1.to_u32, e.a2.to_u32)
    _ = rec.push_raw_hcmd_record!(e.a0.to_u16, ext_bytes.as_bytes, e.a3, e.a4)
  end
end

def replay_cb_into_hcmd_bytes(cb_slot: Int64) -> Option[Array[UInt8]]
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  _ = rec.begin!(0_u16)
  cnt = st.cmd_ring_count_for(cb_slot)
  for ci in 0...cnt.to_i64
    e = st.read_cmd_ring_entry_for(cb_slot, ci)
    opk = e.op_kind
    if opk == st.REC_OP_FILL_BUFFER
      _ = rec.fill_buffer!(e.a0, e.a1, e.a2, e.a3, e.a4.to_u32)
    elsif opk == st.REC_OP_COPY_BUFFER
      b_idx = st.find_buf_slot(e.a1)
      dst_mem = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
      _ = rec.copy_buffer!(e.a0, e.a1, dst_mem, e.a2, e.a3, e.a4)
    elsif opk == st.REC_OP_BIND_PIPELINE
      _ = rec.bind_pipeline!(e.a0.to_u32, e.a1)
    elsif opk == st.REC_OP_BIND_DESC_SET
      dcnt = e.a4.to_u32
      if dcnt > 0_u32 && dcnt <= 32_u32
        doff = (e.a4 >> 32_u64).to_u32
        raw_d = st.read_push_constants_slice(doff, dcnt * 4_u32)
        mut dyns = Array[UInt32].with_capacity(dcnt.to_size)
        for di in 0...dcnt.to_i64
          if (di.to_u64 + 1_u64) * 4_u64 <= raw_d.size.to_u64
            dyns.push!(endian.read_le_u32(raw_d.as_bytes, di.to_u64 * 4_u64))
          end
        end
        _ = rec.bind_descriptor_sets_dyn!(e.a0.to_u32, e.a1.to_u32, e.a2, e.a3, dyns)
      else
        _ = rec.bind_descriptor_sets!(e.a0.to_u32, e.a1.to_u32, e.a2, e.a3)
      end
    elsif opk == st.REC_OP_PUSH_CONSTANTS
      pc_bytes = st.read_push_constants_slice(e.a4.to_u32, e.a3.to_u32)
      _ = rec.push_constants!(e.a0, e.a1.to_u32, e.a2.to_u32, pc_bytes.as_bytes)
    elsif opk == st.REC_OP_DRAW
      _ = rec.draw!(e.a0.to_u32, e.a1.to_u32, e.a2.to_u32, e.a3.to_u32)
    elsif opk == st.REC_OP_DRAW_INDEXED
      _ = rec.draw_indexed!(e.a0.to_u32, e.a1.to_u32, e.a2.to_u32, e.a3.to_u32.to_i32, e.a4.to_u32)
    elsif opk == st.REC_OP_DISPATCH
      _ = rec.dispatch!(e.a0.to_u32, e.a1.to_u32, e.a2.to_u32)
    elsif opk == st.REC_OP_BARRIER_GLOBAL
      _ = rec.pipeline_barrier_global!(e.a0.to_u32, (e.a0 >> 32_u64).to_u32, e.a1.to_u32, (e.a1 >> 32_u64).to_u32)
    elsif opk == st.REC_OP_BARRIER_IMAGE
      _ = rec.pipeline_barrier_image!(e.a0.to_u32, (e.a0 >> 32_u64).to_u32, e.a1.to_u32, (e.a1 >> 32_u64).to_u32, e.a2, e.a3.to_u32, e.a4.to_u32)
    elsif opk == st.REC_OP_COPY_BUF_TO_IMG
      _ = rec.copy_buffer_to_image!(e.a0, e.a1, e.a2.to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32)
    elsif opk == st.REC_OP_COPY_IMG_TO_BUF
      b_idx = st.find_buf_slot(e.a1)
      dst_mem = if b_idx >= 0 then st.buf_slot_mem(b_idx) else 0_u64 end
      _ = rec.copy_image_to_buffer!(e.a0, e.a1, dst_mem, e.a2.to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32)
    elsif opk == st.REC_OP_COPY_IMG
      _ = rec.copy_image!(e.a0, e.a1, e.a2.to_u32, (e.a2 >> 32_u64).to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32)
    elsif opk == st.REC_OP_BLIT_IMG
      _ = rec.blit_image!(e.a0, e.a1, e.a2.to_u32, (e.a2 >> 32_u64).to_u32, e.a3.to_u32, (e.a3 >> 32_u64).to_u32, e.a4.to_u32, (e.a4 >> 32_u64).to_u32, 1_u32, 0_u32)
    else
      replay_staged_cmd_extra!(mut rec, e)
    end
  end
  match rec.end_recording!
    when Ok(hcmd) then Some(hcmd)
    when Err(_)   then None
  end
end

struct ParsedSubmitSems
  w_sems: Array[UInt64]
  w_vals: Array[UInt64]
  w_stgs: Array[UInt64]
  s_sems: Array[UInt64]
  s_vals: Array[UInt64]
  s_stgs: Array[UInt64]
end

def parse_vk_submit_info_sems(sp: RawPtr, off: Int64, pnext_off: Int64) -> ParsedSubmitSems
  mut tl_w_cnt: UInt32 = 0_u32
  mut tl_w_ptr: UInt64 = 0_u64
  mut tl_s_cnt: UInt32 = 0_u32
  mut tl_s_ptr: UInt64 = 0_u64
  mut cur_pn = Mem.volatile_read_u64(Ffi.ptr_add(sp, pnext_off))
  for _d in 0...vko.VK_MAX_PNEXT_DEPTH
    break if cur_pn == 0_u64
    node = trusted(reason: "walk VkSubmitInfo.pNext") do ffi.u64_to_ptr(cur_pn) end
    if Mem.volatile_read_u32(node) == vko.VK_STYPE_TIMELINE_SEM_SUBMIT_INFO
      tl_w_cnt = Mem.volatile_read_u32(Ffi.ptr_add(node, off + vko.VK_TL_SUBMIT_OFF_WAIT_CNT))
      tl_w_ptr = Mem.volatile_read_u64(Ffi.ptr_add(node, off + vko.VK_TL_SUBMIT_OFF_PWAIT_VALS))
      tl_s_cnt = Mem.volatile_read_u32(Ffi.ptr_add(node, off + vko.VK_TL_SUBMIT_OFF_SIG_CNT))
      tl_s_ptr = Mem.volatile_read_u64(Ffi.ptr_add(node, off + vko.VK_TL_SUBMIT_OFF_PSIG_VALS))
      break
    end
    cur_pn = Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
  end
  wcnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_WAIT_CNT))
  p_ws_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_PWAIT_SEMS))
  p_wst_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_PWAIT_STAGES))
  mut w_sems = Array[UInt64].new
  mut w_vals = Array[UInt64].new
  mut w_stgs = Array[UInt64].new
  if wcnt > 0_u32 && p_ws_u64 != 0_u64
    p_ws = trusted(reason: "read VkSubmitInfo.pWaitSemaphores") do ffi.u64_to_ptr(p_ws_u64) end
    safe_w = if wcnt > 64_u32 then 64_u32 else wcnt end
    for wi in 0...safe_w.to_i64
      w_sems.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_ws, wi * 8)))
      wv = if wi.to_u32 < tl_w_cnt && tl_w_ptr != 0_u64
        trusted(reason: "read timeline wait value") do Mem.volatile_read_u64(Ffi.ptr_add(ffi.u64_to_ptr(tl_w_ptr), wi * 8)) end
      else 0_u64 end
      wst = if p_wst_u64 != 0_u64
        trusted(reason: "read wait dst stage mask") do Mem.volatile_read_u32(Ffi.ptr_add(ffi.u64_to_ptr(p_wst_u64), wi * 4)).to_u64 end
      else 0x10000_u64 end
      w_vals.push!(wv); w_stgs.push!(wst)
    end
  end
  scnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_SIG_CNT))
  p_ss_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_PSIG_SEMS))
  mut s_sems = Array[UInt64].new
  mut s_vals = Array[UInt64].new
  mut s_stgs = Array[UInt64].new
  if scnt > 0_u32 && p_ss_u64 != 0_u64
    p_ss = trusted(reason: "read VkSubmitInfo.pSignalSemaphores") do ffi.u64_to_ptr(p_ss_u64) end
    safe_s = if scnt > 64_u32 then 64_u32 else scnt end
    for ssi in 0...safe_s.to_i64
      s_sems.push!(Mem.volatile_read_u64(Ffi.ptr_add(p_ss, ssi * 8)))
      sv = if ssi.to_u32 < tl_s_cnt && tl_s_ptr != 0_u64
        trusted(reason: "read timeline signal value") do Mem.volatile_read_u64(Ffi.ptr_add(ffi.u64_to_ptr(tl_s_ptr), ssi * 8)) end
      else 0_u64 end
      s_vals.push!(sv); s_stgs.push!(0x10000_u64)
    end
  end
  ParsedSubmitSems.new(w_sems: w_sems, w_vals: w_vals, w_stgs: w_stgs, s_sems: s_sems, s_vals: s_vals, s_stgs: s_stgs)
end

#[extern_c(no_unwind)]
def live_vk_queue_submit(queue: RawPtr, submit_cnt: UInt32, p_submits: RawPtr, fence_h: UInt64) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    qf_idx = st.queue_family_from_ptr(queue)
    q_idx = st.queue_index_from_ptr(queue)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    pnext_off = vko.vk_pnext_offset(Mem.size_of[RawPtr]())
    if submit_cnt == 0_u32
      if fence_h != 0_u64
        empty_u64 = Array[UInt64].new
        empty_streams = Array[Array[UInt8]].new
        match vks.encode_queue_submit2_full_req(qf_idx, q_idx, fence_h, 1_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_streams)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    elsif Ffi.null?(p_submits)
      last_s = st.last_cb_slot
      if st.cmd_ring_count_for(last_s) > 0_u32
        cmem.flush_all_coherent_shadows_locked!
        st.mark_gpu_pending_readback!(true)
      end
      if hcmd = replay_cb_into_hcmd_bytes(last_s)
        match vks.encode_queue_submit2_req(qf_idx, q_idx, fence_h, 1_u64, hcmd.as_bytes)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    else
      mut flushed_any = false
      for si in 0...submit_cnt.to_i64
        sp = Ffi.ptr_add(p_submits, si * vko.VK_SUBMIT_INFO_STRIDE)
        sems = parse_vk_submit_info_sems(sp, off, pnext_off)
        cb_cnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_CB_CNT))
        p_cbs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT_OFF_PCBS))
        mut streams = Array[Array[UInt8]].new
        if cb_cnt > 0_u32 && p_cbs_u64 != 0_u64
          p_cbs = trusted(reason: "read VkSubmitInfo.pCommandBuffers") do ffi.u64_to_ptr(p_cbs_u64) end
          safe_cb = if cb_cnt > 64_u32 then 64_u32 else cb_cnt end
          for cbi in 0...safe_cb.to_i64
            cb_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_cbs, cbi * 8))
            slot = if cb_u64 != 0_u64
              st.cb_slot_from_ptr(trusted(reason: "convert CB handle u64 to RawPtr") do ffi.u64_to_ptr(cb_u64) end)
            else 0 end
            if st.cmd_ring_count_for(slot) > 0_u32 && !flushed_any
              cmem.flush_all_coherent_shadows_locked!
              st.mark_gpu_pending_readback!(true)
              flushed_any = true
            end
            if hcmd = replay_cb_into_hcmd_bytes(slot)
              streams.push!(hcmd)
            end
          end
        end
        sub_fence = if si + 1 == submit_cnt.to_i64 then fence_h else 0_u64 end
        match vks.encode_queue_submit2_full_req(qf_idx, q_idx, sub_fence, 1_u64, sems.w_sems, sems.w_vals, sems.w_stgs, sems.s_sems, sems.s_vals, sems.s_stgs, streams)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_queue_submit2(queue: RawPtr, submit_cnt: UInt32, p_submits: RawPtr, fence_h: UInt64) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  if dev_ctx != 0_u64
    qf_idx = st.queue_family_from_ptr(queue)
    q_idx = st.queue_index_from_ptr(queue)
    off = vko.vk_chain_payload_offset(Mem.size_of[RawPtr]())
    if submit_cnt == 0_u32
      if fence_h != 0_u64
        empty_u64 = Array[UInt64].new
        empty_streams = Array[Array[UInt8]].new
        match vks.encode_queue_submit2_full_req(qf_idx, q_idx, fence_h, 1_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_u64, empty_streams)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    elsif Ffi.null?(p_submits)
      last_s = st.last_cb_slot
      if st.cmd_ring_count_for(last_s) > 0_u32
        cmem.flush_all_coherent_shadows_locked!
        st.mark_gpu_pending_readback!(true)
      end
      if hcmd = replay_cb_into_hcmd_bytes(last_s)
        match vks.encode_queue_submit2_req(qf_idx, q_idx, fence_h, 1_u64, hcmd.as_bytes)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    else
      mut flushed_any = false
      for si in 0...submit_cnt.to_i64
        sp = Ffi.ptr_add(p_submits, si * vko.VK_SUBMIT2_INFO_STRIDE)
        wcnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_WAIT_CNT))
        pw_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_PWAIT_INFOS))
        mut w_sems = Array[UInt64].new
        mut w_vals = Array[UInt64].new
        mut w_stgs = Array[UInt64].new
        if wcnt > 0_u32 && pw_u64 != 0_u64
          pw = trusted(reason: "read VkSubmitInfo2.pWaitSemaphoreInfos") do ffi.u64_to_ptr(pw_u64) end
          safe_w = if wcnt > 64_u32 then 64_u32 else wcnt end
          for wi in 0...safe_w.to_i64
            ep = Ffi.ptr_add(pw, wi * vko.VK_SEM_SUBMIT_INFO_STRIDE)
            w_sems.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_SEM)))
            w_vals.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_VAL)))
            w_stgs.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_STAGE)))
          end
        end
        scnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_SIG_CNT))
        ps_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_PSIG_INFOS))
        mut s_sems = Array[UInt64].new
        mut s_vals = Array[UInt64].new
        mut s_stgs = Array[UInt64].new
        if scnt > 0_u32 && ps_u64 != 0_u64
          ps = trusted(reason: "read VkSubmitInfo2.pSignalSemaphoreInfos") do ffi.u64_to_ptr(ps_u64) end
          safe_s = if scnt > 64_u32 then 64_u32 else scnt end
          for ssi in 0...safe_s.to_i64
            ep = Ffi.ptr_add(ps, ssi * vko.VK_SEM_SUBMIT_INFO_STRIDE)
            s_sems.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_SEM)))
            s_vals.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_VAL)))
            s_stgs.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_SEM_SUBMIT_OFF_STAGE)))
          end
        end
        cb_cnt = Mem.volatile_read_u32(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_CB_CNT))
        pcb_u64 = Mem.volatile_read_u64(Ffi.ptr_add(sp, off + vko.VK_SUBMIT2_OFF_PCB_INFOS))
        mut streams = Array[Array[UInt8]].new
        if cb_cnt > 0_u32 && pcb_u64 != 0_u64
          pcb = trusted(reason: "read VkSubmitInfo2.pCommandBufferInfos") do ffi.u64_to_ptr(pcb_u64) end
          safe_cb = if cb_cnt > 64_u32 then 64_u32 else cb_cnt end
          for cbi in 0...safe_cb.to_i64
            ep = Ffi.ptr_add(pcb, cbi * vko.VK_CB_SUBMIT_INFO_STRIDE)
            cb_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ep, off + vko.VK_CB_SUBMIT_OFF_CB))
            slot = if cb_u64 != 0_u64
              st.cb_slot_from_ptr(trusted(reason: "convert SubmitInfo2 CB handle") do ffi.u64_to_ptr(cb_u64) end)
            else 0 end
            if st.cmd_ring_count_for(slot) > 0_u32
              if !flushed_any
                cmem.flush_all_coherent_shadows_locked!
                st.mark_gpu_pending_readback!(true)
                flushed_any = true
              end
            end
            if hcmd = replay_cb_into_hcmd_bytes(slot)
              streams.push!(hcmd)
            end
          end
        end
        sub_fence = if si + 1 == submit_cnt.to_i64 then fence_h else 0_u64 end
        match vks.encode_queue_submit2_full_req(qf_idx, q_idx, sub_fence, 1_u64, w_sems, w_vals, w_stgs, s_sems, s_vals, s_stgs, streams)
          when Ok(sreq) then _ = st.live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      end
    end
  end
  st.release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_queue_wait_idle(_queue: RawPtr) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut rc = sc.VK_SUCCESS
  if st.live_connected?
    empty = Array[UInt8].new
    match st.live_call_rpc!(op.OP_VK_QUEUE_WAIT_IDLE, dev_ctx, empty.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(r)  then rc = r
          when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
        end
      when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
    end
    if rc == sc.VK_SUCCESS
      cmem.invalidate_all_coherent_shadows_locked!
    end
  end
  st.release_lock!
  rc
end

#[extern_c(no_unwind)]
def live_vk_device_wait_idle(_dev: RawPtr) -> Int32
  st.acquire_lock!
  dev_ctx = st.dev_ctx_id
  mut rc = sc.VK_SUCCESS
  if st.live_connected?
    empty = Array[UInt8].new
    match st.live_call_rpc!(op.OP_VK_DEVICE_WAIT_IDLE, dev_ctx, empty.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(r)  then rc = r
          when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
        end
      when Err(_) then rc = sc.VK_ERROR_DEVICE_LOST
    end
    if rc == sc.VK_SUCCESS
      cmem.invalidate_all_coherent_shadows_locked!
    end
  end
  st.release_lock!
  rc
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
def live_vk_get_format_properties(_phys: RawPtr, fmt: Int32, p_props: RawPtr)
  return if Ffi.null?(p_props)
  st.fill_snapshot_format_props(fmt, p_props, Ffi.null, 0)
end

#[extern_c(no_unwind)]
def live_vk_get_format_properties2(_phys: RawPtr, fmt: Int32, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  ptr_sz = Mem.size_of[RawPtr]()
  off = vko.vk_chain_payload_offset(ptr_sz)
  pnext_off = vko.vk_pnext_offset(ptr_sz)
  mut p_props3 = Ffi.null
  mut cur_u64 = if ptr_sz == 4_u64
    Mem.volatile_read_u32(Ffi.ptr_add(p_props2, pnext_off)).to_u64
  else
    Mem.volatile_read_u64(Ffi.ptr_add(p_props2, pnext_off))
  end
  for _depth in 0...vko.VK_MAX_PNEXT_DEPTH
    break if cur_u64 == 0_u64
    node = trusted(reason: "walk VkFormatProperties2 pNext chain for VkFormatProperties3") do ffi.u64_to_ptr(cur_u64) end
    if Mem.volatile_read_u32(node) == vko.VK_STYPE_FORMAT_PROPERTIES_3
      p_props3 = node
      break
    end
    cur_u64 = if ptr_sz == 4_u64
      Mem.volatile_read_u32(Ffi.ptr_add(node, pnext_off)).to_u64
    else
      Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
  end
  st.fill_snapshot_format_props(fmt, Ffi.ptr_add(p_props2, off), p_props3, off)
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
  if st.cstr_eq?(p_name, "vkAllocateCommandBuffers") then return Ffi.ptr_add(live_vk_allocate_command_buffers, 0)
  elsif st.cstr_eq?(p_name, "vkBeginCommandBuffer") then return Ffi.ptr_add(live_vk_begin_command_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkResetCommandBuffer") then return Ffi.ptr_add(live_vk_reset_command_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkEndCommandBuffer") then return Ffi.ptr_add(live_vk_end_command_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdFillBuffer") then return Ffi.ptr_add(live_vk_cmd_fill_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdUpdateBuffer") then return Ffi.ptr_add(live_vk_cmd_update_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyBuffer") then return Ffi.ptr_add(live_vk_cmd_copy_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyBuffer2") || st.cstr_eq?(p_name, "vkCmdCopyBuffer2KHR") then return Ffi.ptr_add(live_vk_cmd_copy_buffer2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyBufferToImage") then return Ffi.ptr_add(live_vk_cmd_copy_buf_to_img, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyBufferToImage2") || st.cstr_eq?(p_name, "vkCmdCopyBufferToImage2KHR") then return Ffi.ptr_add(live_vk_cmd_copy_buf_to_img2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyImageToBuffer") then return Ffi.ptr_add(live_vk_cmd_copy_img_to_buf, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyImageToBuffer2") || st.cstr_eq?(p_name, "vkCmdCopyImageToBuffer2KHR") then return Ffi.ptr_add(live_vk_cmd_copy_img_to_buf2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyImage") then return Ffi.ptr_add(live_vk_cmd_copy_image, 0)
  elsif st.cstr_eq?(p_name, "vkCmdCopyImage2") || st.cstr_eq?(p_name, "vkCmdCopyImage2KHR") then return Ffi.ptr_add(live_vk_cmd_copy_image2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBlitImage") then return Ffi.ptr_add(live_vk_cmd_blit_image, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBlitImage2") || st.cstr_eq?(p_name, "vkCmdBlitImage2KHR") then return Ffi.ptr_add(live_vk_cmd_blit_image2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdClearColorImage") then return Ffi.ptr_add(live_vk_cmd_clear_color_image, 0)
  elsif st.cstr_eq?(p_name, "vkCmdPipelineBarrier") then return Ffi.ptr_add(live_vk_cmd_pipeline_barrier, 0)
  elsif st.cstr_eq?(p_name, "vkCmdPipelineBarrier2") || st.cstr_eq?(p_name, "vkCmdPipelineBarrier2KHR") then return Ffi.ptr_add(live_vk_cmd_pipeline_barrier2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBeginRenderPass") || st.cstr_eq?(p_name, "vkCmdBeginRenderPass2") || st.cstr_eq?(p_name, "vkCmdBeginRenderPass2KHR") then return Ffi.ptr_add(live_vk_cmd_begin_render_pass, 0)
  elsif st.cstr_eq?(p_name, "vkCmdEndRenderPass") || st.cstr_eq?(p_name, "vkCmdEndRenderPass2") || st.cstr_eq?(p_name, "vkCmdEndRenderPass2KHR") then return Ffi.ptr_add(live_vk_cmd_end_render_pass, 0)
  elsif st.cstr_eq?(p_name, "vkCmdExecuteCommands") then return Ffi.ptr_add(live_vk_cmd_execute_commands, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetViewport") then return Ffi.ptr_add(live_vk_cmd_set_viewport, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetViewportWithCount") || st.cstr_eq?(p_name, "vkCmdSetViewportWithCountEXT") then return Ffi.ptr_add(live_vk_cmd_set_viewport_with_count, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetScissor") then return Ffi.ptr_add(live_vk_cmd_set_scissor, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetScissorWithCount") || st.cstr_eq?(p_name, "vkCmdSetScissorWithCountEXT") then return Ffi.ptr_add(live_vk_cmd_set_scissor_with_count, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetDepthBias") then return Ffi.ptr_add(live_vk_cmd_set_depth_bias, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetBlendConstants") then return Ffi.ptr_add(live_vk_cmd_set_blend_constants, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetStencilCompareMask") then return Ffi.ptr_add(live_vk_cmd_set_stencil_compare_mask, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetStencilWriteMask") then return Ffi.ptr_add(live_vk_cmd_set_stencil_write_mask, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetStencilReference") then return Ffi.ptr_add(live_vk_cmd_set_stencil_reference, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetLineWidth") then return Ffi.ptr_add(live_vk_cmd_set_line_width, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindVertexBuffers") then return Ffi.ptr_add(live_vk_cmd_bind_vertex_buffers, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindIndexBuffer") then return Ffi.ptr_add(live_vk_cmd_bind_index_buffer, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindIndexBuffer2") || st.cstr_eq?(p_name, "vkCmdBindIndexBuffer2KHR") then return Ffi.ptr_add(live_vk_cmd_bind_index_buffer2, 0)
  elsif st.cstr_eq?(p_name, "vkGetRenderAreaGranularity") || st.cstr_eq?(p_name, "vkGetRenderingAreaGranularity") || st.cstr_eq?(p_name, "vkGetRenderingAreaGranularityKHR") then return Ffi.ptr_add(live_vk_get_rendering_area_granularity, 0)
  elsif st.cstr_eq?(p_name, "vkGetDescriptorSetLayoutSupport") || st.cstr_eq?(p_name, "vkGetDescriptorSetLayoutSupportKHR") then return Ffi.ptr_add(live_vk_get_descriptor_set_layout_support, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindPipeline") then return Ffi.ptr_add(live_vk_cmd_bind_pipeline, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBindDescriptorSets") then return Ffi.ptr_add(live_vk_cmd_bind_descriptor_sets, 0)
  elsif st.cstr_eq?(p_name, "vkCmdPushConstants") then return Ffi.ptr_add(live_vk_cmd_push_constants, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDraw") then return Ffi.ptr_add(live_vk_cmd_draw, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDrawIndexed") then return Ffi.ptr_add(live_vk_cmd_draw_indexed, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDrawIndirect") then return Ffi.ptr_add(live_vk_cmd_draw_indirect, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDrawIndexedIndirect") then return Ffi.ptr_add(live_vk_cmd_draw_indexed_indirect, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDispatch") then return Ffi.ptr_add(live_vk_cmd_dispatch, 0)
  elsif st.cstr_eq?(p_name, "vkCmdDispatchIndirect") then return Ffi.ptr_add(live_vk_cmd_dispatch_indirect, 0)
  elsif st.cstr_eq?(p_name, "vkCmdResetQueryPool") then return Ffi.ptr_add(live_vk_cmd_reset_query_pool, 0)
  elsif st.cstr_eq?(p_name, "vkCmdBeginQuery") then return Ffi.ptr_add(live_vk_cmd_begin_query, 0)
  elsif st.cstr_eq?(p_name, "vkCmdEndQuery") then return Ffi.ptr_add(live_vk_cmd_end_query, 0)
  elsif st.cstr_eq?(p_name, "vkCmdWriteTimestamp") then return Ffi.ptr_add(live_vk_cmd_write_timestamp, 0)
  elsif st.cstr_eq?(p_name, "vkCmdWriteTimestamp2") || st.cstr_eq?(p_name, "vkCmdWriteTimestamp2KHR") then return Ffi.ptr_add(live_vk_cmd_write_timestamp2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetEvent") then return Ffi.ptr_add(live_vk_cmd_set_event, 0)
  elsif st.cstr_eq?(p_name, "vkCmdSetEvent2") || st.cstr_eq?(p_name, "vkCmdSetEvent2KHR") then return Ffi.ptr_add(live_vk_cmd_set_event2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdResetEvent") then return Ffi.ptr_add(live_vk_cmd_reset_event, 0)
  elsif st.cstr_eq?(p_name, "vkCmdResetEvent2") || st.cstr_eq?(p_name, "vkCmdResetEvent2KHR") then return Ffi.ptr_add(live_vk_cmd_reset_event2, 0)
  elsif st.cstr_eq?(p_name, "vkCmdWaitEvents") then return Ffi.ptr_add(live_vk_cmd_wait_events, 0)
  elsif st.cstr_eq?(p_name, "vkCmdWaitEvents2") || st.cstr_eq?(p_name, "vkCmdWaitEvents2KHR") then return Ffi.ptr_add(live_vk_cmd_wait_events2, 0)
  elsif st.cstr_eq?(p_name, "vkQueueSubmit") then return Ffi.ptr_add(live_vk_queue_submit, 0)
  elsif st.cstr_eq?(p_name, "vkQueueSubmit2") || st.cstr_eq?(p_name, "vkQueueSubmit2KHR") then return Ffi.ptr_add(live_vk_queue_submit2, 0)
  elsif st.cstr_eq?(p_name, "vkQueueWaitIdle") then return Ffi.ptr_add(live_vk_queue_wait_idle, 0)
  elsif st.cstr_eq?(p_name, "vkDeviceWaitIdle") then return Ffi.ptr_add(live_vk_device_wait_idle, 0)
  elsif st.cstr_eq?(p_name, "vkCreateCommandPool") then return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif st.cstr_eq?(p_name, "vkDestroyCommandPool") then return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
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
  elsif st.cstr_eq?(p_name, "vkGetBufferOpaqueCaptureAddress") ||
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
