# Helios D3D12 UMD — Real Host-GPU Command List Recording, Queue Execution & DXGI Present1
# Owns:    ClearRenderTargetView, SetPipelineState, RSSetViewports, RSSetScissorRects,
#          OMSetRenderTargets, IASetPrimitiveTopology, DrawInstanced, CopyTextureRegion,
#          ResourceCopy, CopyBufferRegion recording -> 100% real host RTX Vulkan 1.3 HCMD
#          execution in ExecuteCommandLists, SignalFence/WaitForFence, and DXGI Present1.
# Safety:  ZERO CPU pixel loops / fake clear fills / CPU resource copies!

module HeliosUmd12DdiCmdExec

import abi_types as uabi
import caps_formats as caps
import shm_bridge as shmb
import ddi_runtime as rt

pub const CMD_OP_CLEAR_RTV: UInt32 = 1_u32
pub const CMD_OP_COPY_TEX_REGION: UInt32 = 2_u32
pub const CMD_OP_COPY_BUF_REGION: UInt32 = 3_u32
pub const CMD_OP_RESOURCE_COPY: UInt32 = 4_u32
pub const CMD_OP_DRAW_INSTANCED: UInt32 = 5_u32

static mut G_PRESENT_COUNT: UInt64 = 0_u64

const MAX_CMD_RECORD_GROW_CAP: UInt32 = 4096_u32

trusted def copy_bytes_raw!(dst: RawPtr, src: RawPtr, bytes: UInt64)
  mut i: UInt64 = 0_u64
  while i < bytes
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), Mem.volatile_read_u8(Ffi.ptr_add(src, i.to_i64)))
    i += 1_u64
  end
end

trusted def append_cmd_slot(h_cl: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(h_cl)
  return Ffi.null if Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :closed]().to_i64)) != 0_u32
  mut buf = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmds_ptr]().to_i64))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64))
  cap = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_cap]().to_i64))
  return Ffi.null if Ffi.null?(buf)
  if cnt >= cap
    return Ffi.null if cap >= MAX_CMD_RECORD_GROW_CAP
    new_cap = if cap * 2_u32 > MAX_CMD_RECORD_GROW_CAP then MAX_CMD_RECORD_GROW_CAP else cap * 2_u32 end
    rec_sz = Mem.size_of[rt.Umd12CmdRecord]()
    nbuf = rt.alloc_win_zeroed(new_cap.to_u64 * rec_sz)
    return Ffi.null if Ffi.null?(nbuf)
    copy_bytes_raw!(nbuf, buf, cnt.to_u64 * rec_sz)
    rt.free_win_mem(buf)
    rt.write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmds_ptr]().to_i64), nbuf)
    Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_cap]().to_i64), new_cap)
    buf = nbuf
  end
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64), cnt + 1_u32)
  slot = Ffi.ptr_add(buf, (cnt.to_u64 * Mem.size_of[rt.Umd12CmdRecord]()).to_i64)
  rt.zero_mem(slot, Mem.size_of[rt.Umd12CmdRecord]())
  slot
end

# ============================================================================
# 1. Command List Recording Callbacks (Table 1: COMMAND_LIST_FUNCS_3D_0003)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def cmd_close(h_cl: RawPtr)
  return if Ffi.null?(h_cl)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :closed]().to_i64), 1_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_reset(h_cl: RawPtr, _p_arg: RawPtr)
  return if Ffi.null?(h_cl)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64), 0_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :closed]().to_i64), 0_u32)
  rt.write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_pso]().to_i64), Ffi.null)
  rt.write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_rtv_res]().to_i64), Ffi.null)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_ia_set_topology(h_cl: RawPtr, topo: UInt32)
  return if Ffi.null?(h_cl)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :topo]().to_i64), topo)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_rs_set_viewports(h_cl: RawPtr, num_vps: UInt32, p_vps: RawPtr)
  return if Ffi.null?(h_cl) || num_vps == 0_u32 || Ffi.null?(p_vps)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_x_b]().to_i64), Mem.volatile_read_u32(p_vps))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_y_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_vps, 4)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_w_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_vps, 8)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_h_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_vps, 12)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :min_d_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_vps, 16)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :max_d_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_vps, 20)))
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_rs_set_scissor_rects(h_cl: RawPtr, num_rects: UInt32, p_rects: RawPtr)
  return if Ffi.null?(h_cl) || num_rects == 0_u32 || Ffi.null?(p_rects)
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_l]().to_i64), Mem.volatile_read_u32(p_rects))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_t]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_rects, 4)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_r]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_rects, 8)))
  Mem.volatile_write_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_rects, 12)))
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_set_pipeline_state(h_cl: RawPtr, h_pso: RawPtr)
  return if Ffi.null?(h_cl)
  rt.write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_pso]().to_i64), h_pso)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_om_set_render_targets(
  h_cl: RawPtr, num_rtvs: UInt32, p_rtvs: RawPtr, _single_handle: Int32, _p_dsv: RawPtr
)
  return if Ffi.null?(h_cl)
  mut rtv_res: RawPtr = Ffi.null
  if num_rtvs > 0_u32 && !Ffi.null?(p_rtvs)
    # p_rtvs points to D3D12DDI_CPU_DESCRIPTOR_HANDLE[]; deref once to get slot ptr, twice to get h_res!
    cpu_handle = rt.read_ptr_at(p_rtvs)
    if !Ffi.null?(cpu_handle)
      rtv_res = rt.read_ptr_at(cpu_handle)
    end
  end
  rt.write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_rtv_res]().to_i64), rtv_res)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_draw_instanced(
  h_cl: RawPtr, vtx_cnt: UInt32, inst_cnt: UInt32, start_vtx: UInt32, start_inst: UInt32
)
  return if Ffi.null?(h_cl) || vtx_cnt == 0_u32 || inst_cnt == 0_u32
  pso = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_pso]().to_i64))
  rtv = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cur_rtv_res]().to_i64))
  return if Ffi.null?(pso) || Ffi.null?(rtv)
  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_DRAW_INSTANCED)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), rtv)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :pso_ptr]().to_i64), pso)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_x_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_x_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_y_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_y_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_w_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_w_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_h_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :vp_h_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :min_d_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :min_d_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :max_d_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :max_d_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_l]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_l]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_t]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_t]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_r]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_r]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_b]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :sc_b]().to_i64)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vtx_cnt]().to_i64), vtx_cnt)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :inst_cnt]().to_i64), inst_cnt)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :start_vtx]().to_i64), start_vtx)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :start_inst]().to_i64), start_inst)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_clear_rtv(
  h_cl: RawPtr, view_cpu: RawPtr, p_color: RawPtr, _num_rects: UInt32, _p_rects: RawPtr
)
  return if Ffi.null?(h_cl) || Ffi.null?(view_cpu) || Ffi.null?(p_color)
  h_res = rt.read_ptr_at(view_cpu)
  return if Ffi.null?(h_res)
  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_CLEAR_RTV)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c0]().to_i64), Mem.volatile_read_u32(p_color))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c1]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_color, 4)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c2]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_color, 8)))
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c3]().to_i64), Mem.volatile_read_u32(Ffi.ptr_add(p_color, 12)))
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), h_res)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_copy_texture_region(
  h_cl: RawPtr, p_dst_place: RawPtr, dst_placed: uabi.D3D12DDIARG_PLACED_RESOURCE,
  dst_x: UInt32, dst_y: UInt32, _dst_z: UInt32,
  p_src_place: RawPtr, src_placed: uabi.D3D12DDIARG_PLACED_RESOURCE, p_src_box: RawPtr
)
  return if Ffi.null?(h_cl) || Ffi.null?(p_dst_place) || Ffi.null?(p_src_place)
  dst_res = rt.read_ptr_at(p_dst_place)
  dst_off = Mem.volatile_read_u64(Ffi.ptr_add(p_dst_place, 8))
  src_res = rt.read_ptr_at(p_src_place)
  src_off = Mem.volatile_read_u64(Ffi.ptr_add(p_src_place, 8))
  return if Ffi.null?(dst_res) || Ffi.null?(src_res)

  mut w = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :width]().to_i64))
  mut h = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :height]().to_i64))
  mut src_pitch = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :row_pitch]().to_i64))
  mut dst_pitch = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :row_pitch]().to_i64))
  mut bpp = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :bpp]().to_i64))

  if (dst_placed.layout == 1_u32 || dst_placed.layout == 2_u32) && !Ffi.null?(dst_placed.p_layout)
    bpp_d = caps.dxgi_format_block_bytes(Mem.volatile_read_u32(dst_placed.p_layout)).to_u32
    if bpp_d > 0_u32 then bpp = bpp_d end
    w_d = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, 4))
    h_d = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, 8))
    p_off: Int64 = if dst_placed.layout == 1_u32 then 16 else 28 end
    dp = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, p_off))
    if dp > 0_u32 then dst_pitch = dp end
    if w == 0_u32 && w_d > 0_u32 then w = w_d end
    if h == 0_u32 && h_d > 0_u32 then h = h_d end
  end
  if dst_pitch == 0_u32 then dst_pitch = src_pitch end

  if (src_placed.layout == 1_u32 || src_placed.layout == 2_u32) && !Ffi.null?(src_placed.p_layout)
    p_off_s: Int64 = if src_placed.layout == 1_u32 then 16 else 28 end
    sp = Mem.volatile_read_u32(Ffi.ptr_add(src_placed.p_layout, p_off_s))
    if sp > 0_u32 then src_pitch = sp end
  end

  mut sx: UInt32 = 0_u32
  mut sy: UInt32 = 0_u32
  if !Ffi.null?(p_src_box)
    left = Mem.volatile_read_u32(p_src_box)
    top = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 4))
    right = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 12))
    bottom = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 16))
    sx = left; sy = top
    if right > left then w = right - left end
    if bottom > top then h = bottom - top end
  end

  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_COPY_TEX_REGION)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), dst_res)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64), src_res)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64), dst_off)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64), src_off)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_pitch]().to_i64), dst_pitch)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_pitch]().to_i64), src_pitch)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :width]().to_i64), w)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :height]().to_i64), h)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :bpp]().to_i64), if bpp == 0_u32 then 4_u32 else bpp end)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_x]().to_i64), dst_x)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_y]().to_i64), dst_y)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_x]().to_i64), sx)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_y]().to_i64), sy)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_resource_copy(h_cl: RawPtr, dst_res: RawPtr, src_res: RawPtr)
  return if Ffi.null?(h_cl) || Ffi.null?(dst_res) || Ffi.null?(src_res)
  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_RESOURCE_COPY)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), dst_res)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64), src_res)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_copy_buffer_region(
  h_cl: RawPtr, dst: uabi.D3D12DDIARG_BUFFER_PLACEMENT, src: uabi.D3D12DDIARG_BUFFER_PLACEMENT, src_bytes: UInt64
)
  return if Ffi.null?(h_cl) || Ffi.null?(dst.h_resource) || Ffi.null?(src.h_resource) || src_bytes == 0_u64
  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_COPY_BUF_REGION)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), dst.h_resource)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64), src.h_resource)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64), dst.offset)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64), src.offset)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :copy_bytes]().to_i64), src_bytes)
end

# Exact x86 __stdcall by-value 44B lowering for CopyBufferRegion (4 + 16 + 16 + 8 = 44B -> ret $0x2c)
#[extern_c(no_unwind, system)]
pub trusted def cmd_copy_buffer_region_x86(
  h_cl: RawPtr, dst_res: RawPtr, _dst_pad: UInt32, dst_off: UInt64,
  src_res: RawPtr, _src_pad: UInt32, src_off: UInt64, src_bytes: UInt64
)
  return if Ffi.null?(h_cl) || Ffi.null?(dst_res) || Ffi.null?(src_res) || src_bytes == 0_u64
  slot = append_cmd_slot(h_cl)
  return if Ffi.null?(slot)
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64), CMD_OP_COPY_BUF_REGION)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), dst_res)
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64), src_res)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64), dst_off)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64), src_off)
  Mem.volatile_write_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :copy_bytes]().to_i64), src_bytes)
end

# ============================================================================
# 2. Real Host-GPU HCMD Encoding & Queue Execution on Physical RTX A5000!
# ============================================================================

trusted def emit_gpu_cmd_record!(sess: RawPtr, slot: RawPtr)
  op = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64))
  dst_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64))
  return if Ffi.null?(dst_res)

  if op == CMD_OP_CLEAR_RTV
    img_h = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    old_lay = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
    c0 = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c0]().to_i64))
    c1 = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c1]().to_i64))
    c2 = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c2]().to_i64))
    c3 = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :c3]().to_i64))
    new_lay = shmb.umd12_gpu_clear_rtv!(sess, img_h, old_lay, c0, c1, c2, c3)
    Mem.volatile_write_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), new_lay)
  elsif op == CMD_OP_DRAW_INSTANCED
    pso = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :pso_ptr]().to_i64))
    return if Ffi.null?(pso)
    pipe_h = Mem.volatile_read_u64(Ffi.ptr_add(pso, Mem.offset_of[rt.Umd12Pso, :vk_pipe_h]().to_i64))
    img_h = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    iv_h = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_iv_h]().to_i64))
    old_lay = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
    rt_w = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :width]().to_i64))
    rt_h = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :height]().to_i64))
    new_lay = shmb.umd12_gpu_draw_instanced!(
      sess, pipe_h, img_h, iv_h, old_lay, rt_w, rt_h,
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_x_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_y_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_w_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vp_h_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :min_d_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :max_d_b]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_l]().to_i64)).to_i32,
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_t]().to_i64)).to_i32,
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_r]().to_i64)).to_i32,
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :sc_b]().to_i64)).to_i32,
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :vtx_cnt]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :inst_cnt]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :start_vtx]().to_i64)),
      Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :start_inst]().to_i64))
    )
    Mem.volatile_write_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), new_lay)
  elsif op == CMD_OP_COPY_TEX_REGION
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    s_img = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    s_buf = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
    d_img = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    d_buf = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64))
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64))
    dp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_pitch]().to_i64))
    sp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_pitch]().to_i64))
    w = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :width]().to_i64))
    h = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :height]().to_i64))
    bpp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :bpp]().to_i64))
    eff_bpp = if bpp == 0_u32 then 4_u32 else bpp end
    dx = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_x]().to_i64)).to_i32
    dy = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_y]().to_i64)).to_i32
    sx = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_x]().to_i64)).to_i32
    sy = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_y]().to_i64)).to_i32
    if s_img != 0_u64 && d_buf != 0_u64
      s_lay = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      row_texels = if dp >= w * eff_bpp then dp / eff_bpp else w end
      nl = shmb.umd12_gpu_copy_img_to_buf!(sess, s_img, s_lay, d_buf, dst_off, row_texels, sx, sy, w, h)
      Mem.volatile_write_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), nl)
    elsif s_buf != 0_u64 && d_img != 0_u64
      d_lay = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      row_texels = if sp >= w * eff_bpp then sp / eff_bpp else w end
      nl = shmb.umd12_gpu_copy_buf_to_img!(sess, s_buf, src_off, row_texels, d_img, d_lay, dx, dy, w, h)
      Mem.volatile_write_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), nl)
    elsif s_img != 0_u64 && d_img != 0_u64
      s_lay = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      d_lay = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      _ = shmb.umd12_gpu_copy_img!(sess, s_img, s_lay, d_img, d_lay, sx, sy, dx, dy, w, h)
      Mem.volatile_write_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), 6_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), 7_u32)
    end
  elsif op == CMD_OP_COPY_BUF_REGION
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    s_buf = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
    d_buf = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64))
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64))
    n = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :copy_bytes]().to_i64))
    _ = shmb.umd12_gpu_copy_buf!(sess, s_buf, d_buf, src_off, dst_off, n)
  elsif op == CMD_OP_RESOURCE_COPY
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    s_img = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    d_img = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_img_h]().to_i64))
    if s_img != 0_u64 && d_img != 0_u64
      w = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :width]().to_i64))
      h = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :height]().to_i64))
      s_lay = Mem.volatile_read_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      d_lay = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64))
      _ = shmb.umd12_gpu_copy_img!(sess, s_img, s_lay, d_img, d_lay, 0_i32, 0_i32, 0_i32, 0_i32, w, h)
      Mem.volatile_write_u32(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), 6_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_layout]().to_i64), 7_u32)
    else
      s_buf = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
      d_buf = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :vk_buf_h]().to_i64))
      ds = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
      ss = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
      _ = shmb.umd12_gpu_copy_buf!(sess, s_buf, d_buf, 0_u64, 0_u64, if ds < ss then ds else ss end)
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def queue_execute_command_lists(h_q: RawPtr, count: UInt32, p_lists: RawPtr)
  return if Ffi.null?(h_q) || count == 0_u32 || Ffi.null?(p_lists)
  dev = rt.read_ptr_at(Ffi.ptr_add(h_q, Mem.offset_of[rt.Umd12Queue, :dev_ptr]().to_i64))
  return if Ffi.null?(dev)
  sess = rt.dev_shm_session(dev)
  return if Ffi.null?(sess)

  ps = Mem.size_of[RawPtr]().to_i64
  mut i: UInt32 = 0_u32
  while i < count
    h_cl = rt.read_ptr_at(Ffi.ptr_add(p_lists, i.to_i64 * ps))
    if !Ffi.null?(h_cl)
      buf = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmds_ptr]().to_i64))
      ncmd = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64))
      if !Ffi.null?(buf)
        mut c: UInt32 = 0_u32
        while c < ncmd
          emit_gpu_cmd_record!(sess, Ffi.ptr_add(buf, (c.to_u64 * Mem.size_of[rt.Umd12CmdRecord]()).to_i64))
          c += 1_u32
        end
      end
    end
    i += 1_u32
  end
  _ = shmb.umd12_gpu_submit_and_wait!(sess)
end

# Exact match to live Win11 d3d10warp.dll (0x18020b6d0): PhysicalAdapterMask (+16) |= 0xFFFFFFFF!
#[extern_c(no_unwind, system)]
pub trusted def queue_fence_op(_h_q: RawPtr, p_fence_op: RawPtr)
  if !Ffi.null?(p_fence_op)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fence_op, 16), 0xFFFF_FFFF_u32)
  end
end

# Separate DXGI 1.4/1.6.1 DDI Present1 callback (NEVER emit OP_WSI_PRESENT; KMD owns HPRS!)
#[extern_c(no_unwind, system)]
pub trusted def dxgi_present1(p_args: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_args)
  G_PRESENT_COUNT = G_PRESENT_COUNT + 1_u64
  dev = rt.read_ptr_at(p_args)
  sess = rt.dev_shm_session(dev)
  if !Ffi.null?(sess)
    _ = shmb.umd12_submit_batch!(sess, 1_u32, 14_u32, 0x3_0001_u64)
  end
  uabi.S_OK
end
