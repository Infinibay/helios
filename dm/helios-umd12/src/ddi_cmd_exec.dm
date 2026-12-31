# Helios D3D12 UMD — Command List Recording, Queue Replay, Fence & DXGI Execution
# Owns:    ClearRenderTargetView, CopyTextureRegion, ResourceCopy, CopyBufferRegion recording,
#          synchronous ExecuteCommandLists replay onto HeapAlloc backing + SHM HCMD flush,
#          SignalFence/WaitForFence PhysicalAdapterMask, and DXGI Present1 (never OP_WSI_PRESENT).

module HeliosUmd12DdiCmdExec
freestanding

import abi_types as uabi
import caps_formats as caps
import shm_bridge as shmb
import ddi_runtime as rt

pub const CMD_OP_CLEAR_RTV: UInt32 = 1_u32
pub const CMD_OP_COPY_TEX_REGION: UInt32 = 2_u32
pub const CMD_OP_COPY_BUF_REGION: UInt32 = 3_u32
pub const CMD_OP_RESOURCE_COPY: UInt32 = 4_u32

static mut G_PRESENT_COUNT: UInt64 = 0_u64

trusted def pack_rgba_from_f32_ptr(p_color: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(p_color)
  caps.pack_rgba_unorm8_from_f32_bits(
    Mem.volatile_read_u32(p_color),
    Mem.volatile_read_u32(Ffi.ptr_add(p_color, 4)),
    Mem.volatile_read_u32(Ffi.ptr_add(p_color, 8)),
    Mem.volatile_read_u32(Ffi.ptr_add(p_color, 12))
  )
end

trusted def append_cmd_slot(h_cl: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(h_cl)
  buf = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmds_ptr]().to_i64))
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64))
  cap = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_cap]().to_i64))
  return Ffi.null if Ffi.null?(buf) || cnt >= cap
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
  Mem.volatile_write_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :rgba]().to_i64), pack_rgba_from_f32_ptr(p_color))
  rt.write_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64), h_res)
end

#[extern_c(no_unwind, system)]
pub trusted def cmd_copy_texture_region(
  h_cl: RawPtr,
  p_dst_place: RawPtr,
  dst_placed: uabi.D3D12DDIARG_PLACED_RESOURCE,
  dst_x: UInt32,
  dst_y: UInt32,
  _dst_z: UInt32,
  p_src_place: RawPtr,
  src_placed: uabi.D3D12DDIARG_PLACED_RESOURCE,
  p_src_box: RawPtr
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
    fmt_d = Mem.volatile_read_u32(dst_placed.p_layout)
    bpp_d = caps.dxgi_format_block_bytes(fmt_d).to_u32
    if bpp_d > 0_u32
      bpp = bpp_d
    end
    w_d = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, 4))
    h_d = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, 8))
    p_off: Int64 = if dst_placed.layout == 1_u32 then 16 else 28 end
    dp = Mem.volatile_read_u32(Ffi.ptr_add(dst_placed.p_layout, p_off))
    if dp > 0_u32
      dst_pitch = dp
    end
    if w == 0_u32 && w_d > 0_u32
      w = w_d
    end
    if h == 0_u32 && h_d > 0_u32
      h = h_d
    end
  end
  if dst_pitch == 0_u32
    dst_pitch = src_pitch
  end

  if (src_placed.layout == 1_u32 || src_placed.layout == 2_u32) && !Ffi.null?(src_placed.p_layout)
    p_off_s: Int64 = if src_placed.layout == 1_u32 then 16 else 28 end
    sp = Mem.volatile_read_u32(Ffi.ptr_add(src_placed.p_layout, p_off_s))
    if sp > 0_u32
      src_pitch = sp
    end
  end

  mut sx: UInt32 = 0_u32
  mut sy: UInt32 = 0_u32
  if !Ffi.null?(p_src_box)
    left = Mem.volatile_read_u32(p_src_box)
    top = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 4))
    right = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 12))
    bottom = Mem.volatile_read_u32(Ffi.ptr_add(p_src_box, 16))
    sx = left
    sy = top
    if right > left
      w = right - left
    end
    if bottom > top
      h = bottom - top
    end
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
  h_cl: RawPtr,
  dst: uabi.D3D12DDIARG_BUFFER_PLACEMENT,
  src: uabi.D3D12DDIARG_BUFFER_PLACEMENT,
  src_bytes: UInt64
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
  h_cl: RawPtr,
  dst_res: RawPtr,
  _dst_pad: UInt32,
  dst_off: UInt64,
  src_res: RawPtr,
  _src_pad: UInt32,
  src_off: UInt64,
  src_bytes: UInt64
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
# 2. Synchronous Replay, Queue Execution, Fence Signal & DXGI Present1
# ============================================================================

trusted def replay_cmd_record(slot: RawPtr)
  op = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :op]().to_i64))
  dst_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_res]().to_i64))
  return if Ffi.null?(dst_res)
  dst_back = rt.read_ptr_at(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :backing_ptr]().to_i64))
  dst_sz = Mem.volatile_read_u64(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
  return if Ffi.null?(dst_back) || dst_sz == 0_u64

  if op == CMD_OP_CLEAR_RTV
    rgba = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :rgba]().to_i64))
    w = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :width]().to_i64))
    h = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :height]().to_i64))
    rp = Mem.volatile_read_u32(Ffi.ptr_add(dst_res, Mem.offset_of[rt.Umd12Resource, :row_pitch]().to_i64))
    mut y: UInt32 = 0_u32
    while y < h
      row_off = y.to_u64 * rp.to_u64
      mut x: UInt32 = 0_u32
      while x < w
        px_off = row_off + x.to_u64 * 4_u64
        if px_off + 4_u64 <= dst_sz
          Mem.volatile_write_u32(Ffi.ptr_add(dst_back, px_off.to_i64), rgba)
        end
        x += 1_u32
      end
      y += 1_u32
    end
  elsif op == CMD_OP_COPY_TEX_REGION
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    src_back = rt.read_ptr_at(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :backing_ptr]().to_i64))
    src_sz = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
    return if Ffi.null?(src_back) || src_sz == 0_u64
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64))
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64))
    dp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_pitch]().to_i64)).to_u64
    sp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_pitch]().to_i64)).to_u64
    w = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :width]().to_i64)).to_u64
    h = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :height]().to_i64)).to_u64
    bpp = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :bpp]().to_i64)).to_u64
    dx = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_x]().to_i64)).to_u64
    dy = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_y]().to_i64)).to_u64
    sx = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_x]().to_i64)).to_u64
    sy = Mem.volatile_read_u32(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_y]().to_i64)).to_u64
    row_bytes = w * bpp
    mut y: UInt64 = 0_u64
    while y < h
      doff = dst_off + (dy + y) * dp + dx * bpp
      soff = src_off + (sy + y) * sp + sx * bpp
      if doff + row_bytes <= dst_sz && soff + row_bytes <= src_sz
        rt.copy_mem(Ffi.ptr_add(dst_back, doff.to_i64), Ffi.ptr_add(src_back, soff.to_i64), row_bytes)
      end
      y += 1_u64
    end
  elsif op == CMD_OP_COPY_BUF_REGION
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    src_back = rt.read_ptr_at(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :backing_ptr]().to_i64))
    src_sz = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :dst_off]().to_i64))
    src_off = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_off]().to_i64))
    n = Mem.volatile_read_u64(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :copy_bytes]().to_i64))
    if !Ffi.null?(src_back) && dst_off + n <= dst_sz && src_off + n <= src_sz
      rt.copy_mem(Ffi.ptr_add(dst_back, dst_off.to_i64), Ffi.ptr_add(src_back, src_off.to_i64), n)
    end
  elsif op == CMD_OP_RESOURCE_COPY
    src_res = rt.read_ptr_at(Ffi.ptr_add(slot, Mem.offset_of[rt.Umd12CmdRecord, :src_res]().to_i64))
    return if Ffi.null?(src_res)
    src_back = rt.read_ptr_at(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :backing_ptr]().to_i64))
    src_sz = Mem.volatile_read_u64(Ffi.ptr_add(src_res, Mem.offset_of[rt.Umd12Resource, :byte_size]().to_i64))
    n = if dst_sz < src_sz then dst_sz else src_sz end
    if !Ffi.null?(src_back) && n > 0_u64
      rt.copy_mem(dst_back, src_back, n)
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def queue_execute_command_lists(h_q: RawPtr, count: UInt32, p_lists: RawPtr)
  ps = Mem.size_of[RawPtr]().to_i64
  if !Ffi.null?(p_lists)
    mut i: UInt32 = 0_u32
    while i < count
      h_cl = rt.read_ptr_at(Ffi.ptr_add(p_lists, i.to_i64 * ps))
      if !Ffi.null?(h_cl)
        buf = rt.read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmds_ptr]().to_i64))
        ncmd = Mem.volatile_read_u32(Ffi.ptr_add(h_cl, Mem.offset_of[rt.Umd12CmdList, :cmd_count]().to_i64))
        if !Ffi.null?(buf)
          mut c: UInt32 = 0_u32
          while c < ncmd
            replay_cmd_record(Ffi.ptr_add(buf, (c.to_u64 * Mem.size_of[rt.Umd12CmdRecord]()).to_i64))
            c += 1_u32
          end
        end
      end
      i += 1_u32
    end
  end
  if !Ffi.null?(h_q) && count > 0_u32
    dev = rt.read_ptr_at(Ffi.ptr_add(h_q, Mem.offset_of[rt.Umd12Queue, :dev_ptr]().to_i64))
    if !Ffi.null?(dev)
      sess = rt.read_ptr_at(Ffi.ptr_add(dev, Mem.offset_of[rt.Umd12Device, :shm_session]().to_i64))
      if !Ffi.null?(sess)
        _ = shmb.umd12_submit_batch!(sess, 0_u32, 4_u32, 0_u64)
      end
    end
  end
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
  G_PRESENT_COUNT = G_PRESENT_COUNT + 1_u64
  if !Ffi.null?(p_args)
    dev = rt.read_ptr_at(p_args)
    if !Ffi.null?(dev)
      sess = rt.read_ptr_at(Ffi.ptr_add(dev, Mem.offset_of[rt.Umd12Device, :shm_session]().to_i64))
      if !Ffi.null?(sess)
        _ = shmb.umd12_submit_batch!(sess, 1_u32, 14_u32, 0x3_0001_u64)
      end
    end
  end
  uabi.S_OK
end
