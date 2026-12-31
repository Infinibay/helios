# Helios D3D12 UMD — Concrete WDDM 2.0 DDI Device, Queue, Heap, Resource & Descriptor Runtime
# Owns:    HeapAlloc-backed Heaps/Resources/Descriptors, CreateContextVirtualCb queue binding,
#          MapHeap readback, CheckFormatSupport, CheckResourceAllocationInfo, CheckSubresourceInfo.

module HeliosUmd12DdiRuntime
freestanding

import abi_types as uabi
import caps_formats as caps

extern_spec("kernel32", link: "kernel32", allocator: :none, cc: :system)
  def get_process_heap -> RawPtr as "GetProcessHeap"
  def heap_alloc(borrows heap: RawPtr, flags: UInt32, bytes: RawPtr) -> returns_owned RawPtr as "HeapAlloc"
  def heap_free(borrows heap: RawPtr, flags: UInt32, consumes mem: RawPtr) -> Int32 as "HeapFree"
end

pub const MAX_RECORDED_CMDS: UInt32 = 64_u32

# D3D12DDI_CORELAYER_DEVICECALLBACKS_0003 slot indices
const UM_CB_CREATE_CONTEXT_VIRTUAL: Int64 = 4
const UM_CB_DESTROY_CONTEXT: Int64 = 5

static mut G_NEXT_GPUVA: UInt64 = 0x0001_0000_0000_u64
static mut G_NEXT_DESC_GPUVA: UInt64 = 0x0002_0000_0000_u64

# ============================================================================
# 1. Exact #[repr(C)] Runtime Object Layouts (Stored in Runtime Private Blocks)
# ============================================================================

#[repr(C)]
pub struct Umd12Device
  h_rt_device: RawPtr
  p_kt_callbacks: RawPtr
  p_um_callbacks: RawPtr
  shm_session: RawPtr
  iface_ver: UInt32
  build_ver: UInt32
end

#[repr(C)]
pub struct Umd12Queue
  dev_ptr: RawPtr
  h_rt_queue: RawPtr
  kmd_ctx: RawPtr
  node_mask: UInt32
end

#[repr(C)]
pub struct Umd12DescHeap
  base_ptr: RawPtr
  gpu_base: UInt64
  num_descs: UInt32
  heap_type: UInt32
end

#[repr(C)]
pub struct Umd12Heap
  backing_ptr: RawPtr
  byte_size: UInt64
  gpuva_base: UInt64
end

#[repr(C)]
pub struct Umd12Resource
  heap_ptr: RawPtr
  backing_ptr: RawPtr
  byte_size: UInt64
  gpuva: UInt64
  res_type: UInt32
  width: UInt32
  height: UInt32
  format: UInt32
  row_pitch: UInt32
  bpp: UInt32
end

#[repr(C)]
pub struct Umd12CmdRecord
  op: UInt32
  rgba: UInt32
  dst_res: RawPtr
  src_res: RawPtr
  dst_off: UInt64
  src_off: UInt64
  dst_pitch: UInt32
  src_pitch: UInt32
  width: UInt32
  height: UInt32
  bpp: UInt32
  dst_x: UInt32
  dst_y: UInt32
  src_x: UInt32
  src_y: UInt32
  copy_bytes: UInt64
end

#[repr(C)]
pub struct Umd12CmdList
  dev_ptr: RawPtr
  cmds_ptr: RawPtr
  cmd_count: UInt32
  cmd_cap: UInt32
  closed: UInt32
end

#[repr(C)]
struct D3dddiCbCreateContextVirtual
  node_ordinal: UInt32
  engine_affinity: UInt32
  flags: UInt32
  p_priv_data: RawPtr
  priv_data_size: UInt32
  h_context: RawPtr
end

#[repr(C)]
struct D3dddiCbDestroyContext
  h_context: RawPtr
end

# ============================================================================
# 2. Width-Safe Pointer, HeapAlloc & Memory Helpers
# ============================================================================

pub trusted def write_ptr_at(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(dst, Mem.volatile_read_u32(Mem.addr_of(v)))
  else
    Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(v)))
  end
end

pub trusted def read_ptr_at(src: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(src)
  if Mem.size_of[RawPtr]() == 4_u64
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u32(src).to_i64)
  else
    Ffi.ptr_add(Ffi.null, Mem.volatile_read_u64(src).to_i64)
  end
end

pub trusted def alloc_win_zeroed(bytes: UInt64) -> RawPtr
  sz = if bytes == 0_u64 then 64_u64 else bytes end
  heap = kernel32.get_process_heap()
  return Ffi.null if Ffi.null?(heap)
  kernel32.heap_alloc(heap, 8_u32, Ffi.ptr_add(Ffi.null, sz.to_i64))
end

pub trusted def free_win_mem(mem: RawPtr)
  return if Ffi.null?(mem)
  heap = kernel32.get_process_heap()
  if !Ffi.null?(heap)
    _ = kernel32.heap_free(heap, 0_u32, mem)
  end
end

pub trusted def zero_mem(dst: RawPtr, bytes: UInt64)
  return if Ffi.null?(dst)
  mut i: UInt64 = 0_u64
  while i < bytes
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), 0_u8)
    i += 1_u64
  end
end

pub trusted def copy_mem(dst: RawPtr, src: RawPtr, bytes: UInt64)
  return if Ffi.null?(dst) || Ffi.null?(src)
  mut i: UInt64 = 0_u64
  while i + 4_u64 <= bytes
    v = Mem.volatile_read_u32(Ffi.ptr_add(src, i.to_i64))
    Mem.volatile_write_u32(Ffi.ptr_add(dst, i.to_i64), v)
    i += 4_u64
  end
  while i < bytes
    b = Mem.volatile_read_u8(Ffi.ptr_add(src, i.to_i64))
    Mem.volatile_write_u8(Ffi.ptr_add(dst, i.to_i64), b)
    i += 1_u64
  end
end

def alloc_gpuva(size_bytes: UInt64) -> UInt64
  aligned = if size_bytes < 65536_u64 then 65536_u64 else ((size_bytes + 65535_u64) / 65536_u64) * 65536_u64 end
  trusted(reason: "allocate monotonic 64KiB-aligned GPUVA for D3D12 heap/resource") do
    va = G_NEXT_GPUVA
    G_NEXT_GPUVA = va + aligned
    va
  end
end

# ============================================================================
# 3. Core Device DDI Callbacks (Queue, CmdList, Descriptors)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def dev_check_format_support(_hdev: RawPtr, dxgi_fmt: UInt32, p_sup: RawPtr)
  if !Ffi.null?(p_sup)
    Mem.volatile_write_u32(p_sup, caps.d3d12_ddi_format_support_flags(dxgi_fmt))
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_check_msaa_levels(
  _hdev: RawPtr, _dxgi_fmt: UInt32, sample_cnt: UInt32, _flags: UInt32, p_num: RawPtr
)
  if !Ffi.null?(p_num)
    Mem.volatile_write_u32(p_num, if sample_cnt == 1_u32 then 1_u32 else 0_u32 end)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_private_queue_size(_hdev: RawPtr, _p_arg: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, Mem.size_of[Umd12Queue]().to_i64)
end

# Slot 27: CreateCommandQueue — binds real WDDM 2.0 KMD context via pfnCreateContextVirtualCb!
#[extern_c(no_unwind, system)]
pub trusted def dev_create_command_queue(hdev: RawPtr, p_arg: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(hdev) || Ffi.null?(p_arg)
  ps = Mem.size_of[RawPtr]().to_i64
  h_drv_q = read_ptr_at(p_arg)
  h_rt_q = read_ptr_at(Ffi.ptr_add(p_arg, ps))
  node_mask = Mem.volatile_read_u32(Ffi.ptr_add(p_arg, 2 * ps + 4))
  return uabi.E_INVALIDARG if Ffi.null?(h_drv_q)
  zero_mem(h_drv_q, Mem.size_of[Umd12Queue]())
  write_ptr_at(Ffi.ptr_add(h_drv_q, Mem.offset_of[Umd12Queue, :dev_ptr]().to_i64), hdev)
  write_ptr_at(Ffi.ptr_add(h_drv_q, Mem.offset_of[Umd12Queue, :h_rt_queue]().to_i64), h_rt_q)
  Mem.volatile_write_u32(Ffi.ptr_add(h_drv_q, Mem.offset_of[Umd12Queue, :node_mask]().to_i64), node_mask)

  p_um = read_ptr_at(Ffi.ptr_add(hdev, Mem.offset_of[Umd12Device, :p_um_callbacks]().to_i64))
  if !Ffi.null?(p_um) && !Ffi.null?(h_rt_q)
    pfn_ccv = read_ptr_at(Ffi.ptr_add(p_um, UM_CB_CREATE_CONTEXT_VIRTUAL * ps))
    if !Ffi.null?(pfn_ccv)
      mut ctx_arg = D3dddiCbCreateContextVirtual.new(
        node_ordinal: 0_u32,
        engine_affinity: if node_mask != 0_u32 then node_mask else 1_u32 end,
        flags: 0_u32,
        p_priv_data: Ffi.null,
        priv_data_size: 0_u32,
        h_context: Ffi.null
      )
      hr = Ffi.call_system[Int32](pfn_ccv, h_rt_q, Mem.addr_of(ctx_arg))
      if hr >= 0_i32
        write_ptr_at(Ffi.ptr_add(h_drv_q, Mem.offset_of[Umd12Queue, :kmd_ctx]().to_i64), ctx_arg.h_context)
      end
    end
  end
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_command_queue(hdev: RawPtr, h_q: RawPtr)
  return if Ffi.null?(hdev) || Ffi.null?(h_q)
  h_rt_q = read_ptr_at(Ffi.ptr_add(h_q, Mem.offset_of[Umd12Queue, :h_rt_queue]().to_i64))
  kmd_ctx = read_ptr_at(Ffi.ptr_add(h_q, Mem.offset_of[Umd12Queue, :kmd_ctx]().to_i64))
  p_um = read_ptr_at(Ffi.ptr_add(hdev, Mem.offset_of[Umd12Device, :p_um_callbacks]().to_i64))
  if !Ffi.null?(p_um) && !Ffi.null?(h_rt_q) && !Ffi.null?(kmd_ctx)
    ps = Mem.size_of[RawPtr]().to_i64
    pfn_dc = read_ptr_at(Ffi.ptr_add(p_um, UM_CB_DESTROY_CONTEXT * ps))
    if !Ffi.null?(pfn_dc)
      mut dctx = D3dddiCbDestroyContext.new(h_context: kmd_ctx)
      _ = Ffi.call_system[Int32](pfn_dc, h_rt_q, Mem.addr_of(dctx))
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_private_cmd_list_size(_hdev: RawPtr, _p_arg: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, Mem.size_of[Umd12CmdList]().to_i64)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_create_command_list(hdev: RawPtr, p_arg: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_arg)
  h_drv_cl = read_ptr_at(p_arg)
  return uabi.E_INVALIDARG if Ffi.null?(h_drv_cl)
  zero_mem(h_drv_cl, Mem.size_of[Umd12CmdList]())
  buf = alloc_win_zeroed(MAX_RECORDED_CMDS.to_u64 * Mem.size_of[Umd12CmdRecord]())
  return uabi.E_OUTOFMEMORY if Ffi.null?(buf)
  write_ptr_at(Ffi.ptr_add(h_drv_cl, Mem.offset_of[Umd12CmdList, :dev_ptr]().to_i64), hdev)
  write_ptr_at(Ffi.ptr_add(h_drv_cl, Mem.offset_of[Umd12CmdList, :cmds_ptr]().to_i64), buf)
  Mem.volatile_write_u32(Ffi.ptr_add(h_drv_cl, Mem.offset_of[Umd12CmdList, :cmd_count]().to_i64), 0_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(h_drv_cl, Mem.offset_of[Umd12CmdList, :cmd_cap]().to_i64), MAX_RECORDED_CMDS)
  Mem.volatile_write_u32(Ffi.ptr_add(h_drv_cl, Mem.offset_of[Umd12CmdList, :closed]().to_i64), 0_u32)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_command_list(_hdev: RawPtr, h_cl: RawPtr)
  return if Ffi.null?(h_cl)
  buf = read_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[Umd12CmdList, :cmds_ptr]().to_i64))
  free_win_mem(buf)
  write_ptr_at(Ffi.ptr_add(h_cl, Mem.offset_of[Umd12CmdList, :cmds_ptr]().to_i64), Ffi.null)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_private_desc_heap_size(_hdev: RawPtr, _p_arg: RawPtr) -> RawPtr
  Ffi.ptr_add(Ffi.null, Mem.size_of[Umd12DescHeap]().to_i64)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_create_desc_heap(_hdev: RawPtr, p_arg: RawPtr, h_dh: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(p_arg) || Ffi.null?(h_dh)
  htype = Mem.volatile_read_u32(p_arg)
  ndesc = Mem.volatile_read_u32(Ffi.ptr_add(p_arg, 4))
  cnt = if ndesc == 0_u32 then 1_u32 else ndesc end
  arr = alloc_win_zeroed(cnt.to_u64 * 32_u64)
  return uabi.E_OUTOFMEMORY if Ffi.null?(arr)
  gbase = trusted(reason: "allocate monotonic descriptor heap GPUVA base") do
    g = G_NEXT_DESC_GPUVA
    G_NEXT_DESC_GPUVA = g + cnt.to_u64 * 32_u64 + 4096_u64
    g
  end
  write_ptr_at(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :base_ptr]().to_i64), arr)
  Mem.volatile_write_u64(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :gpu_base]().to_i64), gbase)
  Mem.volatile_write_u32(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :num_descs]().to_i64), cnt)
  Mem.volatile_write_u32(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :heap_type]().to_i64), htype)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_desc_heap(_hdev: RawPtr, h_dh: RawPtr)
  return if Ffi.null?(h_dh)
  arr = read_ptr_at(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :base_ptr]().to_i64))
  free_win_mem(arr)
  write_ptr_at(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :base_ptr]().to_i64), Ffi.null)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_get_desc_size(_hdev: RawPtr, _htype: UInt32) -> UInt32
  32_u32
end

#[extern_c(no_unwind, system)]
pub trusted def dev_get_cpu_desc_start(_hdev: RawPtr, h_dh: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(h_dh)
  read_ptr_at(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :base_ptr]().to_i64))
end

#[extern_c(no_unwind, system)]
pub trusted def dev_get_gpu_desc_start(_hdev: RawPtr, h_dh: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(h_dh)
  Mem.volatile_read_u64(Ffi.ptr_add(h_dh, Mem.offset_of[Umd12DescHeap, :gpu_base]().to_i64))
end

#[extern_c(no_unwind, system)]
pub trusted def dev_create_rtv(_hdev: RawPtr, p_rtv: RawPtr, dst_cpu: RawPtr)
  return if Ffi.null?(p_rtv) || Ffi.null?(dst_cpu)
  ps = Mem.size_of[RawPtr]().to_i64
  h_res = read_ptr_at(p_rtv)
  fmt = Mem.volatile_read_u32(Ffi.ptr_add(p_rtv, ps))
  write_ptr_at(dst_cpu, h_res)
  Mem.volatile_write_u32(Ffi.ptr_add(dst_cpu, 8), fmt)
end

# ============================================================================
# 4. Heaps, Resources, MapHeap, MakeResident & Allocation Info
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def dev_calc_heap_res_sizes(
  _hdev: RawPtr, p_heap: RawPtr, p_res: RawPtr
) -> uabi.D3D12DDI_HEAP_AND_RESOURCE_SIZES
  hsz = if !Ffi.null?(p_heap) then Ffi.ptr_add(Ffi.null, Mem.size_of[Umd12Heap]().to_i64) else Ffi.null end
  rsz = if !Ffi.null?(p_res) then Ffi.ptr_add(Ffi.null, Mem.size_of[Umd12Resource]().to_i64) else Ffi.null end
  uabi.D3D12DDI_HEAP_AND_RESOURCE_SIZES.new(heap: hsz, resource: rsz)
end

def compute_res_layout_bytes(p_res: RawPtr) -> UInt64
  return 65536_u64 if Ffi.null?(p_res)
  trusted(reason: "read D3D12DDIARG_CREATERESOURCE_0003 dimensions at verified offsets") do
    rtype = Mem.volatile_read_u32(Ffi.ptr_add(p_res, 16))
    w = Mem.volatile_read_u64(Ffi.ptr_add(p_res, 24))
    h = Mem.volatile_read_u32(Ffi.ptr_add(p_res, 32)).to_u64
    fmt = Mem.volatile_read_u32(Ffi.ptr_add(p_res, 40))
    raw = if rtype == 1_u32
      if w == 0_u64 then 65536_u64 else w end
    else
      fp = caps.compute_copyable_footprint(0_u64, if w == 0_u64 then 1_u64 else w end, if h == 0_u64 then 1_u64 else h end, 1_u64, fmt)
      fp.total_bytes
    end
    ((raw + 65535_u64) / 65536_u64) * 65536_u64
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_create_heap_and_resource(
  _hdev: RawPtr, p_create_heap: RawPtr, h_heap: RawPtr, _h_rt_res: RawPtr,
  p_create_res: RawPtr, _p_clear_vals: RawPtr, h_res: RawPtr
) -> Int32
  mut backing: RawPtr = Ffi.null
  mut alloc_sz: UInt64 = 65536_u64
  mut gpuva: UInt64 = 0_u64

  if !Ffi.null?(p_create_heap) && !Ffi.null?(h_heap)
    hbytes = Mem.volatile_read_u64(p_create_heap)
    alloc_sz = if hbytes < 65536_u64 then 65536_u64 else hbytes end
    backing = alloc_win_zeroed(alloc_sz)
    return uabi.E_OUTOFMEMORY if Ffi.null?(backing)
    gpuva = alloc_gpuva(alloc_sz)
    write_ptr_at(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :backing_ptr]().to_i64), backing)
    Mem.volatile_write_u64(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :byte_size]().to_i64), alloc_sz)
    Mem.volatile_write_u64(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :gpuva_base]().to_i64), gpuva)
  elsif !Ffi.null?(h_heap)
    backing = read_ptr_at(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :backing_ptr]().to_i64))
    alloc_sz = Mem.volatile_read_u64(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :byte_size]().to_i64))
    gpuva = Mem.volatile_read_u64(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :gpuva_base]().to_i64))
  end

  if !Ffi.null?(p_create_res) && !Ffi.null?(h_res)
    rtype = Mem.volatile_read_u32(Ffi.ptr_add(p_create_res, 16))
    w = Mem.volatile_read_u64(Ffi.ptr_add(p_create_res, 24))
    h = Mem.volatile_read_u32(Ffi.ptr_add(p_create_res, 32))
    fmt = Mem.volatile_read_u32(Ffi.ptr_add(p_create_res, 40))
    bpp = if rtype == 1_u32 then 1_u32 else caps.dxgi_format_block_bytes(fmt).to_u32 end
    rpitch = if rtype == 1_u32
      w.to_u32
    else
      fp = caps.compute_copyable_footprint(0_u64, if w == 0_u64 then 1_u64 else w end, if h == 0_u32 then 1_u64 else h.to_u64 end, 1_u64, fmt)
      fp.row_pitch.to_u32
    end
    raw_off = Mem.volatile_read_u64(Ffi.ptr_add(p_create_res, 8))
    res_off = if raw_off < alloc_sz then raw_off else 0_u64 end
    eff_back = if !Ffi.null?(backing) then Ffi.ptr_add(backing, res_off.to_i64) else Ffi.null end
    eff_va = if gpuva != 0_u64 then gpuva + res_off else alloc_gpuva(compute_res_layout_bytes(p_create_res)) end
    eff_sz = if alloc_sz > res_off then alloc_sz - res_off else compute_res_layout_bytes(p_create_res) end

    write_ptr_at(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :heap_ptr]().to_i64), h_heap)
    write_ptr_at(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :backing_ptr]().to_i64), eff_back)
    Mem.volatile_write_u64(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :byte_size]().to_i64), eff_sz)
    Mem.volatile_write_u64(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :gpuva]().to_i64), eff_va)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :res_type]().to_i64), rtype)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :width]().to_i64), w.to_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :height]().to_i64), if h == 0_u32 then 1_u32 else h end)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :format]().to_i64), fmt)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :row_pitch]().to_i64), rpitch)
    Mem.volatile_write_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :bpp]().to_i64), bpp)
  end
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_destroy_heap_and_resource(_hdev: RawPtr, h_heap: RawPtr, _h_res: RawPtr)
  if !Ffi.null?(h_heap)
    backing = read_ptr_at(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :backing_ptr]().to_i64))
    free_win_mem(backing)
    write_ptr_at(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :backing_ptr]().to_i64), Ffi.null)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_map_heap(_hdev: RawPtr, h_heap: RawPtr, pp_data: RawPtr) -> Int32
  return uabi.E_INVALIDARG if Ffi.null?(h_heap) || Ffi.null?(pp_data)
  backing = read_ptr_at(Ffi.ptr_add(h_heap, Mem.offset_of[Umd12Heap, :backing_ptr]().to_i64))
  return uabi.E_OUTOFMEMORY if Ffi.null?(backing)
  write_ptr_at(pp_data, backing)
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_make_resident(_hdev: RawPtr, p_arg: RawPtr) -> Int32
  if !Ffi.null?(p_arg)
    ps = Mem.size_of[RawPtr]().to_i64
    p_fence = read_ptr_at(Ffi.ptr_add(p_arg, 5 * ps))
    if !Ffi.null?(p_fence)
      Mem.volatile_write_u64(p_fence, 0_u64)
    end
    Mem.volatile_write_u32(Ffi.ptr_add(p_arg, 6 * ps), 0_u32)
  end
  uabi.S_OK
end

#[extern_c(no_unwind, system)]
pub trusted def dev_check_res_va(_hdev: RawPtr, h_res: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(h_res)
  Mem.volatile_read_u64(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :gpuva]().to_i64))
end

#[extern_c(no_unwind, system)]
pub trusted def dev_check_res_alloc_info(
  _hdev: RawPtr, p_res: RawPtr, _opt_flags: UInt32, _align_restr: UInt64, _vis_mask: UInt32, p_out: RawPtr
)
  return if Ffi.null?(p_out)
  zero_mem(p_out, 56_u64)
  sz = compute_res_layout_bytes(p_res)
  Mem.volatile_write_u64(p_out, sz)
  Mem.volatile_write_u64(Ffi.ptr_add(p_out, 24), 65536_u64)
  Mem.volatile_write_u64(Ffi.ptr_add(p_out, 32), 1_u64)
  Mem.volatile_write_u64(Ffi.ptr_add(p_out, 40), 1_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(p_out, 48), 1_u32)
  Mem.volatile_write_u8(Ffi.ptr_add(p_out, 52), 0xFF_u8)
end

#[extern_c(no_unwind, system)]
pub trusted def dev_check_subres_info(_hdev: RawPtr, h_res: RawPtr, _subres: UInt32, p_out: RawPtr)
  return if Ffi.null?(p_out)
  zero_mem(p_out, 32_u64)
  if !Ffi.null?(h_res)
    rp = Mem.volatile_read_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :row_pitch]().to_i64)).to_u64
    hh = Mem.volatile_read_u32(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :height]().to_i64)).to_u64
    Mem.volatile_write_u64(Ffi.ptr_add(p_out, 8), rp)
    Mem.volatile_write_u64(Ffi.ptr_add(p_out, 16), rp * hh)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_check_existing_res_alloc_info(_hdev: RawPtr, h_res: RawPtr, p_out: RawPtr, p_halloc: RawPtr)
  if !Ffi.null?(p_out)
    zero_mem(p_out, 56_u64)
    sz = if !Ffi.null?(h_res) then Mem.volatile_read_u64(Ffi.ptr_add(h_res, Mem.offset_of[Umd12Resource, :byte_size]().to_i64)) else 65536_u64 end
    Mem.volatile_write_u64(p_out, sz)
    Mem.volatile_write_u64(Ffi.ptr_add(p_out, 24), 65536_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p_out, 32), 1_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p_out, 40), 1_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(p_out, 48), 1_u32)
    Mem.volatile_write_u8(Ffi.ptr_add(p_out, 52), 0xFF_u8)
  end
  if !Ffi.null?(p_halloc)
    Mem.volatile_write_u32(p_halloc, 0_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def dev_get_implicit_adapter_mask(_hdev: RawPtr) -> UInt32
  1_u32
end

#[extern_c(no_unwind, system)]
pub trusted def dev_query_node_map(_hdev: RawPtr, num_adapters: UInt32, p_map: RawPtr)
  return if Ffi.null?(p_map)
  mut i: UInt32 = 0_u32
  while i < num_adapters
    Mem.volatile_write_u32(Ffi.ptr_add(p_map, i.to_i64 * 4), i)
    i += 1_u32
  end
end
