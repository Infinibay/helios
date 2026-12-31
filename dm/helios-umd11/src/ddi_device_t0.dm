# Helios UMD11 — D3D11.1 Device Callbacks Tier 0 (Windows 11 DWM Boot & Core Rendering) (`no_alloc`)
# Owns:    Resource/View/Shader/State lifecycle, IA/VS/PS/OM binding, Y-flip Viewports, Clears,
#          Draws, Copy/Resolve/Discard, Flush/Flush1, CheckFormatSupport, MSAA, Counters, DestroyDevice
# Flow:    D3D11 runtime -> ddi_device_t0 -> state_machine & hcmd_bridge & dynamic_ring
# Safety:  100% no_alloc; zero-copy Mem.offset_of field updates; #[extern_c(no_unwind, system)]

module HeliosUmd11DeviceT0
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import state_machine as u_sm

# ============================================================================
# 1. Device Lifecycle, Flush & Format / MSAA / Counter Queries
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_device(h_device: RawPtr)
  return if Ffi.null?(h_device)
  u_sm.device_reset_hcmd_batch!(h_device)
  u_sm.device_detach_shm!(h_device)
  u_hcmd.write_u32_at!(h_device, Mem.offset_of[u_sm.Umd11Device, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_flush(h_device: RawPtr, ctx_type: UInt32, flush_flags: UInt32) -> Int32
  _ = ctx_type; _ = flush_flags
  return 0_i32 if Ffi.null?(h_device)
  u_sm.device_flush_timeline_and_token!(
    h_device,
    u_ddi.HLDT_OP_SUBMIT_DMA_BATCH,
    u_ddi.HLDT_FLAG_WAIT_SEM | u_ddi.HLDT_FLAG_SIGNAL_SLOT,
    0_u64,
    false
  )
  1_i32
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_format_support(h_device: RawPtr, fmt: UInt32, p_caps: RawPtr)
  _ = h_device
  return if Ffi.null?(p_caps)
  u_hcmd.write_u32_at!(p_caps, 0_u64, u_fmts.check_format_support_flags(fmt))
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_multisample_quality_levels(
  h_device: RawPtr, fmt: UInt32, sample_count: UInt32, flags: UInt32, p_num_levels: RawPtr
)
  _ = h_device; _ = flags
  return if Ffi.null?(p_num_levels)
  supported = u_fmts.dxgi_format_to_vk(fmt) != u_fmts.VK_FORMAT_UNDEFINED && !u_fmts.dxgi_format_is_bc?(fmt)
  u_hcmd.write_u32_at!(p_num_levels, 0_u64, u_fmts.multisample_quality_levels(sample_count, supported))
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_counter_info(h_device: RawPtr, p_counter_info: RawPtr)
  _ = h_device
  return if Ffi.null?(p_counter_info)
  u_hcmd.write_u32_at!(p_counter_info, 0_u64, 0_u32)
  u_hcmd.write_u32_at!(p_counter_info, 4_u64, 0_u32)
  u_hcmd.write_u32_at!(p_counter_info, 8_u64, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_check_counter(
  h_device: RawPtr, query: UInt32, p_type: RawPtr, p_active: RawPtr,
  p_name: RawPtr, p_name_len: RawPtr, p_units: RawPtr, p_units_len: RawPtr,
  p_desc: RawPtr, p_desc_len: RawPtr
)
  _ = query; _ = p_type; _ = p_active; _ = p_name; _ = p_name_len
  _ = p_units; _ = p_units_len; _ = p_desc; _ = p_desc_len
  u_sm.device_set_error!(h_device, u_ddi.E_INVALIDARG)
end

# ============================================================================
# 2. Resource Lifecycle (CreateResource, OpenResource, DestroyResource, Map/Unmap)
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_resource_size(h_device: RawPtr, p_create_res: RawPtr) -> USize
  _ = h_device; _ = p_create_res
  Mem.size_of[u_sm.Umd11Resource]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_opened_resource_size(h_device: RawPtr, p_open_res: RawPtr) -> USize
  _ = h_device; _ = p_open_res
  Mem.size_of[u_sm.Umd11Resource]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_resource(h_device: RawPtr, p_create_res: RawPtr, h_resource: RawPtr, h_rt_resource: RawPtr)
  _ = h_rt_resource
  return if Ffi.null?(h_device) || Ffi.null?(p_create_res) || Ffi.null?(h_resource)
  p_mips = u_hcmd.read_ptr_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pMipInfoList]())
  dim = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ResourceDimension]())
  usg = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :Usage]())
  bf = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :BindFlags]())
  mf = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MapFlags]())
  misc = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MiscFlags]())
  fmt = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :Format]())
  sd_off = Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :SampleDesc]()
  sc = u_hcmd.read_u32_at(p_create_res, sd_off)
  ml = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :MipLevels]())
  arr_sz = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ArraySize]())

  mut w: UInt32 = 1_u32
  mut h: UInt32 = 1_u32
  mut d: UInt32 = 1_u32
  if !Ffi.null?(p_mips)
    mw = u_hcmd.read_u32_at(p_mips, 0_u64)
    mh = u_hcmd.read_u32_at(p_mips, 4_u64)
    md = u_hcmd.read_u32_at(p_mips, 8_u64)
    w = if mw > 0_u32 then mw else 1_u32 end
    h = if mh > 0_u32 then mh else 1_u32 end
    d = if md > 0_u32 then md else 1_u32 end
  end
  vk_fmt = u_fmts.dxgi_format_to_vk(fmt)
  bdim = u_fmts.dxgi_format_block_dim(fmt).to_u64
  bpb = u_fmts.dxgi_format_bytes_per_block(fmt).to_u64
  eff_bpb = if bpb > 0_u64 then bpb else 4_u64 end
  cw = if w.to_u64 <= 16384_u64 then w.to_u64 else 16384_u64 end
  ch = if h.to_u64 <= 16384_u64 then h.to_u64 else 16384_u64 end
  is_buf = dim == u_ddi.D3D10DDIRESOURCE_BUFFER || dim == u_ddi.D3D11DDIRESOURCE_BUFFEREX
  row_pitch = if is_buf then w.to_u64 else u_fmts.block_aligned_pitch(cw, bdim, eff_bpb, 64_u64) end
  slice_pitch = if is_buf
    row_pitch
  elsif u_fmts.dxgi_format_is_planar_yuv?(fmt) && row_pitch >= 2_u64 && row_pitch <= 65536_u64 && ch >= 2_u64 && ch <= 8192_u64
    u_fmts.planar_yuv_total_bytes(row_pitch, ch)
  else
    u_fmts.subresource_slice_bytes(row_pitch, ch, bdim)
  end
  is_shared = (misc & (u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED | u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE | u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED_KEYEDMUTEX)) != 0_u32
  hh = u_sm.device_alloc_host_handle!(h_device)
  gid = if is_shared then u_sm.device_alloc_global_surf_id!(h_device) else 0_u64 end
  alloc_sz = slice_pitch * (if arr_sz > 0_u32 then arr_sz.to_u64 else 1_u64 end)
  backing_ptr = u_sm.res_alloc_backing(alloc_sz)
  p_init = u_hcmd.read_ptr_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pInitialDataUP]())
  if !Ffi.null?(backing_ptr) && !Ffi.null?(p_init)
    src_mem = u_hcmd.read_ptr_at(p_init, 0_u64)
    src_pitch = u_hcmd.read_u32_at(p_init, Mem.size_of[RawPtr]())
    if !Ffi.null?(src_mem)
      if is_buf
        u_hcmd.mem_copy!(backing_ptr, src_mem, alloc_sz)
      else
        eff_sp = if src_pitch > 0_u32 then src_pitch.to_u64 else row_pitch end
        copy_w = if eff_sp < row_pitch then eff_sp else row_pitch end
        mut ry: UInt32 = 0_u32
        while ry < h
          u_hcmd.mem_copy!(Ffi.ptr_add(backing_ptr, ry.to_u64 * row_pitch), Ffi.ptr_add(src_mem, ry.to_u64 * eff_sp), copy_w)
          ry += 1_u32
        end
      end
    end
  end
  mut res = u_sm.Umd11Resource.new(
    magic: u_sm.UMD11_RESOURCE_MAGIC, dimension: dim, usage: usg, bind_flags: bf, map_flags: mf,
    misc_flags: misc, dxgi_format: fmt, vk_format: vk_fmt, width: w, height: h,
    depth_or_layers: if arr_sz > d then arr_sz else d end,
    mip_levels: if ml > 0_u32 then ml else 1_u32 end,
    sample_count: if sc > 0_u32 then sc else 1_u32 end,
    row_pitch: row_pitch.to_u32, slice_pitch: slice_pitch.to_u32, min_lod_bits: 0_u32,
    priority: 0_u32, offered: 0_u32, staging_busy: 0_u32,
    a8_swizzle: if u_fmts.dxgi_format_a8_swizzle_needed?(fmt) then 1_u32 else 0_u32 end,
    host_handle: hh, global_surf_id: gid, d3dkmt_alloc_handle: hh.to_u32,
    keyed_mutex_sync_id_lo: 0_u32, keyed_mutex_sync_id_hi: 0_u32,
    dynamic_ring_off_lo: 0_u32, dynamic_ring_off_hi: 0_u32,
    allocation_size: alloc_sz,
    backing_cpu_ptr: backing_ptr,
    last_mapped_ptr: backing_ptr
  )
  u_hcmd.mem_copy!(h_resource, Mem.addr_of(res), Mem.size_of[u_sm.Umd11Resource]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_open_resource(h_device: RawPtr, p_open_res: RawPtr, h_resource: RawPtr, h_rt_resource: RawPtr)
  _ = h_rt_resource
  return if Ffi.null?(h_device) || Ffi.null?(h_resource)
  mut priv = u_hcmd.build_umd_private_data(0_u64, 1_u32, 1_u32, 1_u32, 1_u32, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, 4_u32, 1_u32, u_ddi.HLPD_FLAG_SHARED, 0_u32, 4096_u64)
  if !Ffi.null?(p_open_res)
    mut cand = priv
    u_hcmd.mem_copy!(Mem.addr_of(cand), p_open_res, Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]())
    if u_ddi.helios_umd_priv_header_valid?(cand.magic, cand.version, cand.sample_count)
      priv = cand
    end
  end
  hh = u_sm.device_alloc_host_handle!(h_device)
  mut res = u_sm.Umd11Resource.new(
    magic: u_sm.UMD11_RESOURCE_MAGIC, dimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D,
    usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    bind_flags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE | u_ddi.D3D10_DDI_BIND_RENDER_TARGET,
    map_flags: 0_u32,
    misc_flags: u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED | u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE,
    dxgi_format: priv.dxgi_format, vk_format: priv.vk_format, width: priv.width, height: priv.height,
    depth_or_layers: priv.depth_or_layers, mip_levels: priv.mip_levels, sample_count: priv.sample_count,
    row_pitch: priv.pitch, slice_pitch: priv.allocation_size.to_u32, min_lod_bits: 0_u32,
    priority: 0_u32, offered: 0_u32, staging_busy: 0_u32,
    a8_swizzle: if u_fmts.dxgi_format_a8_swizzle_needed?(priv.dxgi_format) then 1_u32 else 0_u32 end,
    host_handle: hh, global_surf_id: priv.global_surf_id, d3dkmt_alloc_handle: hh.to_u32,
    keyed_mutex_sync_id_lo: 0_u32, keyed_mutex_sync_id_hi: 0_u32,
    dynamic_ring_off_lo: 0_u32, dynamic_ring_off_hi: 0_u32, allocation_size: priv.allocation_size,
    backing_cpu_ptr: Ffi.null, last_mapped_ptr: Ffi.null
  )
  u_hcmd.mem_copy!(h_resource, Mem.addr_of(res), Mem.size_of[u_sm.Umd11Resource]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_resource(h_device: RawPtr, h_resource: RawPtr)
  _ = h_device
  return if Ffi.null?(h_resource)
  bp = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :backing_cpu_ptr]())
  sz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
  if !Ffi.null?(bp)
    u_sm.res_free_backing!(bp, sz)
    u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :backing_cpu_ptr](), Ffi.null)
    u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :last_mapped_ptr](), Ffi.null)
  end
  u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_is_staging_busy(h_device: RawPtr, h_resource: RawPtr) -> Int32
  _ = h_device
  return 0_i32 if Ffi.null?(h_resource)
  u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :staging_busy]()).to_i32
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_map(h_device: RawPtr, h_resource: RawPtr, subres: UInt32, map_type: UInt32, map_flags: UInt32, p_mapped: RawPtr)
  _ = subres; _ = map_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_resource) || Ffi.null?(p_mapped)
  alloc_sz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
  sz = if alloc_sz > 0_u64 then alloc_sz else 256_u64 end
  bf = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :bind_flags]())
  rp = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]())
  sp = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :slice_pitch]())
  align = if (bf & u_ddi.D3D10_DDI_BIND_CONSTANT_BUFFER) != 0_u32 then u_ring.CB_OFFSET_ALIGN else u_ring.VB_IB_OFFSET_ALIGN end
  rptr = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :dyn_ring]())
  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Mem.addr_of(dr), rptr, Mem.size_of[u_ring.DynamicStagingRing]())
  mut out_ptr = Ffi.null
  lo_off = Mem.offset_of[u_sm.Umd11Resource, :dynamic_ring_off_lo]()
  hi_off = Mem.offset_of[u_sm.Umd11Resource, :dynamic_ring_off_hi]()
  shm_base = u_sm.device_shm_base(h_device)
  backing_ptr = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :backing_cpu_ptr]())
  if map_type == u_ddi.D3D10_DDI_MAP_WRITE_DISCARD
    al = dr.alloc_discard!(sz, align)
    if al.ok != 0_u32
      u_hcmd.write_u32_at!(h_resource, lo_off, (al.shm_va_offset & 0xFFFF_FFFF_u64).to_u32)
      u_hcmd.write_u32_at!(h_resource, hi_off, ((al.shm_va_offset >> 32_u64) & 0xFFFF_FFFF_u64).to_u32)
      out_ptr = if shm_base != 0_u64 then u_sm.device_u64_to_ptr(shm_base + al.shm_va_offset) else backing_ptr end
    else
      out_ptr = backing_ptr
    end
  elsif map_type == u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE
    dr.record_no_overwrite!
    cur_off = u_hcmd.read_u32_at(h_resource, lo_off).to_u64 | (u_hcmd.read_u32_at(h_resource, hi_off).to_u64 << 32_u64)
    out_ptr = if shm_base != 0_u64 then u_sm.device_u64_to_ptr(shm_base + cur_off) else backing_ptr end
  else
    # MAP_READ / MAP_WRITE / MAP_READWRITE (e.g. staging texture readback!)
    out_ptr = backing_ptr
  end
  u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :last_mapped_ptr](), out_ptr)
  u_hcmd.mem_copy!(rptr, Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())
  u_hcmd.write_ptr_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :pData](), out_ptr)
  u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :RowPitch](), rp)
  u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :DepthPitch](), sp)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_unmap(h_device: RawPtr, h_resource: RawPtr, subres: UInt32)
  _ = h_device; _ = h_resource; _ = subres
end

# ============================================================================
# 3. Copies, Subresource Updates, Resolve & Discard
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_update_subresource_up(
  h_device: RawPtr, h_dst: RawPtr, dst_subres: UInt32, p_dst_box: RawPtr,
  p_sys_mem_up: RawPtr, row_pitch: UInt32, depth_pitch: UInt32, copy_flags: UInt32
)
  _ = p_dst_box; _ = copy_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_dst)
  dst_cpu = u_hcmd.read_ptr_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :backing_cpu_ptr]())
  if !Ffi.null?(dst_cpu) && !Ffi.null?(p_sys_mem_up)
    alloc_sz = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
    dim = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
    if dim == u_ddi.D3D10DDIRESOURCE_BUFFER || dim == u_ddi.D3D11DDIRESOURCE_BUFFEREX
      u_hcmd.mem_copy!(dst_cpu, p_sys_mem_up, alloc_sz)
    else
      h = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :height]())
      drp = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]()).to_u64
      srp = if row_pitch > 0_u32 then row_pitch.to_u64 else drp end
      cw = if srp < drp then srp else drp end
      mut y: UInt32 = 0_u32
      while y < h
        u_hcmd.mem_copy!(Ffi.ptr_add(dst_cpu, y.to_u64 * drp), Ffi.ptr_add(p_sys_mem_up, y.to_u64 * srp), cw)
        y += 1_u32
      end
    end
  end
  hh = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_COPY_BUFFER_TO_IMAGE, hh.to_u32, dst_subres, row_pitch, depth_pitch)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_copy(h_device: RawPtr, h_dst: RawPtr, h_src: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.copy_resource_backing!(h_dst, h_src)
  dim = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
  dst_h = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  src_h = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  op = if dim == u_ddi.D3D10DDIRESOURCE_BUFFER then u_hcmd.HCMD_COPY_BUFFER else u_hcmd.HCMD_COPY_IMAGE end
  u_sm.device_record_hcmd_u64_2!(h_device, op, src_h, dst_h)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_copy_region(
  h_device: RawPtr, h_dst: RawPtr, dst_subres: UInt32, dst_x: UInt32, dst_y: UInt32, dst_z: UInt32,
  h_src: RawPtr, src_subres: UInt32, p_src_box: RawPtr, copy_flags: UInt32
)
  _ = dst_z; _ = p_src_box; _ = copy_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.copy_resource_backing!(h_dst, h_src)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_COPY_IMAGE, dst_subres, src_subres, dst_x, dst_y)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_resolve_subresource(
  h_device: RawPtr, h_dst: RawPtr, dst_subres: UInt32, h_src: RawPtr, src_subres: UInt32, fmt: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.copy_resource_backing!(h_dst, h_src)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_RESOLVE_IMAGE, dst_subres, src_subres, fmt, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_discard(h_device: RawPtr, handle_type: UInt32, h_obj: RawPtr, p_rects: RawPtr, num_rects: UInt32)
  _ = handle_type; _ = p_rects
  return if Ffi.null?(h_device) || Ffi.null?(h_obj)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DISCARD_ATTACHMENT, 1_u32, num_rects, 0_u32, 0_u32)
end

# ============================================================================
# 4. Views (RTV / SRV / DSV), Shaders (VS / PS), InputLayout & Pipeline States
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_view_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11View]().to_size
end

trusted def create_view_common!(h_device: RawPtr, h_view: RawPtr, kind: UInt32, fmt: UInt32, res_ptr: RawPtr, plane: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_view)
  vk_fmt = if u_fmts.dxgi_format_is_planar_yuv?(fmt) && plane <= 1_u32
    u_fmts.dxgi_planar_plane_vk_format(fmt, plane)
  else
    u_fmts.dxgi_format_to_vk(fmt)
  end
  hh = u_sm.device_alloc_host_handle!(h_device)
  mut v = u_sm.Umd11View.new(
    magic: u_sm.UMD11_VIEW_MAGIC, view_kind: kind, dxgi_format: fmt, vk_format: vk_fmt,
    first_mip: 0_u32, mip_count: 1_u32, first_slice: 0_u32, slice_count: 1_u32,
    plane_slice: plane, uav_flags: 0_u32, host_view_handle: hh, counter_buf_handle: 0_u64,
    resource_ptr: res_ptr
  )
  u_hcmd.mem_copy!(h_view, Mem.addr_of(v), Mem.size_of[u_sm.Umd11View]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_rtv(h_device: RawPtr, p_desc: RawPtr, h_rtv: RawPtr, h_rt_rtv: RawPtr)
  _ = h_rt_rtv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, Mem.size_of[RawPtr]()) else u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM end
  create_view_common!(h_device, h_rtv, 1_u32, fmt, res_ptr, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_srv(h_device: RawPtr, p_desc: RawPtr, h_srv: RawPtr, h_rt_srv: RawPtr)
  _ = h_rt_srv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, Mem.size_of[RawPtr]()) else u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM end
  plane = if fmt == u_fmts.DXGI_FORMAT_R8G8_UNORM || fmt == u_fmts.DXGI_FORMAT_R16G16_UNORM then 1_u32 else 0_u32 end
  create_view_common!(h_device, h_srv, 2_u32, fmt, res_ptr, plane)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_dsv(h_device: RawPtr, p_desc: RawPtr, h_dsv: RawPtr, h_rt_dsv: RawPtr)
  _ = h_rt_dsv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, Mem.size_of[RawPtr]()) else u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT end
  create_view_common!(h_device, h_dsv, 3_u32, fmt, res_ptr, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_view(h_device: RawPtr, h_view: RawPtr)
  _ = h_device
  return if Ffi.null?(h_view)
  u_hcmd.write_u32_at!(h_view, Mem.offset_of[u_sm.Umd11View, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_shader_size(h_device: RawPtr, p_code: RawPtr, p_sigs: RawPtr) -> USize
  _ = h_device; _ = p_code; _ = p_sigs
  Mem.size_of[u_sm.Umd11Shader]().to_size
end

pub trusted def create_shader_stage!(h_device: RawPtr, h_shader: RawPtr, stage: UInt32, has_so: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_shader)
  set_idx = u_sm.umd11_stage_descriptor_set(stage)
  hh = u_sm.device_alloc_host_handle!(h_device)
  mut s = u_sm.Umd11Shader.new(
    magic: u_sm.UMD11_SHADER_MAGIC, stage: stage, spirv_len: 0_u32,
    has_stream_out: has_so, patch_control_points: 0_u32,
    used_set_mask: 1_u32 << set_idx, has_const_color: 0_u32, const_rgba: 0_u32,
    host_module_handle: hh, blake3_hash: FixedArray.filled(0_u8)
  )
  u_hcmd.mem_copy!(h_shader, Mem.addr_of(s), Mem.size_of[u_sm.Umd11Shader]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_vertex_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = p_code; _ = h_rt_shader; _ = p_sigs
  create_shader_stage!(h_device, h_shader, u_sm.STAGE_VS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_pixel_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader; _ = p_sigs
  create_shader_stage!(h_device, h_shader, u_sm.STAGE_PS, 0_u32)
  return if Ffi.null?(h_shader) || Ffi.null?(p_code)
  parsed = u_sm.parse_ps_const_color_rgba(p_code)
  if (parsed >> 32_u64) != 0_u64
    u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :has_const_color](), 1_u32)
    u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :const_rgba](), (parsed & 0xFFFF_FFFF_u64).to_u32)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_shader(h_device: RawPtr, h_shader: RawPtr)
  _ = h_device
  return if Ffi.null?(h_shader)
  u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_elem_layout_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11InputLayout]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_elem_layout(h_device: RawPtr, p_desc: RawPtr, h_layout: RawPtr, h_rt_layout: RawPtr)
  _ = h_device; _ = p_desc; _ = h_rt_layout
  return if Ffi.null?(h_layout)
  mut s = u_sm.Umd11InputLayout.new(magic: u_sm.UMD11_DEVICE_MAGIC, elem_count: 1_u32, stride_hint: 0_u32, layout_hash: 1_u32)
  u_hcmd.mem_copy!(h_layout, Mem.addr_of(s), Mem.size_of[u_sm.Umd11InputLayout]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_elem_layout(h_device: RawPtr, h_layout: RawPtr)
  _ = h_device; _ = h_layout
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_blend_state_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11BlendState]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_blend_state(h_device: RawPtr, p_desc: RawPtr, h_state: RawPtr, h_rt_state: RawPtr)
  _ = h_device; _ = p_desc; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut s = u_sm.Umd11BlendState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, alpha_to_coverage: 0_u32, independent_blend: 0_u32,
    logic_op_enable: 0_u32, rt0_blend_enable: 0_u32, rt0_write_mask: 0xF_u32
  )
  u_hcmd.mem_copy!(h_state, Mem.addr_of(s), Mem.size_of[u_sm.Umd11BlendState]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_blend_state(h_device: RawPtr, h_state: RawPtr)
  _ = h_device; _ = h_state
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_ds_state_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11DepthStencilState]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_ds_state(h_device: RawPtr, p_desc: RawPtr, h_state: RawPtr, h_rt_state: RawPtr)
  _ = h_device; _ = p_desc; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut s = u_sm.Umd11DepthStencilState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, depth_enable: 1_u32, depth_write_mask: 1_u32,
    depth_func: 2_u32, stencil_enable: 0_u32, stencil_read_mask: 0xFF_u32, stencil_write_mask: 0xFF_u32
  )
  u_hcmd.mem_copy!(h_state, Mem.addr_of(s), Mem.size_of[u_sm.Umd11DepthStencilState]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_ds_state(h_device: RawPtr, h_state: RawPtr)
  _ = h_device; _ = h_state
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_rast_state_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11RasterizerState]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_rast_state(h_device: RawPtr, p_desc: RawPtr, h_state: RawPtr, h_rt_state: RawPtr)
  _ = h_device; _ = p_desc; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut s = u_sm.Umd11RasterizerState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, fill_mode: 3_u32, cull_mode: 3_u32, front_ccw: 0_u32,
    depth_clip_enable: 1_u32, scissor_enable: 0_u32, multisample_enable: 0_u32,
    forced_sample_count: 0_u32, conservative_raster_mode: 0_u32
  )
  u_hcmd.mem_copy!(h_state, Mem.addr_of(s), Mem.size_of[u_sm.Umd11RasterizerState]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_rast_state(h_device: RawPtr, h_state: RawPtr)
  _ = h_device; _ = h_state
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_sampler_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11SamplerState]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_sampler(h_device: RawPtr, p_desc: RawPtr, h_sampler: RawPtr, h_rt_sampler: RawPtr)
  _ = p_desc; _ = h_rt_sampler
  return if Ffi.null?(h_device) || Ffi.null?(h_sampler)
  hh = u_sm.device_alloc_host_handle!(h_device)
  mut s = u_sm.Umd11SamplerState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, filter: 0_u32, addr_u: 1_u32, addr_v: 1_u32, addr_w: 1_u32,
    max_anisotropy: 1_u32, comparison_func: 1_u32, host_sampler_handle: hh
  )
  u_hcmd.mem_copy!(h_sampler, Mem.addr_of(s), Mem.size_of[u_sm.Umd11SamplerState]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_sampler(h_device: RawPtr, h_sampler: RawPtr)
  _ = h_device; _ = h_sampler
end

# ============================================================================
# 5. State Setters, Viewports (Negative-Height Y-Flip), Clears & Draws
# ============================================================================

trusted def ctx_ptr(h_device: RawPtr) -> RawPtr
  Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :ctx]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ia_set_input_layout(h_device: RawPtr, h_layout: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(ctx_ptr(h_device), Mem.offset_of[u_sm.Umd11ContextState, :input_layout](), h_layout)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ia_set_vertex_buffers(h_device: RawPtr, start_slot: UInt32, num_bufs: UInt32, ph_bufs: RawPtr, p_strides: RawPtr, p_offsets: RawPtr)
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(start_slot, num_bufs, 16_u32)
  cp = ctx_ptr(h_device)
  vb_h_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vb_handles]())
  vb_s_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vb_strides]())
  vb_o_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vb_offsets]())
  mut i: UInt32 = 0_u32
  while i < n
    slot = start_slot + i
    h = if !Ffi.null?(ph_bufs) then u_hcmd.read_vtable_slot(ph_bufs, i) else Ffi.null end
    st = if !Ffi.null?(p_strides) then u_hcmd.read_u32_at(p_strides, i.to_u64 * 4_u64) else 0_u32 end
    off = if !Ffi.null?(p_offsets) then u_hcmd.read_u32_at(p_offsets, i.to_u64 * 4_u64) else 0_u32 end
    u_hcmd.write_vtable_slot!(vb_h_base, slot, h)
    u_hcmd.write_u32_at!(vb_s_base, slot.to_u64 * 4_u64, st)
    u_hcmd.write_u32_at!(vb_o_base, slot.to_u64 * 4_u64, off)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_VERTEX_BUFFERS, start_slot, n, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ia_set_index_buffer(h_device: RawPtr, h_buf: RawPtr, fmt: UInt32, offset: UInt32)
  return if Ffi.null?(h_device)
  cp = ctx_ptr(h_device)
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_buffer](), h_buf)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_format](), fmt)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_offset](), offset)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BIND_INDEX_BUFFER, fmt, offset, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ia_set_topology(h_device: RawPtr, topo: UInt32)
  return if Ffi.null?(h_device)
  u_hcmd.write_u32_at!(ctx_ptr(h_device), Mem.offset_of[u_sm.Umd11ContextState, :topology](), topo)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_SET_PRIMITIVE_TOPOLOGY, topo, u_sm.topology_patch_control_points(topo), 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_vs_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  vs_p = Ffi.ptr_add(ctx_ptr(h_device), Mem.offset_of[u_sm.Umd11ContextState, :vs]())
  u_hcmd.write_ptr_at!(vs_p, Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_ps_set_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_device)
  ps_p = Ffi.ptr_add(ctx_ptr(h_device), Mem.offset_of[u_sm.Umd11ContextState, :ps]())
  u_hcmd.write_ptr_at!(ps_p, Mem.offset_of[u_sm.StageBindings, :shader](), h_shader)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_blend_state(h_device: RawPtr, h_state: RawPtr, p_blend_factor: RawPtr, sample_mask: UInt32)
  return if Ffi.null?(h_device)
  cp = ctx_ptr(h_device)
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_state](), h_state)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :sample_mask](), sample_mask)
  if !Ffi.null?(p_blend_factor)
    u_hcmd.mem_copy!(Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_factor]()), p_blend_factor, 16_u64)
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_SET_BLEND_CONSTANTS, sample_mask, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_depth_stencil_state(h_device: RawPtr, h_state: RawPtr, stencil_ref: UInt32)
  return if Ffi.null?(h_device)
  cp = ctx_ptr(h_device)
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :ds_state](), h_state)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :stencil_ref](), stencil_ref)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_SET_STENCIL_REFERENCE, stencil_ref, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_rasterizer_state(h_device: RawPtr, h_state: RawPtr)
  return if Ffi.null?(h_device)
  u_hcmd.write_ptr_at!(ctx_ptr(h_device), Mem.offset_of[u_sm.Umd11ContextState, :rast_state](), h_state)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_render_targets(
  h_device: RawPtr, ph_rtvs: RawPtr, num_rtvs: UInt32, clear_slots: UInt32,
  h_dsv: RawPtr, ph_uavs: RawPtr, p_uav_init_counts: RawPtr, uav_idx: UInt32, num_uavs: UInt32,
  uav_first_to_set: UInt32, uav_num_to_set: UInt32
)
  _ = clear_slots; _ = p_uav_init_counts; _ = uav_first_to_set; _ = uav_num_to_set
  return if Ffi.null?(h_device)
  n_rtv = u_sm.binding_range_clamp(0_u32, num_rtvs, u_sm.MAX_RTV_SLOTS)
  n_uav = u_sm.binding_range_clamp(0_u32, num_uavs, 8_u32)
  cp = ctx_ptr(h_device)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtv_count](), n_rtv)
  u_hcmd.write_ptr_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :dsv](), h_dsv)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :uav_start_slot](), uav_idx)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :uav_count](), n_uav)
  rtv_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtvs]())
  uav_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :uavs]())
  mut i: UInt32 = 0_u32
  while i < n_rtv
    h = if !Ffi.null?(ph_rtvs) then u_hcmd.read_vtable_slot(ph_rtvs, i) else Ffi.null end
    u_hcmd.write_vtable_slot!(rtv_base, i, h)
    i += 1_u32
  end
  mut j: UInt32 = 0_u32
  while j < n_uav
    h = if !Ffi.null?(ph_uavs) then u_hcmd.read_vtable_slot(ph_uavs, j) else Ffi.null end
    u_hcmd.write_vtable_slot!(uav_base, j, h)
    j += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_BEGIN_RENDERING, n_rtv, n_uav, uav_idx, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_viewports(h_device: RawPtr, num_vps: UInt32, clear_vps: UInt32, p_vps: RawPtr)
  _ = clear_vps
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(0_u32, num_vps, u_sm.MAX_VIEWPORTS)
  cp = ctx_ptr(h_device)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :viewport_count](), n)
  vp_sz = Mem.size_of[u_ddi.D3d10DdiViewport]()
  vk_vp_sz = Mem.size_of[u_sm.VkViewportC]()
  dst_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :viewports]())
  mut i: UInt32 = 0_u32
  while i < n && !Ffi.null?(p_vps)
    src_p = Ffi.ptr_add(p_vps, i.to_u64 * vp_sz)
    d3d_vp = u_ddi.D3d10DdiViewport.new(
      TopLeftX: u_hcmd.read_f32_at(src_p, 0_u64),
      TopLeftY: u_hcmd.read_f32_at(src_p, 4_u64),
      Width: u_hcmd.read_f32_at(src_p, 8_u64),
      Height: u_hcmd.read_f32_at(src_p, 12_u64),
      MinDepth: u_hcmd.read_f32_at(src_p, 16_u64),
      MaxDepth: u_hcmd.read_f32_at(src_p, 20_u64)
    )
    mut vk_vp = u_sm.d3d11_viewport_to_vk(d3d_vp)
    u_hcmd.mem_copy!(Ffi.ptr_add(dst_base, i.to_u64 * vk_vp_sz), Mem.addr_of(vk_vp), vk_vp_sz)
    i += 1_u32
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_SET_VIEWPORT, n, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_scissor_rects(h_device: RawPtr, num_rects: UInt32, clear_rects: UInt32, p_rects: RawPtr)
  _ = clear_rects
  return if Ffi.null?(h_device)
  n = u_sm.binding_range_clamp(0_u32, num_rects, u_sm.MAX_SCISSORS)
  cp = ctx_ptr(h_device)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :scissor_count](), n)
  if n > 0_u32 && !Ffi.null?(p_rects)
    u_hcmd.mem_copy!(
      Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :scissors]()),
      p_rects,
      n.to_u64 * Mem.size_of[u_ddi.RectC]()
    )
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_SET_SCISSOR, n, 0_u32, 0_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_render_target_view(h_device: RawPtr, h_rtv: RawPtr, p_color_rgba: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_rtv)
  u_sm.clear_rtv_backing!(h_rtv, p_color_rgba)
  vh = u_hcmd.read_u64_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u64_2!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh, 0_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_depth_stencil_view(h_device: RawPtr, h_dsv: RawPtr, flags: UInt32, depth: Float32, stencil: UInt8)
  _ = depth
  return if Ffi.null?(h_device) || Ffi.null?(h_dsv)
  vh = u_hcmd.read_u64_at(h_dsv, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_CLEAR_DEPTH_STENCIL_IMAGE, vh.to_u32, flags, stencil.to_u32, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_view(h_device: RawPtr, view_type: UInt32, h_view: RawPtr, p_color: RawPtr, p_rects: RawPtr, num_rects: UInt32)
  _ = p_rects
  return if Ffi.null?(h_device) || Ffi.null?(h_view)
  if view_type == 1_u32 && !Ffi.null?(p_color)
    u_sm.clear_rtv_backing!(h_view, p_color)
  end
  vh = u_hcmd.read_u64_at(h_view, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  vk = u_hcmd.read_u32_at(h_view, Mem.offset_of[u_sm.Umd11View, :view_kind]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh.to_u32, num_rects, vk, view_type)
end

trusted def bump_draw_count!(h_device: RawPtr)
  off = Mem.offset_of[u_sm.Umd11Device, :draw_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw(h_device: RawPtr, vertex_count: UInt32, start_vertex: UInt32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  u_sm.rasterize_bound_triangles!(h_device, vertex_count, start_vertex)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW, vertex_count, 1_u32, start_vertex, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_indexed(h_device: RawPtr, index_count: UInt32, start_index: UInt32, base_vertex: Int32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDEXED, index_count, 1_u32, start_index, base_vertex.to_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_instanced(h_device: RawPtr, vert_per_inst: UInt32, inst_count: UInt32, start_vert: UInt32, start_inst: UInt32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW, vert_per_inst, inst_count, start_vert, start_inst)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_indexed_instanced(
  h_device: RawPtr, idx_per_inst: UInt32, inst_count: UInt32,
  start_idx: UInt32, base_vert: Int32, start_inst: UInt32
)
  _ = base_vert
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDEXED, idx_per_inst, inst_count, start_idx, start_inst)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_set_text_filter_size(h_device: RawPtr, width: UInt32, height: UInt32)
  return if Ffi.null?(h_device)
  cp = ctx_ptr(h_device)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :text_filter_w](), width)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[u_sm.Umd11ContextState, :text_filter_h](), height)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_relocate_device_funcs(h_device: RawPtr, p_new_funcs: RawPtr)
  _ = h_device; _ = p_new_funcs
end
