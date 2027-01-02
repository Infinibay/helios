# Helios UMD11 — D3D11.1 Device Callbacks Tier 0 (Real Vulkan 1.3 Host-GPU Execution) (`no_alloc`)
# Owns:    Resource/View/Shader/State lifecycle, IA/VS/PS/OM binding, Y-flip Viewports, Clears,
#          Draws, Copy/Resolve/Discard, Flush/Flush1, CheckFormatSupport, MSAA, Counters, DestroyDevice
# Flow:    D3D11 runtime -> ddi_device_t0 -> state_machine -> VkGpuClient -> helios-host -> RTX GPU
# Safety:  100% no_alloc; ZERO CPU rasterizers/shadow buffers; #[extern_c(no_unwind, system)]

module HeliosUmd11DeviceT0
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import state_machine as u_sm
import helios_client_core.win_heap as cc_heap
import helios_client_core.wddm_abi as cc_wabi
import helios_client_core.win_shm_transport as cc_tr
import helios_client_core.vk_gpu_wire as cc_gw
import helios_client_core.vk_wire_client as cc_vk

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
  # If a shared/presentable RTV is currently bound, transition it to VK_IMAGE_LAYOUT_GENERAL before
  # flushing so cross-process consumers (dwm.exe OpenResource) never observe an incompatible layout.
  if u_sm.device_gpu_ready?(h_device)
    cp = ctx_ptr(h_device)
    if u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtv_count]()) > 0_u32
      rtv0 = u_hcmd.read_vtable_slot(Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtvs]()), 0_u32)
      if !Ffi.null?(rtv0) && u_hcmd.read_u32_at(rtv0, Mem.offset_of[u_sm.Umd11View, :magic]()) == u_sm.UMD11_VIEW_MAGIC
        rt_res = u_hcmd.read_ptr_at(rtv0, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
        if !Ffi.null?(rt_res) && u_hcmd.read_u64_at(rt_res, Mem.offset_of[u_sm.Umd11Resource, :global_surf_id]()) != 0_u64
          u_sm.device_transition_resource_to_general!(h_device, rt_res)
        end
      end
    end
  end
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
  supported = u_fmts.dxgi_format_supports_msaa?(fmt)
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
# 2. Internal Format/Upload Helpers (100% Real Host-GPU Vulkan 1.3)
# ============================================================================

def dxgi_format_is_depth?(fmt: UInt32) -> Bool
  fmt == u_fmts.DXGI_FORMAT_D32_FLOAT ||
  fmt == u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT ||
  fmt == u_fmts.DXGI_FORMAT_D16_UNORM ||
  fmt == u_fmts.DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
  fmt == u_fmts.DXGI_FORMAT_R24G8_TYPELESS ||
  fmt == u_fmts.DXGI_FORMAT_R32G8X24_TYPELESS
end

def image_aspect_for_dxgi(fmt: UInt32) -> UInt32
  if dxgi_format_is_depth?(fmt) then cc_gw.VK_IMAGE_ASPECT_DEPTH else cc_gw.VK_IMAGE_ASPECT_COLOR end
end

pub def image_aspect_for_dxgi_all(fmt: UInt32) -> UInt32
  if u_sm.dxgi_format_has_stencil?(fmt)
    cc_gw.VK_IMAGE_ASPECT_DEPTH | cc_gw.VK_IMAGE_ASPECT_STENCIL
  elsif dxgi_format_is_depth?(fmt)
    cc_gw.VK_IMAGE_ASPECT_DEPTH
  else
    cc_gw.VK_IMAGE_ASPECT_COLOR
  end
end

def staging_buf_row_len_texels(row_pitch: UInt32, dxgi_fmt: UInt32) -> UInt32
  bdim = u_fmts.dxgi_format_block_dim(dxgi_fmt).to_u64
  eff_bdim = if bdim > 0_u64 then bdim else 1_u64 end
  bpb = u_fmts.dxgi_format_bytes_per_block(dxgi_fmt).to_u64
  eff_bpb = if bpb > 0_u64 then bpb else 4_u64 end
  if eff_bpb > 0_u64 && (row_pitch.to_u64 % eff_bpb) == 0_u64
    ((row_pitch.to_u64 / eff_bpb) * eff_bdim).to_u32
  else
    0_u32
  end
end

pub verified total def buf_copy_span_valid?(
  buf_off: UInt64,
  copy_rows: UInt64,
  row_pitch: UInt64,
  copy_row_bytes: UInt64,
  buf_cap: UInt64
) -> res: Bool
  requires copy_rows >= 1_u64 && copy_rows <= 65536_u64
  requires copy_row_bytes >= 1_u64 && copy_row_bytes <= 262144_u64
  requires row_pitch >= copy_row_bytes && row_pitch <= 262144_u64
  requires buf_off <= 1073741824_u64
  requires buf_cap <= 1073741824_u64
  ensures  res == (buf_off + (copy_rows - 1_u64) * row_pitch + copy_row_bytes <= buf_cap)

  need = buf_off + (copy_rows - 1_u64) * row_pitch + copy_row_bytes
  need <= buf_cap
end

#[repr(C)]
pub struct SubresUploadRegion
  valid: UInt32
  mip_level: UInt32
  array_layer: UInt32
  box_x: Int32
  box_y: Int32
  box_w: UInt32
  box_h: UInt32
  copy_row_bytes: UInt64
  copy_rows: UInt64
  total_bytes: UInt64
end

pub trusted def calc_subres_upload_region(
  base_w: UInt32,
  base_h: UInt32,
  mip_levels: UInt32,
  array_layers: UInt32,
  dxgi_fmt: UInt32,
  dst_subres: UInt32,
  p_dst_box: RawPtr
) -> SubresUploadRegion
  empty = SubresUploadRegion.new(
    valid: 0_u32, mip_level: 0_u32, array_layer: 0_u32,
    box_x: 0_i32, box_y: 0_i32, box_w: 0_u32, box_h: 0_u32,
    copy_row_bytes: 0_u64, copy_rows: 0_u64, total_bytes: 0_u64
  )
  return empty if base_w == 0_u32 || base_h == 0_u32
  ml = if mip_levels > 0_u32 then mip_levels else 1_u32 end
  layers = if array_layers > 0_u32 then array_layers else 1_u32 end
  mip_lvl = dst_subres % ml
  arr_layer = dst_subres / ml
  return empty if mip_lvl >= 16_u32 || arr_layer >= layers
  mw_raw = base_w >> mip_lvl
  mh_raw = base_h >> mip_lvl
  mip_w = if mw_raw > 0_u32 then mw_raw else 1_u32 end
  mip_h = if mh_raw > 0_u32 then mh_raw else 1_u32 end

  mut bx: Int32 = 0_i32
  mut by: Int32 = 0_i32
  mut bw: UInt32 = mip_w
  mut bh: UInt32 = mip_h
  if !Ffi.null?(p_dst_box)
    bl = u_hcmd.read_u32_at(p_dst_box, 0_u64).to_i32
    bt = u_hcmd.read_u32_at(p_dst_box, 4_u64).to_i32
    br = u_hcmd.read_u32_at(p_dst_box, 12_u64).to_i32
    bb = u_hcmd.read_u32_at(p_dst_box, 16_u64).to_i32
    return empty if bl < 0_i32 || bt < 0_i32 || br <= bl || bb <= bt
    return empty if br.to_u32 > mip_w || bb.to_u32 > mip_h
    bx = bl
    by = bt
    bw = (br - bl).to_u32
    bh = (bb - bt).to_u32
  end

  raw_bdim = u_fmts.dxgi_format_block_dim(dxgi_fmt).to_u64
  eff_bdim = if raw_bdim > 0_u64 then raw_bdim else 1_u64 end
  return empty if (bx.to_u64 % eff_bdim) != 0_u64 || (by.to_u64 % eff_bdim) != 0_u64
  raw_bpb = u_fmts.dxgi_format_bytes_per_block(dxgi_fmt).to_u64
  eff_bpb = if raw_bpb > 0_u64 then raw_bpb else 4_u64 end
  copy_row_bytes = ((bw.to_u64 + eff_bdim - 1_u64) / eff_bdim) * eff_bpb
  copy_rows = (bh.to_u64 + eff_bdim - 1_u64) / eff_bdim
  total_bytes = copy_row_bytes * copy_rows
  return empty if copy_row_bytes == 0_u64 || copy_rows == 0_u64 || total_bytes == 0_u64 || total_bytes > 67108864_u64

  SubresUploadRegion.new(
    valid: 1_u32, mip_level: mip_lvl, array_layer: arr_layer,
    box_x: bx, box_y: by, box_w: bw, box_h: bh,
    copy_row_bytes: copy_row_bytes, copy_rows: copy_rows, total_bytes: total_bytes
  )
end

# Uploads initial or UpdateSubresource texture bytes to a real device-local VkImage via a
# temporary host-visible VkBuffer + CMD_OP_COPY_BUFFER_TO_IMAGE2 + fence wait.
# Strictly honors p_dst_box, dst_subres (mip + array layer), and BC block-row counts (zero OOB read!).
trusted def upload_bytes_to_gpu_image!(
  h_device: RawPtr,
  h_dst_res: RawPtr,
  dst_subres: UInt32,
  p_dst_box: RawPtr,
  src_mem: RawPtr,
  src_row_pitch: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst_res) || Ffi.null?(src_mem) || !u_sm.device_gpu_ready?(h_device)
  img_h = u_hcmd.read_u64_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  w = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :width]())
  h = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :height]())
  raw_ml = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  raw_layers = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  fmt = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  cur_lay = u_hcmd.read_u32_at(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  ml = if raw_ml > 0_u32 then raw_ml else 1_u32 end
  layers = if raw_layers > 0_u32 then raw_layers else 1_u32 end

  reg = calc_subres_upload_region(w, h, ml, layers, fmt, dst_subres, p_dst_box)
  return if reg.valid == 0_u32
  total_sz = reg.total_bytes

  # Tightly pack strictly reg.copy_rows x reg.copy_row_bytes (never overread past last row!)
  eff_srp = if src_row_pitch.to_u64 >= reg.copy_row_bytes then src_row_pitch.to_u64 else reg.copy_row_bytes end
  mut upload_ptr = src_mem
  mut temp_cpu = Ffi.null
  if eff_srp != reg.copy_row_bytes && reg.copy_rows > 1_u64
    temp_cpu = cc_heap.win_heap_alloc_zeroed(total_sz, 64_u64)
    return if Ffi.null?(temp_cpu)
    mut ry: UInt64 = 0_u64
    while ry < reg.copy_rows
      cc_heap.fs_copy_bytes!(
        Ffi.ptr_add(temp_cpu, ry * reg.copy_row_bytes),
        Ffi.ptr_add(src_mem, ry * eff_srp),
        reg.copy_row_bytes
      )
      ry += 1_u64
    end
    upload_ptr = temp_cpu
  end

  mut cli = u_sm.device_load_gpu_cli(h_device)
  mut stg_buf: UInt64 = 0_u64
  mut stg_mem: UInt64 = 0_u64
  mut reqs = cc_gw.VkMemReqs.empty
  rc_b = cli.create_buffer!(total_sz, cc_gw.VK_BUFFER_USAGE_TRANSFER_SRC, 0_u32, mut stg_buf)
  mut ok = rc_b == cc_gw.VK_SUCCESS && stg_buf != 0_u64
  if ok
    ok = cli.get_buffer_mem_reqs!(stg_buf, mut reqs) == cc_gw.VK_SUCCESS
  end
  if ok
    mt = cli.find_host_visible_mt(reqs.memory_type_bits)
    ok = cli.allocate_memory!(reqs.size, mt, 0_u32, 0_u64, stg_buf, mut stg_mem) == cc_gw.VK_SUCCESS
  end
  if ok
    ok = cli.bind_buffer_memory2!(stg_buf, stg_mem, 0_u64) == cc_gw.VK_SUCCESS
  end
  if ok
    ok = u_sm.gpu_write_memory_chunked!(mut cli, stg_mem, 0_u64, upload_ptr, total_sz) == cc_gw.VK_SUCCESS
  end
  u_sm.device_store_gpu_cli!(h_device, cli)

  if !Ffi.null?(temp_cpu)
    cc_heap.win_heap_free(temp_cpu, total_sz, 64_u64)
  end

  if ok
    aspect = image_aspect_for_dxgi(fmt)
    mut rec = u_sm.device_load_hcmd_rec(h_device)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
      img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect, 0_u32, ml, 0_u32, layers
    )
    # bufferRowLength = 0, bufferImageHeight = 0 => tightly packed to (box_w, box_h) for BOTH linear & BC!
    _ = rec.cmd_copy_buffer_to_image2!(
      stg_buf, img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      0_u64, 0_u32, 0_u32, aspect, reg.mip_level, reg.array_layer, 1_u32,
      reg.box_x, reg.box_y, 0_i32, reg.box_w, reg.box_h, 1_u32
    )
    # Transition immediately to GENERAL so cross-process OpenResource (DWM) & scanout see valid layout!
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_SHADER_READ | u_sm.VK_ACCESS2_TRANSFER_READ | u_sm.VK_ACCESS2_MEMORY_WRITE,
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_GENERAL, aspect, 0_u32, ml, 0_u32, layers
    )
    u_sm.device_store_hcmd_rec!(h_device, rec)
    u_hcmd.write_u32_at!(h_dst_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
    _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
  end

  mut cli2 = u_sm.device_load_gpu_cli(h_device)
  if stg_buf != 0_u64 then _ = cli2.destroy_buffer!(stg_buf) end
  if stg_mem != 0_u64 then _ = cli2.free_memory!(stg_mem) end
  u_sm.device_store_gpu_cli!(h_device, cli2)
end

# Reads back existing pixels of a real device-local VkImage into a CPU map bounce buffer via a
# temporary host-visible staging VkBuffer + CMD_OP_COPY_IMAGE_TO_BUFFER2 + fence wait.
# Preserves untouched pixels on Dynamic Texture2D MAP_WRITE_NOOVERWRITE / MAP_READ / MAP_READWRITE
# (critical for incremental DirectWrite A8 glyph atlas updates!).
trusted def readback_gpu_image_to_bytes!(
  h_device: RawPtr,
  h_src_res: RawPtr,
  src_subres: UInt32,
  dst_mem: RawPtr,
  dst_row_pitch: UInt32,
  dst_cap: UInt64
)
  return if Ffi.null?(h_device) || Ffi.null?(h_src_res) || Ffi.null?(dst_mem) || !u_sm.device_gpu_ready?(h_device)
  img_h = u_hcmd.read_u64_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  cur_lay = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  # Never read back an uninitialized VkImage (zeroed map buffer is already exact & avoids invalid UNDEFINED -> TRANSFER_SRC)
  return if cur_lay == cc_gw.VK_IMAGE_LAYOUT_UNDEFINED
  w = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :width]())
  h = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :height]())
  raw_ml = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  raw_layers = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  fmt = u_hcmd.read_u32_at(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  ml = if raw_ml > 0_u32 then raw_ml else 1_u32 end
  layers = if raw_layers > 0_u32 then raw_layers else 1_u32 end

  reg = calc_subres_upload_region(w, h, ml, layers, fmt, src_subres, Ffi.null)
  return if reg.valid == 0_u32
  total_sz = reg.total_bytes

  mut cli = u_sm.device_load_gpu_cli(h_device)
  mut stg_buf: UInt64 = 0_u64
  mut stg_mem: UInt64 = 0_u64
  mut reqs = cc_gw.VkMemReqs.empty
  rc_b = cli.create_buffer!(total_sz, cc_gw.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32, mut stg_buf)
  mut ok = rc_b == cc_gw.VK_SUCCESS && stg_buf != 0_u64
  if ok
    ok = cli.get_buffer_mem_reqs!(stg_buf, mut reqs) == cc_gw.VK_SUCCESS
  end
  if ok
    mt = cli.find_host_visible_mt(reqs.memory_type_bits)
    ok = cli.allocate_memory!(reqs.size, mt, 0_u32, 0_u64, stg_buf, mut stg_mem) == cc_gw.VK_SUCCESS
  end
  if ok
    ok = cli.bind_buffer_memory2!(stg_buf, stg_mem, 0_u64) == cc_gw.VK_SUCCESS
  end
  u_sm.device_store_gpu_cli!(h_device, cli)

  if ok
    aspect = image_aspect_for_dxgi(fmt)
    u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
    mut rec = u_sm.device_load_hcmd_rec(h_device)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
      img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspect, 0_u32, ml, 0_u32, layers
    )
    _ = rec.cmd_copy_image_to_buffer2!(
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg_buf,
      0_u64, 0_u32, 0_u32, aspect, reg.mip_level, reg.array_layer, 1_u32,
      0_i32, 0_i32, 0_i32, reg.box_w, reg.box_h, 1_u32
    )
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_SHADER_READ | u_sm.VK_ACCESS2_TRANSFER_READ | u_sm.VK_ACCESS2_MEMORY_WRITE,
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_GENERAL, aspect, 0_u32, ml, 0_u32, layers
    )
    u_sm.device_store_hcmd_rec!(h_device, rec)
    u_hcmd.write_u32_at!(h_src_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
    _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)

    eff_drp = if dst_row_pitch.to_u64 >= reg.copy_row_bytes then dst_row_pitch.to_u64 else reg.copy_row_bytes end
    mut cli_r = u_sm.device_load_gpu_cli(h_device)
    if eff_drp == reg.copy_row_bytes || reg.copy_rows <= 1_u64
      if total_sz <= dst_cap
        _ = u_sm.gpu_read_memory_chunked!(mut cli_r, stg_mem, 0_u64, dst_mem, total_sz)
      end
    else
      temp_cpu = cc_heap.win_heap_alloc_zeroed(total_sz, 64_u64)
      if !Ffi.null?(temp_cpu)
        if u_sm.gpu_read_memory_chunked!(mut cli_r, stg_mem, 0_u64, temp_cpu, total_sz) == cc_gw.VK_SUCCESS
          mut ry: UInt64 = 0_u64
          while ry < reg.copy_rows
            dst_off = ry * eff_drp
            if dst_off + reg.copy_row_bytes <= dst_cap
              cc_heap.fs_copy_bytes!(
                Ffi.ptr_add(dst_mem, dst_off),
                Ffi.ptr_add(temp_cpu, ry * reg.copy_row_bytes),
                reg.copy_row_bytes
              )
            end
            ry += 1_u64
          end
        end
        cc_heap.win_heap_free(temp_cpu, total_sz, 64_u64)
      end
    end
    u_sm.device_store_gpu_cli!(h_device, cli_r)
  end

  mut cli2 = u_sm.device_load_gpu_cli(h_device)
  if stg_buf != 0_u64 then _ = cli2.destroy_buffer!(stg_buf) end
  if stg_mem != 0_u64 then _ = cli2.free_memory!(stg_mem) end
  u_sm.device_store_gpu_cli!(h_device, cli2)
end

# ============================================================================
# 3. Resource Lifecycle (Real VkBuffer / VkImage / VkDeviceMemory, ZERO Shadow FB!)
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
  p_prim = u_hcmd.read_ptr_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pPrimaryDesc]())
  p_init = u_hcmd.read_ptr_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :pInitialDataUP]())
  byte_stride = u_hcmd.read_u32_at(p_create_res, Mem.offset_of[u_ddi.D3d11DdiArgCreateResource, :ByteStride]())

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
  is_staging = usg == u_ddi.D3D10_DDI_USAGE_STAGING
  is_dynamic = usg == u_ddi.D3D10_DDI_USAGE_DYNAMIC
  use_vk_buf = is_buf || is_staging
  eff_mips = if ml > 0_u32 then ml else 1_u32 end
  eff_layers = if arr_sz > d then arr_sz else d end
  eff_samples = if sc > 0_u32 then sc else 1_u32 end

  row_pitch = if is_buf then w.to_u64 else u_fmts.block_aligned_pitch(cw, bdim, eff_bpb, 64_u64) end
  slice_pitch = if is_buf
    row_pitch
  elsif u_fmts.dxgi_format_is_planar_yuv?(fmt) && row_pitch >= 2_u64 && row_pitch <= 65536_u64 && ch >= 2_u64 && ch <= 8192_u64
    u_fmts.planar_yuv_total_bytes(row_pitch, ch)
  else
    u_fmts.subresource_slice_bytes(row_pitch, ch, bdim)
  end
  is_primary = !Ffi.null?(p_prim)
  is_shared = (misc & (u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED | u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE | u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED_KEYEDMUTEX)) != 0_u32
  is_presentable = is_primary || (bf & (u_ddi.D3D10_DDI_BIND_PRESENT | u_ddi.D3D10_DDI_BIND_RENDER_TARGET)) != 0_u32
  needs_kmd_alloc = is_shared || is_presentable
  alloc_sz = slice_pitch * (if arr_sz > 0_u32 then arr_sz.to_u64 else 1_u64 end)

  mut hh = u_sm.device_alloc_host_handle!(h_device)
  mut gid = if is_shared && !u_sm.device_gpu_ready?(h_device) then u_sm.device_alloc_global_surf_id!(h_device) else 0_u64 end
  mut vk_buf_h: UInt64 = 0_u64
  mut vk_img_h: UInt64 = 0_u64
  mut vk_mem_h: UInt64 = 0_u64
  mut vk_mem_sz: UInt64 = alloc_sz
  mut is_hv: UInt32 = if use_vk_buf || is_dynamic || mf != 0_u32 then 1_u32 else 0_u32 end

  if u_sm.device_gpu_ready?(h_device)
    mut cli = u_sm.device_load_gpu_cli(h_device)
    mut reqs = cc_gw.VkMemReqs.empty
    if use_vk_buf
      eff_sz = if alloc_sz > 0_u64 then alloc_sz else 256_u64 end
      buf_usage = u_sm.umd11_buffer_usage_flags(is_buf, misc)
      if cli.create_buffer!(eff_sz, buf_usage, 0_u32, mut vk_buf_h) == cc_gw.VK_SUCCESS && vk_buf_h != 0_u64
        mut buf_bound = false
        if cli.get_buffer_mem_reqs!(vk_buf_h, mut reqs) == cc_gw.VK_SUCCESS
          # Always allocate HOST_VISIBLE memory for all VkBuffers (including D3D11_USAGE_DEFAULT
          # CB/VB/IBs with pInitialDataUP == NULL) so UpdateSubresource & Map/Unmap always succeed!
          is_hv = 1_u32
          mt = cli.find_host_visible_mt(reqs.memory_type_bits)
          if cli.allocate_memory!(reqs.size, mt, 0_u32, 0_u64, vk_buf_h, mut vk_mem_h) == cc_gw.VK_SUCCESS && vk_mem_h != 0_u64
            if cli.bind_buffer_memory2!(vk_buf_h, vk_mem_h, 0_u64) == cc_gw.VK_SUCCESS
              buf_bound = true
              vk_mem_sz = reqs.size
              hh = vk_buf_h
              if !Ffi.null?(p_init)
                src_mem = u_hcmd.read_ptr_at(p_init, 0_u64)
                if !Ffi.null?(src_mem) && alloc_sz > 0_u64
                  _ = u_sm.gpu_write_memory_chunked!(mut cli, vk_mem_h, 0_u64, src_mem, alloc_sz)
                end
              end
            end
          end
        end
        if !buf_bound
          if vk_buf_h != 0_u64 then _ = cli.destroy_buffer!(vk_buf_h) end
          if vk_mem_h != 0_u64 then _ = cli.free_memory!(vk_mem_h) end
          vk_buf_h = 0_u64
          vk_mem_h = 0_u64
        end
      end
    else
      img_type = if dim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D
        0_i32
      elsif dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D
        2_i32
      else
        1_i32
      end
      eff_vk_fmt = if vk_fmt != 0_u32 then vk_fmt.to_i32 else u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32 end
      is_depth = dxgi_format_is_depth?(fmt)
      want_rt = !is_depth && ((bf & u_ddi.D3D10_DDI_BIND_RENDER_TARGET) != 0_u32 || (u_fmts.dxgi_format_block_dim(fmt) == 1_u32 && !u_fmts.dxgi_format_is_planar_yuv?(fmt)))
      want_uav = !is_depth && !u_fmts.dxgi_format_is_planar_yuv?(fmt) && u_fmts.dxgi_format_block_dim(fmt) == 1_u32 && (bf & u_ddi.D3D11_DDI_BIND_UNORDERED_ACCESS) != 0_u32
      img_usage = cc_gw.VK_IMAGE_USAGE_TRANSFER_SRC | cc_gw.VK_IMAGE_USAGE_TRANSFER_DST | cc_gw.VK_IMAGE_USAGE_SAMPLED |
        (if is_depth then cc_gw.VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT elsif want_rt then cc_gw.VK_IMAGE_USAGE_COLOR_ATTACHMENT else 0_u32 end) |
        (if want_uav then cc_gw.VK_IMAGE_USAGE_STORAGE else 0_u32 end)
      img_layers = if img_type == 2_i32 then 1_u32 else eff_layers end
      img_depth = if img_type == 2_i32 then d else 1_u32 end
      # Set VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT (0x08) on non-planar color images so _TYPELESS resources
      # and _SRGB/_UNORM view reinterpretation (DWM/WinUI/SwapChains!) always pass vkCreateImageView!
      img_flags = if !is_depth && !u_fmts.dxgi_format_is_planar_yuv?(fmt) then 0x0000_0008_u32 else 0_u32 end
      rc_img = cli.create_image!(img_flags, img_type, eff_vk_fmt, w, h, img_depth, eff_mips, img_layers, eff_samples, 0_i32, img_usage, 0_i32, mut vk_img_h)
      if rc_img == cc_gw.VK_SUCCESS && vk_img_h != 0_u64
        mut img_bound = false
        if cli.get_image_mem_reqs!(vk_img_h, mut reqs) == cc_gw.VK_SUCCESS
          mt = cli.find_device_local_mt(reqs.memory_type_bits)
          if cli.allocate_memory!(reqs.size, mt, 0_u32, vk_img_h, 0_u64, mut vk_mem_h) == cc_gw.VK_SUCCESS && vk_mem_h != 0_u64
            if cli.bind_image_memory2!(vk_img_h, vk_mem_h, 0_u64) == cc_gw.VK_SUCCESS
              img_bound = true
              vk_mem_sz = reqs.size
              hh = vk_img_h
              # Export EVERY shared, primary, or render-target VkImage to host SharedResourceTable (0x0160)
              # so BOTH IDXGIResource1::CreateSharedHandle (Brave/ANGLE/DWM) AND KMD pfnPresentCb (0x0B04)
              # resolve the exact physical RTX GPU VkImage!
              if needs_kmd_alloc
                mut exp_gid: UInt64 = 0_u64
                if cli.export_shared_surface!(vk_img_h, w, h, eff_vk_fmt, img_usage, mut exp_gid) == cc_gw.VK_SUCCESS && exp_gid != 0_u64
                  gid = exp_gid
                end
              end
            end
          end
        end
        if !img_bound
          if vk_img_h != 0_u64 then _ = cli.destroy_image!(vk_img_h) end
          if vk_mem_h != 0_u64 then _ = cli.free_memory!(vk_mem_h) end
          vk_img_h = 0_u64
          vk_mem_h = 0_u64
        end
      end
    end
    u_sm.device_store_gpu_cli!(h_device, cli)
  end

  # Register real dxgkrnl allocation via pKTCallbacks->pfnAllocateCb for shared / primary / presentable resources!
  mut kmt_alloc_h: UInt32 = hh.to_u32
  mut km_res_h: UInt32 = 0_u32
  mut has_kmd_alloc: UInt32 = 0_u32
  if needs_kmd_alloc
    p_kt = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :p_kt_callbacks]())
    h_rt_dev = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :h_rt_device]())
    if !Ffi.null?(p_kt) && !Ffi.null?(h_rt_dev)
      pfn_alloc = u_hcmd.read_vtable_slot(p_kt, u_hcmd.KTCB_ALLOCATE)
      if !Ffi.null?(pfn_alloc)
        mut hlpd_flags: UInt32 = 0_u32
        if is_primary then hlpd_flags = hlpd_flags | u_ddi.HLPD_FLAG_PRIMARY end
        if is_shared then hlpd_flags = hlpd_flags | u_ddi.HLPD_FLAG_SHARED end
        if (misc & u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE) != 0_u32 then hlpd_flags = hlpd_flags | u_ddi.HLPD_FLAG_NT_HANDLE end
        if (misc & u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED_KEYEDMUTEX) != 0_u32 then hlpd_flags = hlpd_flags | u_ddi.HLPD_FLAG_KEYED_MUTEX end
        if is_staging then hlpd_flags = hlpd_flags | u_ddi.HLPD_FLAG_STAGING end
        priv_sz_bytes = if vk_mem_sz > 0_u64 then vk_mem_sz else alloc_sz end
        mut priv = u_hcmd.build_umd_private_data(
          gid, w, h, eff_layers, eff_mips, fmt, row_pitch.to_u32, eff_samples,
          hlpd_flags, bf, priv_sz_bytes
        )
        vidpn_src = if is_primary
          u_hcmd.read_u32_at(p_prim, Mem.offset_of[u_ddi.DxgiDdiPrimaryDesc, :VidPnSourceId]())
        else
          0_u32
        end
        alloc_flags = if is_primary then u_ddi.D3DDDI_ALLOCATIONINFO_FLAG_PRIMARY else 0_u32 end
        priv_len = Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]().to_u32
        mut alloc_info = u_ddi.D3dDdiAllocationInfo.new(
          hAllocation: 0_u32,
          pSystemMem: Ffi.null,
          pPrivateDriverData: Mem.addr_of(priv),
          PrivateDriverDataSize: priv_len,
          VidPnSourceId: vidpn_src,
          Flags: alloc_flags
        )
        mut cb_alloc = u_ddi.D3dDdiCbAllocate.new(
          pPrivateDriverData: Mem.addr_of(priv),
          PrivateDriverDataSize: priv_len,
          hResource: h_rt_resource,
          hKMResource: 0_u32,
          NumAllocations: 1_u32,
          pAllocationInfo: Mem.addr_of(alloc_info)
        )
        hr_alloc = u_hcmd.invoke_kt_cb!(p_kt, u_hcmd.KTCB_ALLOCATE, h_rt_dev, Mem.addr_of(cb_alloc))
        if hr_alloc >= 0_i32 && alloc_info.hAllocation != 0_u32
          kmt_alloc_h = alloc_info.hAllocation
          km_res_h = cb_alloc.hKMResource
          has_kmd_alloc = 1_u32
          if gid == 0_u64 && priv.global_surf_id != 0_u64
            gid = priv.global_surf_id
          end
        elsif hr_alloc < 0_i32
          u_sm.device_set_error!(h_device, hr_alloc)
        end
      end
    end
  end

  mut res = u_sm.Umd11Resource.new(
    magic: u_sm.UMD11_RESOURCE_MAGIC, dimension: dim, usage: usg, bind_flags: bf, map_flags: mf,
    misc_flags: misc, dxgi_format: fmt, vk_format: vk_fmt, width: w, height: h,
    depth_or_layers: eff_layers, mip_levels: eff_mips, sample_count: eff_samples,
    row_pitch: row_pitch.to_u32, slice_pitch: slice_pitch.to_u32, min_lod_bits: 0_u32,
    priority: 0_u32, offered: 0_u32, staging_busy: 0_u32,
    a8_swizzle: if u_fmts.dxgi_format_a8_swizzle_needed?(fmt) then 1_u32 else 0_u32 end,
    is_buffer: if use_vk_buf then 1_u32 else 0_u32 end,
    is_staging: if is_staging then 1_u32 else 0_u32 end,
    is_host_visible: is_hv,
    vk_layout: cc_gw.VK_IMAGE_LAYOUT_UNDEFINED,
    vk_buf_h: vk_buf_h, vk_img_h: vk_img_h, vk_mem_h: vk_mem_h,
    host_handle: hh, global_surf_id: gid,
    h_rt_resource: h_rt_resource,
    d3dkmt_alloc_handle: kmt_alloc_h,
    h_km_resource: km_res_h,
    has_kmd_alloc: has_kmd_alloc,
    is_opened_res: 0_u32,
    keyed_mutex_sync_id_lo: 0_u32, keyed_mutex_sync_id_hi: 0_u32,
    dynamic_ring_off_lo: 0_u32, dynamic_ring_off_hi: 0_u32,
    allocation_size: alloc_sz, vk_mem_size: vk_mem_sz,
    map_cpu_ptr: Ffi.null, map_cpu_size: 0_u64, map_mode: 0_u32, byte_stride: byte_stride,
    dyn_shadow_ptr: Ffi.null, dyn_clean_ptr: Ffi.null, dyn_shadow_size: 0_u64, dyn_shadow_valid: 0_u32, _pad_dyn: 0_u32
  )
  u_hcmd.mem_copy!(h_resource, Mem.addr_of(res), Mem.size_of[u_sm.Umd11Resource]())

  # Upload initial texture data for ALL subresources (mip levels * array slices) onto the host-GPU VkImage!
  if !use_vk_buf && !Ffi.null?(p_init) && vk_img_h != 0_u64
    sub_stride = Mem.size_of[RawPtr]() + 8_u64
    total_subs_r = eff_mips * (if dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 else eff_layers end)
    total_subs = if total_subs_r > 256_u32 then 256_u32 elsif total_subs_r > 0_u32 then total_subs_r else 1_u32 end
    mut sub_i: UInt32 = 0_u32
    while sub_i < total_subs
      sp_init = Ffi.ptr_add(p_init, sub_i.to_u64 * sub_stride)
      src_mem = u_hcmd.read_ptr_at(sp_init, 0_u64)
      src_pitch = u_hcmd.read_u32_at(sp_init, Mem.size_of[RawPtr]())
      if !Ffi.null?(src_mem)
        upload_bytes_to_gpu_image!(h_device, h_resource, sub_i, Ffi.null, src_mem, src_pitch)
      end
      sub_i += 1_u32
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_open_resource(h_device: RawPtr, p_open_res: RawPtr, h_resource: RawPtr, h_rt_resource: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_resource)
  priv_sz = Mem.size_of[u_ddi.HeliosUmdPrivateDriverData]()
  mut priv = u_hcmd.build_umd_private_data(0_u64, 1_u32, 1_u32, 1_u32, 1_u32, u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM, 4_u32, 1_u32, u_ddi.HLPD_FLAG_SHARED, 0_u32, 4096_u64)
  mut found_priv = false
  mut kmt_alloc_h: UInt32 = 0_u32
  mut km_res_h: UInt32 = 0_u32

  if !Ffi.null?(p_open_res)
    # 1. Legacy direct-HLPD pointer compatibility (unit tests)
    first_u32 = u_hcmd.read_u32_at(p_open_res, 0_u64)
    if first_u32 == u_ddi.HELIOS_UMD_PRIVATE_DATA_MAGIC
      mut cand = priv
      u_hcmd.mem_copy!(Mem.addr_of(cand), p_open_res, priv_sz)
      if u_ddi.helios_umd_priv_header_valid?(cand.magic, cand.version, cand.sample_count)
        priv = cand
        found_priv = true
      end
    else
      # 2. Exact WDK D3D10DDIARG_OPENRESOURCE parsing (per-allocation pOpenAllocationInfo[0] + per-resource pPrivateDriverData)
      num_allocs = u_hcmd.read_u32_at(p_open_res, Mem.offset_of[u_ddi.D3d10DdiArgOpenResource, :NumAllocations]())
      p_alloc_arr = u_hcmd.read_ptr_at(p_open_res, Mem.offset_of[u_ddi.D3d10DdiArgOpenResource, :pOpenAllocationInfo]())
      km_res_h = u_hcmd.read_u32_at(p_open_res, Mem.offset_of[u_ddi.D3d10DdiArgOpenResource, :hKMResource]())
      res_priv_ptr = u_hcmd.read_ptr_at(p_open_res, Mem.offset_of[u_ddi.D3d10DdiArgOpenResource, :pPrivateDriverData]())
      res_priv_len = u_hcmd.read_u32_at(p_open_res, Mem.offset_of[u_ddi.D3d10DdiArgOpenResource, :PrivateDriverDataSize]())

      if num_allocs > 0_u32 && !Ffi.null?(p_alloc_arr)
        kmt_alloc_h = u_hcmd.read_u32_at(p_alloc_arr, Mem.offset_of[u_ddi.D3dDdiOpenAllocationInfo, :hAllocation]())
        alloc_priv_ptr = u_hcmd.read_ptr_at(p_alloc_arr, Mem.offset_of[u_ddi.D3dDdiOpenAllocationInfo, :pPrivateDriverData]())
        alloc_priv_len = u_hcmd.read_u32_at(p_alloc_arr, Mem.offset_of[u_ddi.D3dDdiOpenAllocationInfo, :PrivateDriverDataSize]())
        if !Ffi.null?(alloc_priv_ptr) && alloc_priv_len.to_u64 >= priv_sz
          mut cand = priv
          u_hcmd.mem_copy!(Mem.addr_of(cand), alloc_priv_ptr, priv_sz)
          if u_ddi.helios_umd_priv_header_valid?(cand.magic, cand.version, cand.sample_count)
            priv = cand
            found_priv = true
          end
        end
      end
      if !found_priv && !Ffi.null?(res_priv_ptr) && res_priv_len.to_u64 >= priv_sz
        mut cand = priv
        u_hcmd.mem_copy!(Mem.addr_of(cand), res_priv_ptr, priv_sz)
        if u_ddi.helios_umd_priv_header_valid?(cand.magic, cand.version, cand.sample_count)
          priv = cand
          found_priv = true
        end
      end
    end
  end

  # If dxgkrnl handed back a standard allocation (e.g. DWM SharedPrimarySurface) whose cached
  # private data still has global_surf_id == 0, resolve the authoritative host gid from KMD via ESC_ALLOC_GET_GLOBAL_ID!
  if priv.global_surf_id == 0_u64 && kmt_alloc_h != 0_u32
    p_kt = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :p_kt_callbacks]())
    if !Ffi.null?(p_kt)
      pfn_esc = u_hcmd.read_vtable_slot(p_kt, u_hcmd.KTCB_ESCAPE)
      if !Ffi.null?(pfn_esc)
        adp_p = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :adapter_ptr]())
        h_rt_adp = if !Ffi.null?(adp_p) then u_hcmd.read_ptr_at(adp_p, Mem.offset_of[u_sm.Umd11Adapter, :h_rt_adapter]()) else Ffi.null end
        h_rt_dev = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :h_rt_device]())
        mut esc_gid = cc_wabi.HeliosKmdEscapeAllocGlobalId.create(kmt_alloc_h)
        if cc_tr.escape_alloc_get_global_id!(pfn_esc, h_rt_adp, h_rt_dev, Ffi.null, kmt_alloc_h, mut esc_gid) == 0_i32 && esc_gid.global_surf_id != 0_u64
          priv.global_surf_id = esc_gid.global_surf_id
        end
      end
    end
  end

  mut hh = u_sm.device_alloc_host_handle!(h_device)
  mut vk_img_h: UInt64 = 0_u64
  mut eff_w = priv.width
  mut eff_h = priv.height
  if u_sm.device_gpu_ready?(h_device) && priv.global_surf_id != 0_u64
    mut cli = u_sm.device_load_gpu_cli(h_device)
    mut info = cc_vk.SharedSurfaceImportInfo.new(vk_result: -13_i32, width: 0_u32, height: 0_u32, vk_format: 0_i32, usage: 0_u32)
    rc_imp = cli.import_shared_surface!(priv.global_surf_id, mut vk_img_h, mut info)
    if rc_imp == cc_gw.VK_SUCCESS && vk_img_h != 0_u64
      hh = vk_img_h
      if info.width > 0_u32 && info.height > 0_u32
        eff_w = info.width
        eff_h = info.height
      end
    end
    u_sm.device_store_gpu_cli!(h_device, cli)
  end
  has_kmd = if kmt_alloc_h != 0_u32 then 1_u32 else 0_u32 end
  eff_kmt = if kmt_alloc_h != 0_u32 then kmt_alloc_h else hh.to_u32 end

  mut res = u_sm.Umd11Resource.new(
    magic: u_sm.UMD11_RESOURCE_MAGIC, dimension: u_ddi.D3D10DDIRESOURCE_TEXTURE2D,
    usage: u_ddi.D3D10_DDI_USAGE_DEFAULT,
    bind_flags: u_ddi.D3D10_DDI_BIND_SHADER_RESOURCE | u_ddi.D3D10_DDI_BIND_RENDER_TARGET,
    map_flags: 0_u32,
    misc_flags: u_ddi.D3D10_DDI_RESOURCE_MISC_SHARED | u_ddi.D3D11_DDI_RESOURCE_MISC_SHARED_NTHANDLE,
    dxgi_format: priv.dxgi_format, vk_format: priv.vk_format, width: eff_w, height: eff_h,
    depth_or_layers: priv.depth_or_layers, mip_levels: priv.mip_levels, sample_count: priv.sample_count,
    row_pitch: priv.pitch, slice_pitch: priv.allocation_size.to_u32, min_lod_bits: 0_u32,
    priority: 0_u32, offered: 0_u32, staging_busy: 0_u32,
    a8_swizzle: if u_fmts.dxgi_format_a8_swizzle_needed?(priv.dxgi_format) then 1_u32 else 0_u32 end,
    is_buffer: 0_u32, is_staging: 0_u32, is_host_visible: 0_u32,
    # Opened shared surfaces already contain live producer pixels in GENERAL layout — NEVER start
    # at UNDEFINED, which allows NVIDIA Ampere DCC to discard pixel contents on first SRV barrier!
    vk_layout: cc_gw.VK_IMAGE_LAYOUT_GENERAL,
    vk_buf_h: 0_u64, vk_img_h: vk_img_h, vk_mem_h: 0_u64,
    host_handle: hh, global_surf_id: priv.global_surf_id,
    h_rt_resource: h_rt_resource,
    d3dkmt_alloc_handle: eff_kmt,
    h_km_resource: km_res_h,
    has_kmd_alloc: has_kmd,
    is_opened_res: 1_u32,
    keyed_mutex_sync_id_lo: 0_u32, keyed_mutex_sync_id_hi: 0_u32,
    dynamic_ring_off_lo: 0_u32, dynamic_ring_off_hi: 0_u32,
    allocation_size: priv.allocation_size, vk_mem_size: priv.allocation_size,
    map_cpu_ptr: Ffi.null, map_cpu_size: 0_u64, map_mode: 0_u32, byte_stride: 0_u32,
    dyn_shadow_ptr: Ffi.null, dyn_clean_ptr: Ffi.null, dyn_shadow_size: 0_u64, dyn_shadow_valid: 0_u32, _pad_dyn: 0_u32
  )
  u_hcmd.mem_copy!(h_resource, Mem.addr_of(res), Mem.size_of[u_sm.Umd11Resource]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_resource(h_device: RawPtr, h_resource: RawPtr)
  return if Ffi.null?(h_resource)
  mp = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr]())
  msz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_size]())
  dsh = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr]())
  dcl = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
  dsz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_size]())
  if !Ffi.null?(mp) && mp != dsh
    cc_heap.win_heap_free(mp, msz, 64_u64)
  end
  u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr](), Ffi.null)
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_size](), 0_u64)
  if !Ffi.null?(dsh)
    cc_heap.win_heap_free(dsh, dsz, 64_u64)
    u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr](), Ffi.null)
  end
  if !Ffi.null?(dcl)
    cc_heap.win_heap_free(dcl, dsz, 64_u64)
    u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr](), Ffi.null)
  end
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_size](), 0_u64)
  u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 0_u32)
  if !Ffi.null?(h_device)
    has_kmd = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc]())
    if has_kmd != 0_u32
      p_kt = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :p_kt_callbacks]())
      h_rt_dev = u_hcmd.read_ptr_at(h_device, Mem.offset_of[u_sm.Umd11Device, :h_rt_device]())
      h_rt_res = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :h_rt_resource]())
      mut kmt_h = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle]())
      if !Ffi.null?(p_kt) && !Ffi.null?(h_rt_dev)
        if !Ffi.null?(h_rt_res)
          mut dealloc = u_ddi.D3dDdiCbDeallocate.new(hResource: h_rt_res, NumAllocations: 0_u32, HandleList: Ffi.null)
          _ = u_hcmd.invoke_kt_cb!(p_kt, u_hcmd.KTCB_DEALLOCATE, h_rt_dev, Mem.addr_of(dealloc))
        elsif kmt_h != 0_u32
          mut dealloc = u_ddi.D3dDdiCbDeallocate.new(hResource: Ffi.null, NumAllocations: 1_u32, HandleList: Mem.addr_of(kmt_h))
          _ = u_hcmd.invoke_kt_cb!(p_kt, u_hcmd.KTCB_DEALLOCATE, h_rt_dev, Mem.addr_of(dealloc))
        end
      end
      u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :has_kmd_alloc](), 0_u32)
      u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :d3dkmt_alloc_handle](), 0_u32)
      u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :h_km_resource](), 0_u32)
      u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :h_rt_resource](), Ffi.null)
    end
  end
  buf_h = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
  if !Ffi.null?(h_device)
    u_sm.device_unbind_destroyed_handle!(h_device, h_resource, buf_h, 0_u32)
  end
  if !Ffi.null?(h_device) && u_sm.device_gpu_ready?(h_device)
    img_h = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
    mem_h = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h]())
    if buf_h != 0_u64 || img_h != 0_u64 || mem_h != 0_u64
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
      mut cli = u_sm.device_load_gpu_cli(h_device)
      if buf_h != 0_u64 then _ = cli.destroy_buffer!(buf_h) end
      if img_h != 0_u64 then _ = cli.destroy_image!(img_h) end
      if mem_h != 0_u64 then _ = cli.free_memory!(mem_h) end
      u_sm.device_store_gpu_cli!(h_device, cli)
    end
  end
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h](), 0_u64)
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h](), 0_u64)
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h](), 0_u64)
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
  _ = map_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_resource) || Ffi.null?(p_mapped)
  alloc_sz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
  sz = if alloc_sz > 0_u64 then alloc_sz else 256_u64 end
  bf = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :bind_flags]())
  rp = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]())
  sp = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :slice_pitch]())

  # Update lock-free dynamic staging ring telemetry for MAP_DISCARD / MAP_NO_OVERWRITE
  align = if (bf & u_ddi.D3D10_DDI_BIND_CONSTANT_BUFFER) != 0_u32 then u_ring.CB_OFFSET_ALIGN else u_ring.VB_IB_OFFSET_ALIGN end
  rptr = Ffi.ptr_add(h_device, Mem.offset_of[u_sm.Umd11Device, :dyn_ring]())
  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Mem.addr_of(dr), rptr, Mem.size_of[u_ring.DynamicStagingRing]())
  lo_off = Mem.offset_of[u_sm.Umd11Resource, :dynamic_ring_off_lo]()
  hi_off = Mem.offset_of[u_sm.Umd11Resource, :dynamic_ring_off_hi]()
  if map_type == u_ddi.D3D10_DDI_MAP_WRITE_DISCARD
    al = dr.alloc_discard!(sz, align)
    if al.ok != 0_u32
      u_hcmd.write_u32_at!(h_resource, lo_off, (al.shm_va_offset & 0xFFFF_FFFF_u64).to_u32)
      u_hcmd.write_u32_at!(h_resource, hi_off, ((al.shm_va_offset >> 32_u64) & 0xFFFF_FFFF_u64).to_u32)
    end
  elsif map_type == u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE
    dr.record_no_overwrite!
  end
  u_hcmd.mem_copy!(rptr, Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())

  # Bug H1 + Fase 2.3: Persistent CPU shadow + dirty-span/dirty-row diff for USAGE_DYNAMIC buffers
  # AND single-mip, single-layer, non-BC USAGE_DYNAMIC Texture2D (<= 8 MiB) -> 0 GPU readbacks on NOOVERWRITE!
  is_buf = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
  usg = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :usage]())
  dim = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
  raw_ml = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  raw_layers = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  fmt = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  tex_w = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :width]())
  tex_h = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :height]())
  is_bc = u_fmts.dxgi_format_block_dim(fmt) > 1_u32
  is_dyn_buf = is_buf && usg == u_ddi.D3D10_DDI_USAGE_DYNAMIC && sz <= 16_777_216_u64
  is_dyn_tex2d = dim == u_ddi.D3D10DDIRESOURCE_TEXTURE2D && subres == 0_u32 &&
    tex_w > 0_u32 && tex_h > 0_u32 && rp > 0_u32 && rp.to_u64 * tex_h.to_u64 <= sz &&
    u_sm.dynamic_tex2d_shadow_eligible?(is_buf, usg, raw_ml, raw_layers, is_bc, sz)
  use_dyn_shadow = is_dyn_buf || is_dyn_tex2d
  mut map_buf = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr]())
  if use_dyn_shadow
    mut dsh = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr]())
    mut dcl = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
    if Ffi.null?(dsh)
      dsh = cc_heap.win_heap_alloc_zeroed(sz, 64_u64)
      if !Ffi.null?(dsh)
        dcl = cc_heap.win_heap_alloc_zeroed(sz, 64_u64)
        u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr](), dsh)
        u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr](), dcl)
        u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_size](), sz)
        u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 0_u32)
      end
    end
    if !Ffi.null?(dsh)
      map_buf = dsh
    end
  end
  if Ffi.null?(map_buf)
    map_buf = cc_heap.win_heap_alloc_zeroed(sz, 64_u64)
  end
  if Ffi.null?(map_buf)
    u_hcmd.write_ptr_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :pData](), Ffi.null)
    u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :RowPitch](), 0_u32)
    u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :DepthPitch](), 0_u32)
    u_sm.device_set_error!(h_device, u_ddi.E_OUTOFMEMORY)
    return
  end
  sh_valid = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid]()) != 0_u32
  if !Ffi.null?(map_buf) && is_buf && u_sm.dynamic_map_needs_gpu_readback?(is_dyn_buf, sh_valid, map_type)
    mem_h = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h]())
    if u_sm.device_gpu_ready?(h_device) && mem_h != 0_u64
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
      mut cli = u_sm.device_load_gpu_cli(h_device)
      _ = u_sm.gpu_read_memory_chunked!(mut cli, mem_h, 0_u64, map_buf, sz)
      u_sm.device_store_gpu_cli!(h_device, cli)
      if is_dyn_buf
        dcl_r = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
        if !Ffi.null?(dcl_r) then cc_heap.fs_copy_bytes!(dcl_r, map_buf, sz) end
        u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 1_u32)
      end
    end
  elsif !Ffi.null?(map_buf) && !is_buf && map_type != u_ddi.D3D10_DDI_MAP_WRITE_DISCARD
    # Fase 2.3: if persistent Texture2D shadow is valid, MAP_WRITE_NOOVERWRITE / MAP_WRITE needs 0 GPU readbacks!
    if !(is_dyn_tex2d && sh_valid && (map_type == u_ddi.D3D10_DDI_MAP_WRITE_NOOVERWRITE || map_type == u_ddi.D3D10_DDI_MAP_WRITE))
      cur_lay_pre = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
      readback_gpu_image_to_bytes!(h_device, h_resource, subres, map_buf, rp, sz)
      if is_dyn_tex2d && u_sm.device_gpu_ready?(h_device) && cur_lay_pre != cc_gw.VK_IMAGE_LAYOUT_UNDEFINED
        dcl_r = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
        if !Ffi.null?(dcl_r) then cc_heap.fs_copy_bytes!(dcl_r, map_buf, sz) end
        u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 1_u32)
      end
    end
  end

  u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr](), map_buf)
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_size](), if Ffi.null?(map_buf) then 0_u64 else sz end)
  u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_mode](), map_type)
  u_hcmd.write_ptr_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :pData](), map_buf)
  u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :RowPitch](), rp)
  u_hcmd.write_u32_at!(p_mapped, Mem.offset_of[u_ddi.D3d10DdiMappedSubresource, :DepthPitch](), sp)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_unmap(h_device: RawPtr, h_resource: RawPtr, subres: UInt32)
  return if Ffi.null?(h_resource)
  map_buf = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr]())
  map_sz = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_size]())
  map_mode = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_mode]())
  return if Ffi.null?(map_buf)
  dsh = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_ptr]())
  dcl = u_hcmd.read_ptr_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_clean_ptr]())
  using_dyn_shadow = !Ffi.null?(dsh) && map_buf == dsh
  if !Ffi.null?(h_device) && map_mode != u_ddi.D3D10_DDI_MAP_READ && u_sm.device_gpu_ready?(h_device)
    is_buf = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
    if is_buf
      mem_h = u_hcmd.read_u64_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h]())
      if mem_h != 0_u64 && map_sz > 0_u64
        mut up_off: UInt64 = 0_u64
        mut up_len: UInt64 = map_sz
        sh_valid = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid]()) != 0_u32
        if using_dyn_shadow && !Ffi.null?(dcl) && sh_valid
          # Dirty-span scan in 8-byte words: uploads ONLY modified bytes (e.g. 64B append instead of 1 MiB)!
          words = map_sz / 8_u64
          mut first_w: UInt64 = words
          mut last_w: UInt64 = 0_u64
          mut wi: UInt64 = 0_u64
          while wi < words
            off8 = wi * 8_u64
            if u_hcmd.read_u64_at(map_buf, off8) != u_hcmd.read_u64_at(dcl, off8)
              if first_w == words then first_w = wi end
              last_w = wi + 1_u64
            end
            wi += 1_u64
          end
          mut first_b: UInt64 = if first_w < words then first_w * 8_u64 else map_sz end
          mut last_b: UInt64 = last_w * 8_u64
          mut bi: UInt64 = words * 8_u64
          while bi < map_sz
            if Mem.volatile_read_u8(Ffi.ptr_add(map_buf, bi.to_i64)) != Mem.volatile_read_u8(Ffi.ptr_add(dcl, bi.to_i64))
              if bi < first_b then first_b = bi end
              last_b = bi + 1_u64
            end
            bi += 1_u64
          end
          if first_b < last_b
            up_off = first_b
            up_len = last_b - first_b
          else
            up_len = 0_u64
          end
        end
        if up_len > 0_u64
          # Bug H1: MAP_WRITE_NOOVERWRITE on dynamic buffers needs ZERO GPU stall!
          if u_sm.dynamic_unmap_needs_gpu_stall?(using_dyn_shadow, map_mode)
            _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
          end
          mut cli = u_sm.device_load_gpu_cli(h_device)
          _ = u_sm.gpu_write_memory_chunked!(mut cli, mem_h, up_off, Ffi.ptr_add(map_buf, up_off.to_i64), up_len)
          u_sm.device_store_gpu_cli!(h_device, cli)
          if using_dyn_shadow && !Ffi.null?(dcl)
            cc_heap.fs_copy_bytes!(Ffi.ptr_add(dcl, up_off.to_i64), Ffi.ptr_add(map_buf, up_off.to_i64), up_len)
          end
        end
        if using_dyn_shadow
          u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 1_u32)
        end
      end
    else
      # Dynamic/mapped Texture2D (DirectWrite A8 glyph atlases, D2D bitmaps, Wallpaper, WinUI!):
      # Fase 2.3: when persistent CPU shadow is valid, scan dirty rows (y_min..y_max) against
      # dyn_clean_ptr and upload ONLY the modified sub-rect (0, y_min, width, y_max - y_min)!
      rp = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]())
      tex_w = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :width]())
      tex_h = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :height]())
      sh_valid = u_hcmd.read_u32_at(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid]()) != 0_u32
      if using_dyn_shadow && !Ffi.null?(dcl) && sh_valid && subres == 0_u32 && tex_w > 0_u32 && tex_h > 0_u32 && rp > 0_u32 && rp.to_u64 * tex_h.to_u64 <= map_sz
        rp64 = rp.to_u64
        row_words = rp64 / 8_u64
        mut y_min: UInt32 = tex_h
        mut y_max: UInt32 = 0_u32
        mut y: UInt32 = 0_u32
        while y < tex_h
          row_off = y.to_u64 * rp64
          mut dirty = false
          mut wi: UInt64 = 0_u64
          while wi < row_words
            off8 = row_off + wi * 8_u64
            if u_hcmd.read_u64_at(map_buf, off8) != u_hcmd.read_u64_at(dcl, off8)
              dirty = true
              break
            end
            wi += 1_u64
          end
          if !dirty
            mut bi: UInt64 = row_words * 8_u64
            while bi < rp64
              off1 = row_off + bi
              if Mem.volatile_read_u8(Ffi.ptr_add(map_buf, off1.to_i64)) != Mem.volatile_read_u8(Ffi.ptr_add(dcl, off1.to_i64))
                dirty = true
                break
              end
              bi += 1_u64
            end
          end
          if dirty
            if y_min == tex_h then y_min = y end
            y_max = y + 1_u32
          end
          y += 1_u32
        end
        if y_min < y_max
          dirty_off = y_min.to_u64 * rp64
          dirty_len = (y_max - y_min).to_u64 * rp64
          mut dirty_box = u_ddi.D3d10DdiBox.new(
            left: 0_i32, top: y_min.to_i32, front: 0_i32,
            right: tex_w.to_i32, bottom: y_max.to_i32, back: 1_i32
          )
          upload_bytes_to_gpu_image!(h_device, h_resource, subres, Mem.addr_of(dirty_box), Ffi.ptr_add(map_buf, dirty_off.to_i64), rp)
          cc_heap.fs_copy_bytes!(Ffi.ptr_add(dcl, dirty_off.to_i64), Ffi.ptr_add(map_buf, dirty_off.to_i64), dirty_len)
        end
      else
        _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
        upload_bytes_to_gpu_image!(h_device, h_resource, subres, Ffi.null, map_buf, rp)
        if using_dyn_shadow && !Ffi.null?(dcl) && map_sz > 0_u64
          cc_heap.fs_copy_bytes!(dcl, map_buf, map_sz)
        end
      end
      if using_dyn_shadow
        u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :dyn_shadow_valid](), 1_u32)
      end
    end
  end
  if !using_dyn_shadow
    cc_heap.win_heap_free(map_buf, map_sz, 64_u64)
  end
  u_hcmd.write_ptr_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_ptr](), Ffi.null)
  u_hcmd.write_u64_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_cpu_size](), 0_u64)
  u_hcmd.write_u32_at!(h_resource, Mem.offset_of[u_sm.Umd11Resource, :map_mode](), 0_u32)
end

# ============================================================================
# 4. Real GPU Copies, Subresource Updates, Resolve & Discard
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_update_subresource_up(
  h_device: RawPtr, h_dst: RawPtr, dst_subres: UInt32, p_dst_box: RawPtr,
  p_sys_mem_up: RawPtr, row_pitch: UInt32, depth_pitch: UInt32, copy_flags: UInt32
)
  _ = copy_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_dst)
  u_sm.invalidate_resource_dyn_shadow!(h_dst)
  if !Ffi.null?(p_sys_mem_up) && u_sm.device_gpu_ready?(h_device)
    is_buf = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
    if is_buf
      mem_h = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_mem_h]())
      sz = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
      mut dst_off: UInt64 = 0_u64
      mut copy_len: UInt64 = sz
      if !Ffi.null?(p_dst_box)
        bl = u_hcmd.read_u32_at(p_dst_box, 0_u64).to_i32
        br = u_hcmd.read_u32_at(p_dst_box, 12_u64).to_i32
        if bl >= 0_i32 && br > bl && br.to_u64 <= sz
          dst_off = bl.to_u64
          copy_len = (br - bl).to_u64
        else
          copy_len = 0_u64
        end
      end
      if mem_h != 0_u64 && copy_len > 0_u64
        # Flush pending draws referencing this buffer before overwriting in-place!
        _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
        mut cli = u_sm.device_load_gpu_cli(h_device)
        _ = u_sm.gpu_write_memory_chunked!(mut cli, mem_h, dst_off, p_sys_mem_up, copy_len)
        u_sm.device_store_gpu_cli!(h_device, cli)
      end
    else
      upload_bytes_to_gpu_image!(h_device, h_dst, dst_subres, p_dst_box, p_sys_mem_up, row_pitch)
    end
  end
  hh = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :host_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_COPY_BUFFER_TO_IMAGE, hh.to_u32, dst_subres, row_pitch, depth_pitch)
end

#[repr(C)]
pub struct TexCopyRegion
  valid: UInt32
  src_mip: UInt32
  src_layer: UInt32
  dst_mip: UInt32
  dst_layer: UInt32
  src_x: Int32
  src_y: Int32
  dst_x: Int32
  dst_y: Int32
  copy_w: UInt32
  copy_h: UInt32
  src_mips_total: UInt32
  src_layers_total: UInt32
  dst_mips_total: UInt32
  dst_layers_total: UInt32
end

pub trusted def calc_tex_copy_region(
  src_w: UInt32, src_h: UInt32, src_ml: UInt32, src_layers: UInt32, src_subres: UInt32,
  dst_w: UInt32, dst_h: UInt32, dst_ml: UInt32, dst_layers: UInt32, dst_subres: UInt32,
  dst_x: UInt32, dst_y: UInt32, p_src_box: RawPtr, dxgi_fmt: UInt32
) -> TexCopyRegion
  empty = TexCopyRegion.new(
    valid: 0_u32, src_mip: 0_u32, src_layer: 0_u32, dst_mip: 0_u32, dst_layer: 0_u32,
    src_x: 0_i32, src_y: 0_i32, dst_x: 0_i32, dst_y: 0_i32, copy_w: 0_u32, copy_h: 0_u32,
    src_mips_total: 1_u32, src_layers_total: 1_u32, dst_mips_total: 1_u32, dst_layers_total: 1_u32
  )
  return empty if src_w == 0_u32 || src_h == 0_u32 || dst_w == 0_u32 || dst_h == 0_u32
  eff_sml = if src_ml > 0_u32 then src_ml else 1_u32 end
  eff_sl = if src_layers > 0_u32 then src_layers else 1_u32 end
  eff_dml = if dst_ml > 0_u32 then dst_ml else 1_u32 end
  eff_dl = if dst_layers > 0_u32 then dst_layers else 1_u32 end

  smip = src_subres % eff_sml
  slay = src_subres / eff_sml
  dmip = dst_subres % eff_dml
  dlay = dst_subres / eff_dml
  return empty if smip >= 16_u32 || slay >= eff_sl || dmip >= 16_u32 || dlay >= eff_dl

  smw_r = src_w >> smip
  smh_r = src_h >> smip
  smw = if smw_r > 0_u32 then smw_r else 1_u32 end
  smh = if smh_r > 0_u32 then smh_r else 1_u32 end

  dmw_r = dst_w >> dmip
  dmh_r = dst_h >> dmip
  dmw = if dmw_r > 0_u32 then dmw_r else 1_u32 end
  dmh = if dmh_r > 0_u32 then dmh_r else 1_u32 end

  mut sx: Int32 = 0_i32
  mut sy: Int32 = 0_i32
  mut cw: UInt32 = smw
  mut ch: UInt32 = smh
  if !Ffi.null?(p_src_box)
    bl = u_hcmd.read_u32_at(p_src_box, 0_u64).to_i32
    bt = u_hcmd.read_u32_at(p_src_box, 4_u64).to_i32
    bf = u_hcmd.read_u32_at(p_src_box, 8_u64).to_i32
    br = u_hcmd.read_u32_at(p_src_box, 12_u64).to_i32
    bb = u_hcmd.read_u32_at(p_src_box, 16_u64).to_i32
    bk = u_hcmd.read_u32_at(p_src_box, 20_u64).to_i32
    return empty if bl < 0_i32 || bt < 0_i32 || br <= bl || bb <= bt
    return empty if bk != 0_i32 && bk <= bf
    return empty if br.to_u32 > smw || bb.to_u32 > smh
    sx = bl
    sy = bt
    cw = (br - bl).to_u32
    ch = (bb - bt).to_u32
  end

  return empty if dst_x >= dmw || dst_y >= dmh
  if cw > dmw - dst_x then cw = dmw - dst_x end
  if ch > dmh - dst_y then ch = dmh - dst_y end
  return empty if cw == 0_u32 || ch == 0_u32

  raw_bdim = u_fmts.dxgi_format_block_dim(dxgi_fmt).to_u64
  eff_bdim = if raw_bdim > 0_u64 then raw_bdim else 1_u64 end
  if eff_bdim > 1_u64
    return empty if (sx.to_u64 % eff_bdim) != 0_u64 || (sy.to_u64 % eff_bdim) != 0_u64
    return empty if (dst_x.to_u64 % eff_bdim) != 0_u64 || (dst_y.to_u64 % eff_bdim) != 0_u64
  end

  TexCopyRegion.new(
    valid: 1_u32, src_mip: smip, src_layer: slay, dst_mip: dmip, dst_layer: dlay,
    src_x: sx, src_y: sy, dst_x: dst_x.to_i32, dst_y: dst_y.to_i32, copy_w: cw, copy_h: ch,
    src_mips_total: eff_sml, src_layers_total: eff_sl, dst_mips_total: eff_dml, dst_layers_total: eff_dl
  )
end

trusted def emit_real_gpu_copy_region!(
  h_device: RawPtr,
  h_dst: RawPtr,
  dst_subres: UInt32,
  dst_x: UInt32,
  dst_y: UInt32,
  h_src: RawPtr,
  src_subres: UInt32,
  p_src_box: RawPtr
)
  return if !u_sm.device_gpu_ready?(h_device)
  src_is_buf = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
  dst_is_buf = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
  src_buf_h = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
  dst_buf_h = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
  src_img_h = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  dst_img_h = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())

  src_w = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :width]())
  src_h = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :height]())
  src_dim = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
  src_ml = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  src_dl_raw = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  src_layers = if src_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 else src_dl_raw end

  dst_w = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :width]())
  dst_h = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :height]())
  dst_dim = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
  dst_ml = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  dst_dl_raw = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  dst_layers = if dst_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 else dst_dl_raw end

  u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
  mut rec = u_sm.device_load_hcmd_rec(h_device)
  if !src_is_buf && dst_is_buf && src_img_h != 0_u64 && dst_buf_h != 0_u64
    # Real GPU Image -> Staging VkBuffer readback copy (strictly bounds/rowLength checked!)
    fmt = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
    reg = calc_tex_copy_region(src_w, src_h, src_ml, src_layers, src_subres, dst_w, dst_h, dst_ml, dst_layers, dst_subres, dst_x, dst_y, p_src_box, fmt)
    return if reg.valid == 0_u32
    dst_rp = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]())
    row_tex = staging_buf_row_len_texels(dst_rp, fmt)
    return if row_tex != 0_u32 && row_tex < reg.copy_w
    raw_bdim = u_fmts.dxgi_format_block_dim(fmt).to_u64
    eff_bdim = if raw_bdim > 0_u64 then raw_bdim else 1_u64 end
    raw_bpb = u_fmts.dxgi_format_bytes_per_block(fmt).to_u64
    eff_bpb = if raw_bpb > 0_u64 then raw_bpb else 4_u64 end
    copy_row_bytes = ((reg.copy_w.to_u64 + eff_bdim - 1_u64) / eff_bdim) * eff_bpb
    copy_rows = (reg.copy_h.to_u64 + eff_bdim - 1_u64) / eff_bdim
    eff_pitch = if row_tex > 0_u32 && dst_rp.to_u64 >= copy_row_bytes then dst_rp.to_u64 else copy_row_bytes end
    buf_off = (reg.dst_y.to_u64 / eff_bdim) * eff_pitch + (reg.dst_x.to_u64 / eff_bdim) * eff_bpb
    dst_alloc_sz = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
    dst_buf_cap = if dst_alloc_sz > 0_u64 then dst_alloc_sz else 256_u64 end
    return if copy_rows == 0_u64 || copy_rows > 65536_u64 || copy_row_bytes == 0_u64 || copy_row_bytes > 262144_u64
    return if eff_pitch > 262144_u64 || buf_off > 1073741824_u64 || dst_buf_cap > 1073741824_u64
    return if !buf_copy_span_valid?(buf_off, copy_rows, eff_pitch, copy_row_bytes, dst_buf_cap)

    src_lay = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
    aspect = image_aspect_for_dxgi(fmt)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
      src_img_h, src_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspect,
      0_u32, reg.src_mips_total, 0_u32, reg.src_layers_total
    )
    _ = rec.cmd_copy_image_to_buffer2!(
      src_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf_h,
      buf_off, row_tex, 0_u32, aspect, reg.src_mip, reg.src_layer, 1_u32,
      reg.src_x, reg.src_y, 0_i32, reg.copy_w, reg.copy_h, 1_u32
    )
    _ = rec.cmd_pipeline_barrier2_global64!(
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
      u_sm.VK_STAGE2_HOST, u_sm.VK_ACCESS2_HOST_READ
    )
    u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    u_sm.device_store_hcmd_rec!(h_device, rec)
    # Flush & wait on physical RTX GPU so subsequent Map(MAP_READ) pulls exact rendered pixels!
    _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
    return
  elsif !src_is_buf && !dst_is_buf && src_img_h != 0_u64 && dst_img_h != 0_u64
    # Image -> Image copy (honors subresources, p_src_box, dst_x/y, sample count & format compatibility!)
    src_fmt = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
    dst_fmt = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
    src_s_raw = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
    dst_s_raw = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
    src_s = if src_s_raw > 0_u32 then src_s_raw else 1_u32 end
    dst_s = if dst_s_raw > 0_u32 then dst_s_raw else 1_u32 end
    return if src_s != dst_s
    src_asp = image_aspect_for_dxgi(src_fmt)
    dst_asp = image_aspect_for_dxgi(dst_fmt)
    return if src_asp != dst_asp
    return if u_fmts.dxgi_format_block_dim(src_fmt) != u_fmts.dxgi_format_block_dim(dst_fmt)
    return if u_fmts.dxgi_format_bytes_per_block(src_fmt) != u_fmts.dxgi_format_bytes_per_block(dst_fmt)
    reg = calc_tex_copy_region(src_w, src_h, src_ml, src_layers, src_subres, dst_w, dst_h, dst_ml, dst_layers, dst_subres, dst_x, dst_y, p_src_box, src_fmt)
    return if reg.valid == 0_u32
    return if src_img_h == dst_img_h && reg.src_mip == reg.dst_mip && reg.src_layer == reg.dst_layer

    src_lay = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
    dst_lay = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
    if src_img_h == dst_img_h
      _ = rec.cmd_pipeline_barrier2_image64!(
        u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
        u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ | u_sm.VK_ACCESS2_TRANSFER_WRITE,
        src_img_h, src_lay, cc_gw.VK_IMAGE_LAYOUT_GENERAL, src_asp,
        0_u32, reg.src_mips_total, 0_u32, reg.src_layers_total
      )
      _ = rec.cmd_copy_image2!(
        src_img_h, cc_gw.VK_IMAGE_LAYOUT_GENERAL,
        dst_img_h, cc_gw.VK_IMAGE_LAYOUT_GENERAL,
        src_asp, reg.src_mip, reg.src_layer, 1_u32, reg.src_x, reg.src_y, 0_i32,
        dst_asp, reg.dst_mip, reg.dst_layer, 1_u32, reg.dst_x, reg.dst_y, 0_i32,
        reg.copy_w, reg.copy_h, 1_u32
      )
      u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
    else
      _ = rec.cmd_pipeline_barrier2_image64!(
        u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
        u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
        src_img_h, src_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_asp,
        0_u32, reg.src_mips_total, 0_u32, reg.src_layers_total
      )
      _ = rec.cmd_pipeline_barrier2_image64!(
        u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
        u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
        dst_img_h, dst_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dst_asp,
        0_u32, reg.dst_mips_total, 0_u32, reg.dst_layers_total
      )
      _ = rec.cmd_copy_image2!(
        src_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        dst_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        src_asp, reg.src_mip, reg.src_layer, 1_u32, reg.src_x, reg.src_y, 0_i32,
        dst_asp, reg.dst_mip, reg.dst_layer, 1_u32, reg.dst_x, reg.dst_y, 0_i32,
        reg.copy_w, reg.copy_h, 1_u32
      )
      u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
      u_hcmd.write_u32_at!(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
    end
  elsif src_is_buf && !dst_is_buf && src_buf_h != 0_u64 && dst_img_h != 0_u64
    # Staging VkBuffer -> Real GPU Image upload (fixes NVRM Xid 39 Copy Engine OOB / rowLength VUID-00195!)
    fmt = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
    reg = calc_tex_copy_region(src_w, src_h, src_ml, src_layers, src_subres, dst_w, dst_h, dst_ml, dst_layers, dst_subres, dst_x, dst_y, p_src_box, fmt)
    return if reg.valid == 0_u32
    src_rp = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :row_pitch]())
    row_tex = staging_buf_row_len_texels(src_rp, fmt)
    return if row_tex != 0_u32 && row_tex < reg.copy_w
    raw_bdim = u_fmts.dxgi_format_block_dim(fmt).to_u64
    eff_bdim = if raw_bdim > 0_u64 then raw_bdim else 1_u64 end
    raw_bpb = u_fmts.dxgi_format_bytes_per_block(fmt).to_u64
    eff_bpb = if raw_bpb > 0_u64 then raw_bpb else 4_u64 end
    copy_row_bytes = ((reg.copy_w.to_u64 + eff_bdim - 1_u64) / eff_bdim) * eff_bpb
    copy_rows = (reg.copy_h.to_u64 + eff_bdim - 1_u64) / eff_bdim
    eff_pitch = if row_tex > 0_u32 && src_rp.to_u64 >= copy_row_bytes then src_rp.to_u64 else copy_row_bytes end
    buf_off = (reg.src_y.to_u64 / eff_bdim) * eff_pitch + (reg.src_x.to_u64 / eff_bdim) * eff_bpb
    src_alloc_sz = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
    src_buf_cap = if src_alloc_sz > 0_u64 then src_alloc_sz else 256_u64 end
    return if copy_rows == 0_u64 || copy_rows > 65536_u64 || copy_row_bytes == 0_u64 || copy_row_bytes > 262144_u64
    return if eff_pitch > 262144_u64 || buf_off > 1073741824_u64 || src_buf_cap > 1073741824_u64
    return if !buf_copy_span_valid?(buf_off, copy_rows, eff_pitch, copy_row_bytes, src_buf_cap)

    dst_lay = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
    aspect = image_aspect_for_dxgi(fmt)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
      dst_img_h, dst_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect,
      0_u32, reg.dst_mips_total, 0_u32, reg.dst_layers_total
    )
    _ = rec.cmd_copy_buffer_to_image2!(
      src_buf_h, dst_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      buf_off, row_tex, 0_u32, aspect, reg.dst_mip, reg.dst_layer, 1_u32,
      reg.dst_x, reg.dst_y, 0_i32, reg.copy_w, reg.copy_h, 1_u32
    )
    u_hcmd.write_u32_at!(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  elsif src_is_buf && dst_is_buf && src_buf_h != 0_u64 && dst_buf_h != 0_u64
    # Buffer -> Buffer copy (strictly honors p_src_box left..right and dst_x!)
    s_sz = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
    d_sz = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
    mut src_off: UInt64 = 0_u64
    dst_off: UInt64 = dst_x.to_u64
    mut n: UInt64 = 0_u64
    if !Ffi.null?(p_src_box)
      bl = u_hcmd.read_u32_at(p_src_box, 0_u64).to_i32
      br = u_hcmd.read_u32_at(p_src_box, 12_u64).to_i32
      if bl >= 0_i32 && br > bl && br.to_u64 <= s_sz && dst_off < d_sz
        cand_n = (br - bl).to_u64
        if cand_n <= d_sz - dst_off
          src_off = bl.to_u64
          n = cand_n
        end
      end
    elsif dst_off < d_sz
      rem_d = d_sz - dst_off
      n = if s_sz < rem_d then s_sz else rem_d end
    end
    if n > 0_u64 && (src_buf_h != dst_buf_h || src_off + n <= dst_off || dst_off + n <= src_off)
      _ = rec.cmd_pipeline_barrier2_global64!(
        u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
        u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ | u_sm.VK_ACCESS2_TRANSFER_WRITE
      )
      _ = rec.cmd_copy_buffer2!(src_buf_h, dst_buf_h, src_off, dst_off, n)
      _ = rec.cmd_pipeline_barrier2_global64!(
        u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
        u_sm.VK_STAGE2_ALL_COMMANDS | u_sm.VK_STAGE2_HOST,
        u_sm.VK_ACCESS2_MEMORY_READ | u_sm.VK_ACCESS2_MEMORY_WRITE | u_sm.VK_ACCESS2_HOST_READ
      )
    end
  end
  u_sm.device_store_hcmd_rec!(h_device, rec)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_copy(h_device: RawPtr, h_dst: RawPtr, h_src: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.invalidate_resource_dyn_shadow!(h_dst)
  emit_real_gpu_copy_region!(h_device, h_dst, 0_u32, 0_u32, 0_u32, h_src, 0_u32, Ffi.null)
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
  _ = dst_z; _ = copy_flags
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.invalidate_resource_dyn_shadow!(h_dst)
  emit_real_gpu_copy_region!(h_device, h_dst, dst_subres, dst_x, dst_y, h_src, src_subres, p_src_box)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_COPY_IMAGE, dst_subres, src_subres, dst_x, dst_y)
end

trusted def emit_real_gpu_resolve_subresource!(
  h_device: RawPtr,
  h_dst: RawPtr,
  dst_subres: UInt32,
  h_src: RawPtr,
  src_subres: UInt32
)
  return if !u_sm.device_gpu_ready?(h_device)
  src_img_h = u_hcmd.read_u64_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  dst_img_h = u_hcmd.read_u64_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  return if src_img_h == 0_u64 || dst_img_h == 0_u64 || src_img_h == dst_img_h

  src_w = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :width]())
  src_h = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :height]())
  src_ml = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  src_layers = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  dst_w = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :width]())
  dst_h = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :height]())
  dst_ml = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
  dst_layers = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
  src_fmt = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  reg = calc_tex_copy_region(src_w, src_h, src_ml, src_layers, src_subres, dst_w, dst_h, dst_ml, dst_layers, dst_subres, 0_u32, 0_u32, Ffi.null, src_fmt)
  return if reg.valid == 0_u32

  aspect = image_aspect_for_dxgi(src_fmt)
  src_lay = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  dst_lay = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
  mut rec = u_sm.device_load_hcmd_rec(h_device)
  _ = rec.cmd_pipeline_barrier2_image64!(
    u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
    u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_READ,
    src_img_h, src_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspect,
    0_u32, reg.src_mips_total, 0_u32, reg.src_layers_total
  )
  _ = rec.cmd_pipeline_barrier2_image64!(
    u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
    u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
    dst_img_h, dst_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, aspect,
    0_u32, reg.dst_mips_total, 0_u32, reg.dst_layers_total
  )
  _ = rec.cmd_resolve_image2!(
    src_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    dst_img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    aspect, reg.src_mip, reg.src_layer, 1_u32, 0_i32, 0_i32, 0_i32,
    aspect, reg.dst_mip, reg.dst_layer, 1_u32, 0_i32, 0_i32, 0_i32,
    reg.copy_w, reg.copy_h, 1_u32
  )
  u_hcmd.write_u32_at!(h_src, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
  u_hcmd.write_u32_at!(h_dst, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  u_sm.device_store_hcmd_rec!(h_device, rec)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_resource_resolve_subresource(
  h_device: RawPtr, h_dst: RawPtr, dst_subres: UInt32, h_src: RawPtr, src_subres: UInt32, fmt: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_dst) || Ffi.null?(h_src)
  u_sm.invalidate_resource_dyn_shadow!(h_dst)
  src_s_raw = u_hcmd.read_u32_at(h_src, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
  dst_s_raw = u_hcmd.read_u32_at(h_dst, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
  src_s = if src_s_raw > 0_u32 then src_s_raw else 1_u32 end
  dst_s = if dst_s_raw > 0_u32 then dst_s_raw else 1_u32 end
  if src_s == dst_s
    emit_real_gpu_copy_region!(h_device, h_dst, dst_subres, 0_u32, 0_u32, h_src, src_subres, Ffi.null)
  elsif src_s > 1_u32 && dst_s == 1_u32
    emit_real_gpu_resolve_subresource!(h_device, h_dst, dst_subres, h_src, src_subres)
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_RESOLVE_IMAGE, dst_subres, src_subres, fmt, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_discard(h_device: RawPtr, handle_type: UInt32, h_obj: RawPtr, p_rects: RawPtr, num_rects: UInt32)
  _ = handle_type; _ = p_rects
  return if Ffi.null?(h_device) || Ffi.null?(h_obj)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DISCARD_ATTACHMENT, 1_u32, num_rects, 0_u32, 0_u32)
end

# ============================================================================
# 5. Views (Real VkImageView), Shaders (Real DXBC->SPIR-V + CAS), InputLayout & States
# ============================================================================

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_view_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11View]().to_size
end

pub trusted def create_view_common!(
  h_device: RawPtr, h_view: RawPtr, kind: UInt32, raw_fmt: UInt32, res_ptr: RawPtr, plane: UInt32,
  req_first_mip: UInt32, req_mip_cnt: UInt32, req_first_slice: UInt32, req_slice_cnt: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_view)
  mut fmt = raw_fmt
  if fmt == 0_u32 && !Ffi.null?(res_ptr)
    fmt = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  end
  vk_fmt = if u_fmts.dxgi_format_is_planar_yuv?(fmt) && plane <= 1_u32
    u_fmts.dxgi_planar_plane_vk_format(fmt, plane)
  else
    u_fmts.dxgi_format_to_vk(fmt)
  end
  mut eff_fmip: UInt32 = 0_u32
  mut eff_mcnt: UInt32 = 1_u32
  mut eff_fslice: UInt32 = 0_u32
  mut eff_scnt: UInt32 = 1_u32
  if !Ffi.null?(res_ptr)
    res_dim_c = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
    res_mips_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
    res_mips = if res_mips_r > 0_u32 then res_mips_r else 1_u32 end
    res_layers_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
    res_layers = if res_dim_c == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 elsif res_layers_r > 0_u32 then res_layers_r else 1_u32 end
    eff_fmip = if req_first_mip < res_mips then req_first_mip else 0_u32 end
    max_m = res_mips - eff_fmip
    eff_mcnt = if req_mip_cnt == 0xFFFF_FFFF_u32 || (req_mip_cnt == 0_u32 && kind == 2_u32)
      max_m
    elsif req_mip_cnt > 0_u32 && req_mip_cnt <= max_m
      req_mip_cnt
    else
      1_u32
    end
    eff_fslice = if req_first_slice < res_layers then req_first_slice else 0_u32 end
    max_s = res_layers - eff_fslice
    eff_scnt = if req_slice_cnt == 0xFFFF_FFFF_u32
      max_s
    elsif req_slice_cnt > 0_u32 && req_slice_cnt <= max_s
      req_slice_cnt
    else
      1_u32
    end
  end
  mut hh: UInt64 = 0_u64
  mut bound_img_h: UInt64 = 0_u64
  mut view_uav_flags: UInt32 = 0_u32
  if !Ffi.null?(res_ptr) && kind == 2_u32 && u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
    # Typed Buffer SRV (e.g. DirectWrite Buffer<uint> DXGI_FORMAT_R8_UINT glyph atlas) -> VkBufferView!
    view_uav_flags = u_sm.VIEW_FLAG_BUFFER_VIEW
    eff_fmip = req_first_mip
    eff_mcnt = req_mip_cnt
    if u_sm.device_gpu_ready?(h_device)
      buf_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
      alloc_sz = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :allocation_size]())
      if buf_h != 0_u64
        eff_vk_fmt = if vk_fmt != 0_u32 then vk_fmt.to_i32 else u_fmts.VK_FORMAT_R8_UINT.to_i32 end
        bpb_raw = u_fmts.dxgi_format_bytes_per_block(fmt).to_u64
        elem_sz = if bpb_raw > 0_u64 then bpb_raw else 4_u64 end
        raw_off = req_first_mip.to_u64 * elem_sz
        byte_off = if raw_off < alloc_sz then raw_off else 0_u64 end
        rem_sz = if alloc_sz > byte_off then alloc_sz - byte_off else 0_u64 end
        raw_rng = req_mip_cnt.to_u64 * elem_sz
        byte_rng = if raw_rng > 0_u64 && raw_rng <= rem_sz
          raw_rng
        elsif rem_sz > 0_u64
          rem_sz
        else
          u_sm.VK_WHOLE_SIZE
        end
        mut bv_h: UInt64 = 0_u64
        mut cli = u_sm.device_load_gpu_cli(h_device)
        rc_bv = cli.create_buffer_view!(buf_h, eff_vk_fmt, byte_off, byte_rng, mut bv_h)
        if rc_bv == cc_gw.VK_SUCCESS && bv_h != 0_u64
          hh = bv_h
        end
        u_sm.device_store_gpu_cli!(h_device, cli)
      end
    end
  elsif u_sm.device_gpu_ready?(h_device) && !Ffi.null?(res_ptr)
    img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
    if img_h != 0_u64
      eff_vk_fmt = if vk_fmt != 0_u32
        vk_fmt.to_i32
      else
        rfmt = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_format]())
        if rfmt != 0_u32 then rfmt.to_i32 else u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32 end
      end
      res_dim = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
      view_ty = if res_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D
        if eff_scnt > 1_u32 || eff_fslice > 0_u32 then 4_i32 else 0_i32 end
      elsif res_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D
        2_i32
      else
        if eff_scnt > 1_u32 || eff_fslice > 0_u32 then 5_i32 else 1_i32 end
      end
      res_dxgi = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
      eff_dxgi = if fmt != 0_u32 then fmt else res_dxgi end
      swz_rgb = u_fmts.dxgi_view_swizzle_rgb(kind, eff_dxgi)
      swz_a = u_fmts.dxgi_view_swizzle_a(kind, eff_dxgi)
      aspect = if kind == 3_u32 && u_sm.dxgi_format_has_stencil?(res_dxgi)
        cc_gw.VK_IMAGE_ASPECT_DEPTH | cc_gw.VK_IMAGE_ASPECT_STENCIL
      elsif kind == 3_u32 || dxgi_format_is_depth?(res_dxgi)
        cc_gw.VK_IMAGE_ASPECT_DEPTH
      else
        cc_gw.VK_IMAGE_ASPECT_COLOR
      end
      mut iv_h: UInt64 = 0_u64
      mut cli = u_sm.device_load_gpu_cli(h_device)
      rc_iv = cli.create_image_view_swizzled!(img_h, view_ty, eff_vk_fmt, swz_rgb, swz_rgb, swz_rgb, swz_a, aspect, eff_fmip, eff_mcnt, eff_fslice, eff_scnt, mut iv_h)
      if rc_iv == cc_gw.VK_SUCCESS && iv_h != 0_u64
        hh = iv_h
        bound_img_h = img_h
      end
      u_sm.device_store_gpu_cli!(h_device, cli)
    end
  end
  mut v = u_sm.Umd11View.new(
    magic: u_sm.UMD11_VIEW_MAGIC, view_kind: kind, dxgi_format: fmt, vk_format: vk_fmt,
    first_mip: eff_fmip, mip_count: eff_mcnt, first_slice: eff_fslice, slice_count: eff_scnt,
    plane_slice: plane, uav_flags: view_uav_flags, host_view_handle: hh, bound_vk_img_h: bound_img_h,
    counter_buf_handle: 0_u64, resource_ptr: res_ptr
  )
  u_hcmd.mem_copy!(h_view, Mem.addr_of(v), Mem.size_of[u_sm.Umd11View]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_rtv(h_device: RawPtr, p_desc: RawPtr, h_rtv: RawPtr, h_rt_rtv: RawPtr)
  _ = h_rt_rtv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  ptr_sz = Mem.size_of[RawPtr]()
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, ptr_sz) else 0_u32 end
  mut fmip: UInt32 = 0_u32
  mut fslice: UInt32 = 0_u32
  mut scnt: UInt32 = 1_u32
  if !Ffi.null?(p_desc)
    rdim = u_hcmd.read_u32_at(p_desc, ptr_sz + 4_u64)
    if rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D || rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE2D
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
    elsif rdim == 6_u32 || rdim == 7_u32 # TEX1D_ARRAY / TEX2D_ARRAY
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
    elsif rdim == 9_u32 # TEX2DMS_ARRAY
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    end
  end
  create_view_common!(h_device, h_rtv, 1_u32, fmt, res_ptr, 0_u32, fmip, 1_u32, fslice, scnt)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_srv(h_device: RawPtr, p_desc: RawPtr, h_srv: RawPtr, h_rt_srv: RawPtr)
  _ = h_rt_srv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  ptr_sz = Mem.size_of[RawPtr]()
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, ptr_sz) else 0_u32 end
  plane = if fmt == u_fmts.DXGI_FORMAT_R8G8_UNORM || fmt == u_fmts.DXGI_FORMAT_R16G16_UNORM then 1_u32 else 0_u32 end
  mut fmip: UInt32 = 0_u32
  mut mcnt: UInt32 = 0_u32
  mut fslice: UInt32 = 0_u32
  mut scnt: UInt32 = 1_u32
  if !Ffi.null?(p_desc)
    rdim = u_hcmd.read_u32_at(p_desc, ptr_sz + 4_u64)
    res_is_buf = !Ffi.null?(res_ptr) && u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :is_buffer]()) != 0_u32
    if res_is_buf || rdim == u_ddi.D3D10DDIRESOURCE_BUFFER || rdim == u_ddi.D3D11DDIRESOURCE_BUFFEREX
      # D3D10DDIARG_BUFFER_SHADERRESOURCEVIEW: FirstElement (+8), NumElements (+12)
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      mcnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    elsif rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D || rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE2D || rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D || rdim == 5_u32
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      mcnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    elsif rdim == 6_u32 || rdim == 7_u32 # TEX1D_ARRAY / TEX2D_ARRAY: MostDetailedMip, FirstArraySlice, MipLevels, ArraySize
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
      mcnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 20_u64)
    elsif rdim == 9_u32 # TEX2DMS_ARRAY
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 8_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    end
  end
  create_view_common!(h_device, h_srv, 2_u32, fmt, res_ptr, plane, fmip, mcnt, fslice, scnt)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_dsv(h_device: RawPtr, p_desc: RawPtr, h_dsv: RawPtr, h_rt_dsv: RawPtr)
  _ = h_rt_dsv
  res_ptr = if !Ffi.null?(p_desc) then u_hcmd.read_vtable_slot(p_desc, 0_u32) else Ffi.null end
  ptr_sz = Mem.size_of[RawPtr]()
  fmt = if !Ffi.null?(p_desc) then u_hcmd.read_u32_at(p_desc, ptr_sz) else u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT end
  mut fmip: UInt32 = 0_u32
  mut fslice: UInt32 = 0_u32
  mut scnt: UInt32 = 1_u32
  if !Ffi.null?(p_desc)
    rdim = u_hcmd.read_u32_at(p_desc, ptr_sz + 4_u64)
    # D3D11DDIARG_CREATEDEPTHSTENCILVIEW has UINT Flags at +ptr_sz+8, union starts at +ptr_sz+12
    if rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D || rdim == u_ddi.D3D10DDIRESOURCE_TEXTURE2D
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
    elsif rdim == 6_u32 || rdim == 7_u32
      fmip = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 20_u64)
    elsif rdim == 9_u32
      fslice = u_hcmd.read_u32_at(p_desc, ptr_sz + 12_u64)
      scnt = u_hcmd.read_u32_at(p_desc, ptr_sz + 16_u64)
    end
  end
  create_view_common!(h_device, h_dsv, 3_u32, fmt, res_ptr, 0_u32, fmip, 1_u32, fslice, scnt)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_view(h_device: RawPtr, h_view: RawPtr)
  return if Ffi.null?(h_view)
  iv_h = u_hcmd.read_u64_at(h_view, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  bound_img = u_hcmd.read_u64_at(h_view, Mem.offset_of[u_sm.Umd11View, :bound_vk_img_h]())
  vflags = u_hcmd.read_u32_at(h_view, Mem.offset_of[u_sm.Umd11View, :uav_flags]())
  is_bv = (vflags & u_sm.VIEW_FLAG_BUFFER_VIEW) != 0_u32
  if !Ffi.null?(h_device)
    u_sm.device_unbind_destroyed_handle!(h_device, h_view, iv_h, 2_u32)
  end
  if !Ffi.null?(h_device) && u_sm.device_gpu_ready?(h_device) && iv_h != 0_u64
    if is_bv
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
      mut cli = u_sm.device_load_gpu_cli(h_device)
      _ = cli.destroy_buffer_view!(iv_h)
      u_sm.device_store_gpu_cli!(h_device, cli)
    elsif bound_img != 0_u64
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
      mut cli = u_sm.device_load_gpu_cli(h_device)
      _ = cli.destroy_image_view!(iv_h)
      u_sm.device_store_gpu_cli!(h_device, cli)
    end
  end
  u_hcmd.write_u64_at!(h_view, Mem.offset_of[u_sm.Umd11View, :host_view_handle](), 0_u64)
  u_hcmd.write_u64_at!(h_view, Mem.offset_of[u_sm.Umd11View, :bound_vk_img_h](), 0_u64)
  u_hcmd.write_u32_at!(h_view, Mem.offset_of[u_sm.Umd11View, :uav_flags](), 0_u32)
  u_hcmd.write_u32_at!(h_view, Mem.offset_of[u_sm.Umd11View, :magic](), 0_u32)
end

# Scans raw SM4/SM5 bytecode for `dcl_resource_buffer t#` (opcode=88, dim=1) and returns a 16-bit
# bitmask of SRV slots t0..t15 requiring VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER (DirectWrite!).
pub trusted def scan_sm4_texel_buf_srv_mask(p_code: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(p_code)
  total_dw = u_hcmd.read_u32_at(p_code, 4_u64)
  return 0_u32 if total_dw < 2_u32 || total_dw > 262144_u32
  mut mask: UInt32 = 0_u32
  mut pos: UInt32 = 2_u32
  while pos < total_dw
    tok = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
    op = tok & 0x7FF_u32
    if op == 53_u32 # D3D_OP_CUSTOMDATA
      break if pos + 2_u32 > total_dw
      cd_len = u_hcmd.read_u32_at(p_code, (pos + 1_u32).to_u64 * 4_u64)
      break if cd_len < 2_u32 || cd_len > total_dw - pos
      pos += cd_len
    else
      ilen = (tok >> 24_u32) & 0x7F_u32
      break if ilen == 0_u32 || ilen > total_dw - pos
      if op == 88_u32 # D3D_OP_DCL_RESOURCE
        dim = (tok >> 11_u32) & 0x1F_u32
        if dim == 1_u32 # RES_DIM_BUFFER
          end_p = pos + ilen
          mut cur = pos + 1_u32
          mut ext = ((tok >> 31_u32) & 1_u32) != 0_u32
          while ext && cur < end_p
            et = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
            cur += 1_u32
            ext = ((et >> 31_u32) & 1_u32) != 0_u32
          end
          if cur < end_p
            otok = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
            cur += 1_u32
            otype = (otok >> 12_u32) & 0xFF_u32
            idim = (otok >> 20_u32) & 0x3_u32
            mut oext = ((otok >> 31_u32) & 1_u32) != 0_u32
            while oext && cur < end_p
              oet = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
              cur += 1_u32
              oext = ((oet >> 31_u32) & 1_u32) != 0_u32
            end
            if otype == 7_u32 && idim >= 1_u32 && cur < end_p
              slot = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
              if slot < 16_u32
                mask = mask | (1_u32 << slot)
              end
            end
          end
        end
      end
      pos += ilen
    end
  end
  mask
end

# Scans raw SM5 CS bytecode for:
#  - `dcl_resource_raw` (161) / `dcl_resource_structured` (162) -> SRV t0..t15 bit in out_ssbo_srv_mask
#  - `dcl_uav_typed` (156) -> UAV u0..u7 bit in out_uav_img_mask (unset UAV bits default to STORAGE_BUFFER)
pub trusted def scan_sm4_cs_masks(p_code: RawPtr, mut out_ssbo_srv_mask: UInt32, mut out_uav_img_mask: UInt32)
  out_ssbo_srv_mask = 0_u32
  out_uav_img_mask = 0_u32
  return if Ffi.null?(p_code)
  total_dw = u_hcmd.read_u32_at(p_code, 4_u64)
  return if total_dw < 2_u32 || total_dw > 262144_u32
  mut pos: UInt32 = 2_u32
  while pos < total_dw
    tok = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
    op = tok & 0x7FF_u32
    if op == 53_u32 # D3D_OP_CUSTOMDATA
      break if pos + 2_u32 > total_dw
      cd_len = u_hcmd.read_u32_at(p_code, (pos + 1_u32).to_u64 * 4_u64)
      break if cd_len < 2_u32 || cd_len > total_dw - pos
      pos += cd_len
    else
      ilen = (tok >> 24_u32) & 0x7F_u32
      break if ilen == 0_u32 || ilen > total_dw - pos
      if op == 156_u32 || op == 161_u32 || op == 162_u32
        end_p = pos + ilen
        mut cur = pos + 1_u32
        mut ext = ((tok >> 31_u32) & 1_u32) != 0_u32
        while ext && cur < end_p
          et = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
          cur += 1_u32
          ext = ((et >> 31_u32) & 1_u32) != 0_u32
        end
        if cur < end_p
          otok = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
          cur += 1_u32
          otype = (otok >> 12_u32) & 0xFF_u32
          idim = (otok >> 20_u32) & 0x3_u32
          mut oext = ((otok >> 31_u32) & 1_u32) != 0_u32
          while oext && cur < end_p
            oet = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
            cur += 1_u32
            oext = ((oet >> 31_u32) & 1_u32) != 0_u32
          end
          if idim >= 1_u32 && cur < end_p
            slot = u_hcmd.read_u32_at(p_code, cur.to_u64 * 4_u64)
            if op == 156_u32 && otype == 30_u32 && slot < 8_u32
              out_uav_img_mask = out_uav_img_mask | (1_u32 << slot)
            elsif (op == 161_u32 || op == 162_u32) && otype == 7_u32 && slot < 16_u32
              out_ssbo_srv_mask = out_ssbo_srv_mask | (1_u32 << slot)
            end
          end
        end
      end
      pos += ilen
    end
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_shader_size(h_device: RawPtr, p_code: RawPtr, p_sigs: RawPtr) -> USize
  _ = h_device; _ = p_code; _ = p_sigs
  Mem.size_of[u_sm.Umd11Shader]().to_size
end

# Compiles real SM4/SM5 DXBC bytecode via helios-shader-compiler -> Logical SPIR-V 1.5 + BLAKE3 CAS
# and uploads the VkShaderModule to host physical GPU via VkGpuClient.create_shader_module_cached!
pub trusted def create_shader_stage!(
  h_device: RawPtr,
  p_code: RawPtr,
  p_sigs: RawPtr,
  h_shader: RawPtr,
  stage: UInt32,
  has_so: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_shader)
  set_idx = u_sm.umd11_stage_descriptor_set(stage)
  mut hh: UInt64 = 0_u64
  mut spv_len_u32: UInt32 = 0_u32
  mut hash32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)

  mut raw_code_clone: RawPtr = Ffi.null
  mut raw_code_bytes: UInt32 = 0_u32
  mut raw_in_clone: RawPtr = Ffi.null
  mut raw_in_cnt: UInt32 = 0_u32
  mut raw_out_clone: RawPtr = Ffi.null
  mut raw_out_cnt: UInt32 = 0_u32
  tbuf_srv_mask = scan_sm4_texel_buf_srv_mask(p_code)
  mut ssbo_srv_mask: UInt32 = 0_u32
  mut uav_img_mask: UInt32 = 0_u32
  if stage == u_sm.STAGE_CS
    scan_sm4_cs_masks(p_code, mut ssbo_srv_mask, mut uav_img_mask)
  end

  if !Ffi.null?(p_code)
    # Retain a private copy of VS & PS SM4/SM5 bytecode + I/O signatures so:
    # - VS integer InputLayouts (Direct2D/DirectWrite R16G16_SINT / R32G32_SINT) compile exact typed SPIR-V
    # - PS targeting DXGI_FORMAT_A8_UNORM RTVs (Win11 XAML/D2D glyph atlases) compile alpha-to-R8 splat SPIR-V!
    if stage == u_sm.STAGE_VS || stage == u_sm.STAGE_PS
      total_dw = u_hcmd.read_u32_at(p_code, 4_u64)
      if total_dw >= 2_u32 && total_dw <= 262144_u32
        cb_sz = total_dw.to_u64 * 4_u64
        cb_mem = cc_heap.win_heap_alloc(cb_sz, 16_u64)
        if !Ffi.null?(cb_mem)
          cc_heap.fs_copy_bytes!(cb_mem, p_code, cb_sz)
          raw_code_clone = cb_mem
          raw_code_bytes = cb_sz.to_u32
        end
      end
      if !Ffi.null?(p_sigs) && !Ffi.null?(raw_code_clone)
        sig_stride = Mem.size_of[u_ddi.D3d11_1DdiArgSignatureEntry2]()
        p_in_s = u_hcmd.read_ptr_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :pInputSignature]())
        n_in_raw = u_hcmd.read_u32_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :NumInputSignatureEntries]())
        n_in_c = if Ffi.null?(p_in_s) then 0_u32 elsif n_in_raw > 64_u32 then 64_u32 else n_in_raw end
        if n_in_c > 0_u32
          in_sz = n_in_c.to_u64 * sig_stride
          in_mem = cc_heap.win_heap_alloc(in_sz, 8_u64)
          if !Ffi.null?(in_mem)
            cc_heap.fs_copy_bytes!(in_mem, p_in_s, in_sz)
            raw_in_clone = in_mem
            raw_in_cnt = n_in_c
          end
        end
        p_out_s = u_hcmd.read_ptr_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :pOutputSignature]())
        n_out_raw = u_hcmd.read_u32_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :NumOutputSignatureEntries]())
        n_out_c = if Ffi.null?(p_out_s) then 0_u32 elsif n_out_raw > 64_u32 then 64_u32 else n_out_raw end
        if n_out_c > 0_u32
          out_sz = n_out_c.to_u64 * sig_stride
          out_mem = cc_heap.win_heap_alloc(out_sz, 8_u64)
          if !Ffi.null?(out_mem)
            cc_heap.fs_copy_bytes!(out_mem, p_out_s, out_sz)
            raw_out_clone = out_mem
            raw_out_cnt = n_out_c
          end
        end
      end
    end

    mut spv_ptr: RawPtr = Ffi.null
    mut spv_len: UInt32 = 0_u32
    ok = u_sm.invoke_shader_compiler_hook(
      p_code, p_sigs, stage,
      Mem.addr_of(spv_ptr), Mem.addr_of(spv_len), Mem.addr_of(hash32)
    )
    if ok != 0_i32 && !Ffi.null?(spv_ptr) && spv_len >= 20_u32
      spv_len_u32 = spv_len
      if u_sm.device_gpu_ready?(h_device)
        mut vk_sh_h: UInt64 = 0_u64
        mut cli = u_sm.device_load_gpu_cli(h_device)
        rc_sh = cli.create_shader_module_cached!(spv_ptr, spv_len.to_u64, mut vk_sh_h)
        if rc_sh == cc_gw.VK_SUCCESS && vk_sh_h != 0_u64
          hh = vk_sh_h
        end
        u_sm.device_store_gpu_cli!(h_device, cli)
      end
      cc_heap.win_heap_free(spv_ptr, spv_len.to_u64, 16_u64)
    end
  end

  mut s = u_sm.Umd11Shader.new(
    magic: u_sm.UMD11_SHADER_MAGIC, stage: stage, spirv_len: spv_len_u32,
    has_stream_out: has_so, patch_control_points: 0_u32,
    used_set_mask: 1_u32 << set_idx,
    host_module_handle: hh, blake3_hash: hash32,
    raw_code_ptr: raw_code_clone,
    raw_in_sigs_ptr: raw_in_clone,
    raw_out_sigs_ptr: raw_out_clone,
    raw_code_bytes: raw_code_bytes,
    raw_in_sigs_cnt: raw_in_cnt,
    raw_out_sigs_cnt: raw_out_cnt,
    alt_sint_mask: 0_u32,
    alt_uint_mask: 0_u32,
    texel_buf_srv_mask: tbuf_srv_mask,
    ssbo_srv_mask: ssbo_srv_mask,
    uav_img_mask: uav_img_mask,
    _pad_cs_sh: 0_u32,
    alt_module_handle: 0_u64,
    compute_pipe_h: 0_u64,
    compute_pl_h: 0_u64
  )
  u_hcmd.mem_copy!(h_shader, Mem.addr_of(s), Mem.size_of[u_sm.Umd11Shader]())
  if stage == u_sm.STAGE_CS && hh != 0_u64
    _ = u_sm.device_ensure_compute_pipeline!(h_device, h_shader)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_vertex_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_VS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_pixel_shader(h_device: RawPtr, p_code: RawPtr, h_shader: RawPtr, h_rt_shader: RawPtr, p_sigs: RawPtr)
  _ = h_rt_shader
  create_shader_stage!(h_device, p_code, p_sigs, h_shader, u_sm.STAGE_PS, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_shader(h_device: RawPtr, h_shader: RawPtr)
  return if Ffi.null?(h_shader)
  if !Ffi.null?(h_device)
    cp = ctx_ptr(h_device)
    target_u = cc_heap.fs_ptr_to_u64(h_shader)
    mut st_i: UInt32 = 0_u32
    while st_i < 6_u32
      sp_off = if st_i == 0_u32 then Mem.offset_of[u_sm.Umd11ContextState, :ps]()
        elsif st_i == 1_u32 then Mem.offset_of[u_sm.Umd11ContextState, :vs]()
        elsif st_i == 2_u32 then Mem.offset_of[u_sm.Umd11ContextState, :gs]()
        elsif st_i == 3_u32 then Mem.offset_of[u_sm.Umd11ContextState, :hs]()
        elsif st_i == 4_u32 then Mem.offset_of[u_sm.Umd11ContextState, :ds]()
        else Mem.offset_of[u_sm.Umd11ContextState, :cs]()
      end
      sp = Ffi.ptr_add(cp, sp_off)
      cur_sh = u_hcmd.read_ptr_at(sp, Mem.offset_of[u_sm.StageBindings, :shader]())
      if cc_heap.fs_ptr_to_u64(cur_sh) == target_u
        u_hcmd.write_ptr_at!(sp, Mem.offset_of[u_sm.StageBindings, :shader](), Ffi.null)
      end
      st_i += 1_u32
    end
  end
  if !Ffi.null?(h_device) && u_sm.device_gpu_ready?(h_device)
    sh_h = u_hcmd.read_u64_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
    alt_h = u_hcmd.read_u64_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :alt_module_handle]())
    cpipe_h = u_hcmd.read_u64_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :compute_pipe_h]())
    if sh_h != 0_u64 || alt_h != 0_u64 || cpipe_h != 0_u64
      _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
      mut cli = u_sm.device_load_gpu_cli(h_device)
      if cpipe_h != 0_u64 then _ = cli.destroy_pipeline!(cpipe_h) end
      if sh_h != 0_u64 then _ = cli.destroy_shader_module!(sh_h) end
      if alt_h != 0_u64 then _ = cli.destroy_shader_module!(alt_h) end
      u_sm.device_store_gpu_cli!(h_device, cli)
    end
  end
  u_hcmd.write_u64_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :compute_pipe_h](), 0_u64)
  u_hcmd.write_u64_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :compute_pl_h](), 0_u64)
  rc_p = u_hcmd.read_ptr_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_code_ptr]())
  rc_b = u_hcmd.read_u32_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_code_bytes]())
  if !Ffi.null?(rc_p)
    cc_heap.win_heap_free(rc_p, rc_b.to_u64, 16_u64)
  end
  sig_stride = Mem.size_of[u_ddi.D3d11_1DdiArgSignatureEntry2]()
  ri_p = u_hcmd.read_ptr_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_in_sigs_ptr]())
  ri_c = u_hcmd.read_u32_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_in_sigs_cnt]())
  if !Ffi.null?(ri_p)
    cc_heap.win_heap_free(ri_p, ri_c.to_u64 * sig_stride, 8_u64)
  end
  ro_p = u_hcmd.read_ptr_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_out_sigs_ptr]())
  ro_c = u_hcmd.read_u32_at(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_out_sigs_cnt]())
  if !Ffi.null?(ro_p)
    cc_heap.win_heap_free(ro_p, ro_c.to_u64 * sig_stride, 8_u64)
  end
  u_hcmd.write_ptr_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_code_ptr](), Ffi.null)
  u_hcmd.write_ptr_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_in_sigs_ptr](), Ffi.null)
  u_hcmd.write_ptr_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_out_sigs_ptr](), Ffi.null)
  u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_code_bytes](), 0_u32)
  u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_in_sigs_cnt](), 0_u32)
  u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :raw_out_sigs_cnt](), 0_u32)
  u_hcmd.write_u64_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :alt_module_handle](), 0_u64)
  u_hcmd.write_u64_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle](), 0_u64)
  u_hcmd.write_u32_at!(h_shader, Mem.offset_of[u_sm.Umd11Shader, :magic](), 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_calc_private_elem_layout_size(h_device: RawPtr, p_desc: RawPtr) -> USize
  _ = h_device; _ = p_desc
  Mem.size_of[u_sm.Umd11InputLayout]().to_size
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_create_elem_layout(h_device: RawPtr, p_desc: RawPtr, h_layout: RawPtr, h_rt_layout: RawPtr)
  _ = h_device; _ = h_rt_layout
  return if Ffi.null?(h_layout)
  zero_el = u_sm.Umd11VertexElem.new(
    input_slot: 0_u32, byte_offset: 0_u32, vk_format: 0_u32,
    input_slot_class: 0_u32, step_rate: 0_u32, input_register: 0_u32
  )
  mut elems: FixedArray[u_sm.Umd11VertexElem, 16] = FixedArray.filled(zero_el)
  mut cnt: UInt32 = 0_u32
  mut lhash: UInt32 = 2166136261_u32
  mut max_end: UInt32 = 0_u32

  if !Ffi.null?(p_desc)
    p_ve = u_hcmd.read_ptr_at(p_desc, Mem.offset_of[u_ddi.D3d10DdiArgCreateElementLayout, :pVertexElements]())
    raw_n = u_hcmd.read_u32_at(p_desc, Mem.offset_of[u_ddi.D3d10DdiArgCreateElementLayout, :NumElements]())
    n = if Ffi.null?(p_ve) then 0_u32 elsif raw_n > 16_u32 then 16_u32 else raw_n end
    stride = Mem.size_of[u_ddi.D3d10DdiArgInputElementDesc]()
    mut slot_offs: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    mut i: UInt32 = 0_u32
    while i < n
      ep = Ffi.ptr_add(p_ve, i.to_u64 * stride)
      slot = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :InputSlot]())
      raw_boff = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :AlignedByteOffset]())
      fmt = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :Format]())
      scls = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :InputSlotClass]())
      srate = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :InstanceDataStepRate]())
      ireg = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d10DdiArgInputElementDesc, :InputRegister]())
      vfmt = u_fmts.dxgi_format_to_vk(fmt)
      bpb = u_fmts.dxgi_format_bytes_per_block(fmt)
      eff_bpb = if bpb > 0_u32 then bpb else 4_u32 end
      boff = if raw_boff == 0xFFFF_FFFF_u32 && slot < 16_u32 then slot_offs[slot.to_i64] else raw_boff end
      if slot < 16_u32
        slot_offs[slot.to_i64] = boff + eff_bpb
      end
      elems[i.to_i64] = u_sm.Umd11VertexElem.new(
        input_slot: slot, byte_offset: boff, vk_format: vfmt,
        input_slot_class: scls, step_rate: srate, input_register: ireg
      )
      el_end = boff + eff_bpb
      if el_end > max_end then max_end = el_end end
      lhash = (lhash ^ (slot | (ireg << 8_u32) | (vfmt << 16_u32))) * 16777619_u32
      lhash = (lhash ^ (boff | (scls << 24_u32))) * 16777619_u32
      i += 1_u32
    end
    cnt = n
  end
  if lhash == 0_u32 then lhash = 1_u32 end
  mut s = u_sm.Umd11InputLayout.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, elem_count: cnt, stride_hint: max_end, layout_hash: lhash, elems: elems
  )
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
  _ = h_device; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut a2c: UInt32 = 0_u32
  mut ind: UInt32 = 0_u32
  def_rt = u_sm.Umd11RtBlendDesc.new(
    blend_enable: 0_u32, logic_op_enable: 0_u32,
    src_color: 1_u32, dst_color: 0_u32, color_op: 0_u32,
    src_alpha: 1_u32, dst_alpha: 0_u32, alpha_op: 0_u32,
    write_mask: 0xF_u32
  )
  mut rts: FixedArray[u_sm.Umd11RtBlendDesc, 8] = FixedArray.filled(def_rt)
  if !Ffi.null?(p_desc)
    a2c = u_hcmd.read_u32_at(p_desc, 0_u64)
    ind = u_hcmd.read_u32_at(p_desc, 4_u64)
    # D3D11_1_DDI_BLEND_DESC: 8B header + 8 * 40B D3D11_1_DDI_RENDER_TARGET_BLEND_DESC entries:
    #   +0=BlendEnable, +4=LogicOpEnable, +8=SrcBlend, +12=DestBlend, +16=BlendOp,
    #   +20=SrcBlendAlpha, +24=DestBlendAlpha, +28=BlendOpAlpha, +32=LogicOp, +36=RenderTargetWriteMask
    read_cnt = if ind != 0_u32 then 8_u32 else 1_u32 end
    mut ri: UInt32 = 0_u32
    while ri < read_cnt
      base = u_sm.ddi_blend_rt_desc_offset(ri)
      r_bl = u_hcmd.read_u32_at(p_desc, base)
      r_lo = u_hcmd.read_u32_at(p_desc, base + 4_u64)
      r_sc = u_sm.d3d11_blend_factor_to_vk(u_hcmd.read_u32_at(p_desc, base + 8_u64))
      r_dc = u_sm.d3d11_blend_factor_to_vk(u_hcmd.read_u32_at(p_desc, base + 12_u64))
      r_cop = u_sm.d3d11_blend_op_to_vk(u_hcmd.read_u32_at(p_desc, base + 16_u64))
      r_sa = u_sm.d3d11_blend_factor_to_vk(u_hcmd.read_u32_at(p_desc, base + 20_u64))
      r_da = u_sm.d3d11_blend_factor_to_vk(u_hcmd.read_u32_at(p_desc, base + 24_u64))
      r_aop = u_sm.d3d11_blend_op_to_vk(u_hcmd.read_u32_at(p_desc, base + 28_u64))
      wm = trusted(reason: "read D3D11_1_DDI_RENDER_TARGET_BLEND_DESC.RenderTargetWriteMask at base+36") do
        Mem.volatile_read_u8(Ffi.ptr_add(p_desc, base + 36_u64)).to_u32
      end
      rts[ri.to_i64] = u_sm.Umd11RtBlendDesc.new(
        blend_enable: r_bl, logic_op_enable: r_lo,
        src_color: r_sc, dst_color: r_dc, color_op: r_cop,
        src_alpha: r_sa, dst_alpha: r_da, alpha_op: r_aop,
        write_mask: wm & 0xF_u32
      )
      ri += 1_u32
    end
    if ind == 0_u32
      mut ci: UInt32 = 1_u32
      while ci < 8_u32
        rts[ci.to_i64] = rts[0]
        ci += 1_u32
      end
    end
  end
  rt0 = rts[0]
  mut s = u_sm.Umd11BlendState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, alpha_to_coverage: a2c, independent_blend: ind,
    logic_op_enable: rt0.logic_op_enable, rt0_blend_enable: rt0.blend_enable, rt0_write_mask: rt0.write_mask,
    rt0_src_color: rt0.src_color, rt0_dst_color: rt0.dst_color, rt0_color_op: rt0.color_op,
    rt0_src_alpha: rt0.src_alpha, rt0_dst_alpha: rt0.dst_alpha, rt0_alpha_op: rt0.alpha_op,
    rts: rts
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
  _ = h_device; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut de: UInt32 = 1_u32
  mut dwm: UInt32 = 1_u32
  mut df: UInt32 = 2_u32
  mut se: UInt32 = 0_u32
  mut fe: UInt32 = 0_u32
  mut be: UInt32 = 0_u32
  mut srm: UInt32 = 0xFF_u32
  mut swm: UInt32 = 0xFF_u32
  mut ff_fail: UInt32 = 1_u32
  mut ff_dfail: UInt32 = 1_u32
  mut ff_pass: UInt32 = 1_u32
  mut ff_func: UInt32 = 8_u32
  mut bf_fail: UInt32 = 1_u32
  mut bf_dfail: UInt32 = 1_u32
  mut bf_pass: UInt32 = 1_u32
  mut bf_func: UInt32 = 8_u32
  if !Ffi.null?(p_desc)
    # Exact WDK D3D10_DDI_DEPTH_STENCIL_DESC (60 bytes):
    # +0 DepthEnable, +4 DepthWriteMask, +8 DepthFunc, +12 StencilEnable,
    # +16 FrontEnable, +20 BackEnable, +24 StencilReadMask (u8), +25 StencilWriteMask (u8),
    # +28 FrontFace { Fail, DepthFail, Pass, Func }, +44 BackFace { Fail, DepthFail, Pass, Func }
    de = u_hcmd.read_u32_at(p_desc, 0_u64)
    dwm = u_hcmd.read_u32_at(p_desc, 4_u64)
    df = u_hcmd.read_u32_at(p_desc, 8_u64)
    se = u_hcmd.read_u32_at(p_desc, 12_u64)
    fe = u_hcmd.read_u32_at(p_desc, 16_u64)
    be = u_hcmd.read_u32_at(p_desc, 20_u64)
    srm = trusted(reason: "read D3D10_DDI_DEPTH_STENCIL_DESC.StencilReadMask at +24") do
      Mem.volatile_read_u8(Ffi.ptr_add(p_desc, 24_u64)).to_u32
    end
    swm = trusted(reason: "read D3D10_DDI_DEPTH_STENCIL_DESC.StencilWriteMask at +25") do
      Mem.volatile_read_u8(Ffi.ptr_add(p_desc, 25_u64)).to_u32
    end
    ff_fail = u_hcmd.read_u32_at(p_desc, 28_u64)
    ff_dfail = u_hcmd.read_u32_at(p_desc, 32_u64)
    ff_pass = u_hcmd.read_u32_at(p_desc, 36_u64)
    ff_func = u_hcmd.read_u32_at(p_desc, 40_u64)
    bf_fail = u_hcmd.read_u32_at(p_desc, 44_u64)
    bf_dfail = u_hcmd.read_u32_at(p_desc, 48_u64)
    bf_pass = u_hcmd.read_u32_at(p_desc, 52_u64)
    bf_func = u_hcmd.read_u32_at(p_desc, 56_u64)
  end
  mut sh: UInt32 = 2166136261_u32
  sh = (sh ^ ((de & 1_u32) | ((dwm & 1_u32) << 1_u32) | ((df & 0xF_u32) << 2_u32) | ((se & 1_u32) << 6_u32) | ((fe & 1_u32) << 7_u32) | ((be & 1_u32) << 8_u32))) * 16777619_u32
  sh = (sh ^ ((srm & 0xFF_u32) | ((swm & 0xFF_u32) << 8_u32))) * 16777619_u32
  sh = (sh ^ ((ff_fail & 0xF_u32) | ((ff_dfail & 0xF_u32) << 4_u32) | ((ff_pass & 0xF_u32) << 8_u32) | ((ff_func & 0xF_u32) << 12_u32))) * 16777619_u32
  sh = (sh ^ ((bf_fail & 0xF_u32) | ((bf_dfail & 0xF_u32) << 4_u32) | ((bf_pass & 0xF_u32) << 8_u32) | ((bf_func & 0xF_u32) << 12_u32))) * 16777619_u32
  if sh == 0_u32 then sh = 1_u32 end
  mut s = u_sm.Umd11DepthStencilState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, depth_enable: de, depth_write_mask: dwm,
    depth_func: df, stencil_enable: se, front_enable: fe, back_enable: be,
    stencil_read_mask: srm, stencil_write_mask: swm,
    front_fail_op: ff_fail, front_depth_fail_op: ff_dfail, front_pass_op: ff_pass, front_func: ff_func,
    back_fail_op: bf_fail, back_depth_fail_op: bf_dfail, back_pass_op: bf_pass, back_func: bf_func,
    state_hash: sh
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
  _ = h_device; _ = h_rt_state
  return if Ffi.null?(h_state)
  mut fm: UInt32 = 3_u32
  mut cm: UInt32 = 3_u32
  mut fccw: UInt32 = 0_u32
  mut dclip: UInt32 = 1_u32
  mut scis: UInt32 = 0_u32
  if !Ffi.null?(p_desc)
    fm = u_hcmd.read_u32_at(p_desc, 0_u64)
    cm = u_hcmd.read_u32_at(p_desc, 4_u64)
    fccw = u_hcmd.read_u32_at(p_desc, 8_u64)
    dclip = u_hcmd.read_u32_at(p_desc, 24_u64)
    scis = u_hcmd.read_u32_at(p_desc, 28_u64)
  end
  mut s = u_sm.Umd11RasterizerState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, fill_mode: fm, cull_mode: cm, front_ccw: fccw,
    depth_clip_enable: dclip, scissor_enable: scis, multisample_enable: 0_u32,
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
  _ = h_rt_sampler
  return if Ffi.null?(h_device) || Ffi.null?(h_sampler)
  # Parse D3D10_DDI_SAMPLER_DESC:
  # +0 Filter, +4 AddressU, +8 AddressV, +12 AddressW, +16 MipLODBias, +20 MaxAnisotropy,
  # +24 ComparisonFunc, +28 BorderColor[4], +44 MinLOD, +48 MaxLOD
  mut flt: UInt32 = 0x15_u32
  mut au_d3d: UInt32 = 3_u32
  mut av_d3d: UInt32 = 3_u32
  mut aw_d3d: UInt32 = 3_u32
  mut max_aniso: UInt32 = 1_u32
  mut cmp_fn: UInt32 = 1_u32
  mut min_lod_bits: UInt32 = 0_u32
  mut max_lod_bits: UInt32 = 0x447A_0000_u32
  if !Ffi.null?(p_desc)
    flt = u_hcmd.read_u32_at(p_desc, 0_u64)
    au_d3d = u_hcmd.read_u32_at(p_desc, 4_u64)
    av_d3d = u_hcmd.read_u32_at(p_desc, 8_u64)
    aw_d3d = u_hcmd.read_u32_at(p_desc, 12_u64)
    ma_raw = u_hcmd.read_u32_at(p_desc, 20_u64)
    max_aniso = if ma_raw >= 1_u32 && ma_raw <= 16_u32 then ma_raw else 1_u32 end
    cmp_fn = u_hcmd.read_u32_at(p_desc, 24_u64)
    min_lod_bits = u_hcmd.read_u32_at(p_desc, 44_u64)
    max_lod_bits = u_hcmd.read_u32_at(p_desc, 48_u64)
  end
  is_aniso = (flt & 0x40_u32) != 0_u32
  vk_min = if is_aniso || (flt & 0x10_u32) != 0_u32 then 1_i32 else 0_i32 end
  vk_mag = if is_aniso || (flt & 0x04_u32) != 0_u32 then 1_i32 else 0_i32 end
  vk_mip = if is_aniso || (flt & 0x01_u32) != 0_u32 then 1_i32 else 0_i32 end
  vk_au = u_sm.d3d11_address_mode_to_vk(au_d3d)
  vk_av = u_sm.d3d11_address_mode_to_vk(av_d3d)
  vk_aw = u_sm.d3d11_address_mode_to_vk(aw_d3d)
  mut hh: UInt64 = 0_u64
  if u_sm.device_gpu_ready?(h_device)
    mut sh: UInt64 = 0_u64
    mut cli = u_sm.device_load_gpu_cli(h_device)
    if cli.create_sampler!(vk_mag, vk_min, vk_mip, vk_au, vk_av, vk_aw, false, cc_gw.VK_F32_ONE_BITS, false, 0_i32, min_lod_bits, max_lod_bits, 0_i32, mut sh) == cc_gw.VK_SUCCESS && sh != 0_u64
      hh = sh
    end
    u_sm.device_store_gpu_cli!(h_device, cli)
  end
  mut s = u_sm.Umd11SamplerState.new(
    magic: u_sm.UMD11_DEVICE_MAGIC, filter: flt, addr_u: au_d3d, addr_v: av_d3d, addr_w: aw_d3d,
    max_anisotropy: max_aniso, comparison_func: cmp_fn, host_sampler_handle: hh
  )
  u_hcmd.mem_copy!(h_sampler, Mem.addr_of(s), Mem.size_of[u_sm.Umd11SamplerState]())
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_destroy_sampler(h_device: RawPtr, h_sampler: RawPtr)
  return if Ffi.null?(h_sampler)
  sh = u_hcmd.read_u64_at(h_sampler, Mem.offset_of[u_sm.Umd11SamplerState, :host_sampler_handle]())
  if !Ffi.null?(h_device)
    u_sm.device_unbind_destroyed_handle!(h_device, h_sampler, sh, 1_u32)
  end
  if !Ffi.null?(h_device) && u_sm.device_gpu_ready?(h_device) && sh != 0_u64
    _ = u_sm.device_submit_hcmd_and_wait!(h_device, true)
    mut cli = u_sm.device_load_gpu_cli(h_device)
    _ = cli.destroy_sampler!(sh)
    u_sm.device_store_gpu_cli!(h_device, cli)
  end
  u_hcmd.write_u64_at!(h_sampler, Mem.offset_of[u_sm.Umd11SamplerState, :host_sampler_handle](), 0_u64)
  u_hcmd.write_u32_at!(h_sampler, Mem.offset_of[u_sm.Umd11SamplerState, :magic](), 0_u32)
end

# ============================================================================
# 6. State Setters, Viewports (Negative-Height Y-Flip), Real GPU Clears & Draws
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
  bf_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_factor]())
  if !Ffi.null?(p_blend_factor)
    u_hcmd.mem_copy!(bf_p, p_blend_factor, 16_u64)
  else
    u_hcmd.write_u32_at!(bf_p, 0_u64, cc_gw.VK_F32_ONE_BITS)
    u_hcmd.write_u32_at!(bf_p, 4_u64, cc_gw.VK_F32_ONE_BITS)
    u_hcmd.write_u32_at!(bf_p, 8_u64, cc_gw.VK_F32_ONE_BITS)
    u_hcmd.write_u32_at!(bf_p, 12_u64, cc_gw.VK_F32_ONE_BITS)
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
    u_sm.invalidate_view_dyn_shadow!(h)
    i += 1_u32
  end
  while i < u_sm.MAX_RTV_SLOTS
    u_hcmd.write_vtable_slot!(rtv_base, i, Ffi.null)
    i += 1_u32
  end
  mut j: UInt32 = 0_u32
  while j < n_uav
    h = if !Ffi.null?(ph_uavs) then u_hcmd.read_vtable_slot(ph_uavs, j) else Ffi.null end
    u_hcmd.write_vtable_slot!(uav_base, j, h)
    u_sm.invalidate_view_dyn_shadow!(h)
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

trusted def emit_real_gpu_clear_rtv!(h_device: RawPtr, h_rtv: RawPtr, p_color_rgba: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_rtv) || Ffi.null?(p_color_rgba) || !u_sm.device_gpu_ready?(h_device)
  res_ptr = u_hcmd.read_ptr_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
  return if Ffi.null?(res_ptr)
  img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  rt_samples = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
  view_dxgi_c = u_hcmd.read_u32_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :dxgi_format]())
  res_dxgi_c = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  eff_dxgi_c = if view_dxgi_c != 0_u32 then view_dxgi_c else res_dxgi_c end
  a_bits = u_hcmd.read_u32_at(p_color_rgba, 12_u64)
  r_bits = if eff_dxgi_c == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 0_u64) end
  g_bits = if eff_dxgi_c == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 4_u64) end
  b_bits = if eff_dxgi_c == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 8_u64) end
  if rt_samples > 1_u32
    # VUID-vkCmdClearColorImage-image-00007 forbids vkCmdClearColorImage on MSAA images -> use Dynamic Rendering LOAD_OP_CLEAR!
    rt_iv_h = u_sm.device_ensure_view_vk_handle!(h_device, h_rtv)
    rt_w = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :width]())
    rt_h = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :height]())
    return if rt_iv_h == 0_u64 || rt_w == 0_u32 || rt_h == 0_u32
    u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
    mut rec = u_sm.device_load_hcmd_rec(h_device)
    if cur_lay != cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
      _ = rec.cmd_pipeline_barrier2_image64!(
        u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
        u_sm.VK_STAGE2_COLOR_ATTACHMENT_OUTPUT, u_sm.VK_ACCESS2_COLOR_ATTACHMENT_READ | u_sm.VK_ACCESS2_COLOR_ATTACHMENT_WRITE,
        img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
      )
      u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
    end
    _ = rec.cmd_begin_rendering_1rt!(
      0_i32, 0_i32, rt_w, rt_h,
      rt_iv_h, 1_u32, 0_u32, r_bits, g_bits, b_bits, a_bits,
      0_u64, 0_u32, 0_u32, cc_gw.VK_F32_ONE_BITS, 0_u32
    )
    _ = rec.cmd_end_rendering!
    u_sm.device_store_hcmd_rec!(h_device, rec)
  else
    u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
    mut rec = u_sm.device_load_hcmd_rec(h_device)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
      img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
    )
    _ = rec.cmd_clear_color_image!(
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      r_bits, g_bits, b_bits, a_bits,
      cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
    )
    u_sm.device_store_hcmd_rec!(h_device, rec)
    u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_render_target_view(h_device: RawPtr, h_rtv: RawPtr, p_color_rgba: RawPtr)
  return if Ffi.null?(h_device) || Ffi.null?(h_rtv)
  u_sm.invalidate_view_dyn_shadow!(h_rtv)
  emit_real_gpu_clear_rtv!(h_device, h_rtv, p_color_rgba)
  vh = u_hcmd.read_u64_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u64_2!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh, 0_u64)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_depth_stencil_view(h_device: RawPtr, h_dsv: RawPtr, flags: UInt32, depth: Float32, stencil: UInt8)
  return if Ffi.null?(h_device) || Ffi.null?(h_dsv)
  if u_sm.device_gpu_ready?(h_device)
    res_ptr = u_hcmd.read_ptr_at(h_dsv, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
    if !Ffi.null?(res_ptr)
      img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
      if img_h != 0_u64
        cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
        dsv_samples = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
        res_dxgi = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
        has_st = u_sm.dxgi_format_has_stencil?(res_dxgi)
        barrier_asp = image_aspect_for_dxgi_all(res_dxgi)
        clear_d = (flags & 1_u32) != 0_u32 || flags == 0_u32
        clear_s = has_st && (flags & 2_u32) != 0_u32
        mut clr_asp: UInt32 = 0_u32
        if clear_d then clr_asp = clr_asp | cc_gw.VK_IMAGE_ASPECT_DEPTH end
        if clear_s then clr_asp = clr_asp | cc_gw.VK_IMAGE_ASPECT_STENCIL end
        if clr_asp == 0_u32 then clr_asp = cc_gw.VK_IMAGE_ASPECT_DEPTH end
        mut d_f = depth
        d_bits = u_hcmd.read_u32_at(Mem.addr_of(d_f), 0_u64)
        if dsv_samples > 1_u32
          # VUID-vkCmdClearDepthStencilImage-image-00014 forbids vkCmdClearDepthStencilImage on MSAA images
          dsv_iv_h = u_sm.device_ensure_view_vk_handle!(h_device, h_dsv)
          dsv_w = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :width]())
          dsv_h = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :height]())
          if dsv_iv_h != 0_u64 && dsv_w > 0_u32 && dsv_h > 0_u32
            u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
            mut rec = u_sm.device_load_hcmd_rec(h_device)
            if cur_lay != cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
              _ = rec.cmd_pipeline_barrier2_image64!(
                u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
                u_sm.VK_STAGE2_EARLY_FRAGMENT_TESTS | u_sm.VK_STAGE2_LATE_FRAGMENT_TESTS,
                u_sm.VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_READ | u_sm.VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_WRITE,
                img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, barrier_asp, 0_u32, 1_u32, 0_u32, 1_u32
              )
              u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            end
            d_load = if clear_d then 1_u32 else 0_u32 end
            s_load = if clear_s then 1_u32 else 0_u32 end
            _ = rec.cmd_begin_rendering_1rt_ds!(
              0_i32, 0_i32, dsv_w, dsv_h,
              0_u64, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32,
              dsv_iv_h, d_load, 0_u32, has_st, s_load, 0_u32, d_bits, stencil.to_u32
            )
            _ = rec.cmd_end_rendering!
            u_sm.device_store_hcmd_rec!(h_device, rec)
          end
        else
          u_sm.device_ensure_hcmd_space!(h_device, 512_u64)
          mut rec = u_sm.device_load_hcmd_rec(h_device)
          _ = rec.cmd_pipeline_barrier2_image64!(
            u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
            u_sm.VK_STAGE2_TRANSFER, u_sm.VK_ACCESS2_TRANSFER_WRITE,
            img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, barrier_asp, 0_u32, 1_u32, 0_u32, 1_u32
          )
          _ = rec.cmd_clear_depth_stencil_image!(
            img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, d_bits, stencil.to_u32,
            clr_asp, 0_u32, 1_u32, 0_u32, 1_u32
          )
          u_sm.device_store_hcmd_rec!(h_device, rec)
          u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
        end
      end
    end
  end
  vh = u_hcmd.read_u64_at(h_dsv, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_CLEAR_DEPTH_STENCIL_IMAGE, vh.to_u32, flags, stencil.to_u32, 0_u32)
end

# Clears strictly the requested D3D10_DDI_RECT sub-rectangles of an RTV via Vulkan 1.3 Dynamic Rendering
# renderArea LOAD_OP_CLEAR, preserving all pixels outside the rects (critical for WinUI/Direct2D atlases!).
trusted def emit_real_gpu_clear_rtv_rects!(
  h_device: RawPtr, h_rtv: RawPtr, p_color_rgba: RawPtr, p_rects: RawPtr, num_rects: UInt32
)
  return if Ffi.null?(h_device) || Ffi.null?(h_rtv) || Ffi.null?(p_color_rgba) || Ffi.null?(p_rects) || !u_sm.device_gpu_ready?(h_device)
  res_ptr = u_hcmd.read_ptr_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
  return if Ffi.null?(res_ptr)
  img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
  rt_iv_h = u_sm.device_ensure_view_vk_handle!(h_device, h_rtv)
  rt_w = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :width]())
  rt_h = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :height]())
  return if img_h == 0_u64 || rt_iv_h == 0_u64 || rt_w == 0_u32 || rt_h == 0_u32

  view_dxgi_r = u_hcmd.read_u32_at(h_rtv, Mem.offset_of[u_sm.Umd11View, :dxgi_format]())
  res_dxgi_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
  eff_dxgi_r = if view_dxgi_r != 0_u32 then view_dxgi_r else res_dxgi_r end
  a_bits = u_hcmd.read_u32_at(p_color_rgba, 12_u64)
  r_bits = if eff_dxgi_r == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 0_u64) end
  g_bits = if eff_dxgi_r == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 4_u64) end
  b_bits = if eff_dxgi_r == u_fmts.DXGI_FORMAT_A8_UNORM then a_bits else u_hcmd.read_u32_at(p_color_rgba, 8_u64) end
  cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
  if cur_lay != cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
    u_sm.device_ensure_hcmd_space!(h_device, 256_u64)
    mut rec0 = u_sm.device_load_hcmd_rec(h_device)
    _ = rec0.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_COLOR_ATTACHMENT_OUTPUT, u_sm.VK_ACCESS2_COLOR_ATTACHMENT_READ | u_sm.VK_ACCESS2_COLOR_ATTACHMENT_WRITE,
      img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
    )
    u_sm.device_store_hcmd_rec!(h_device, rec0)
    u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
  end

  n = if num_rects > 64_u32 then 64_u32 else num_rects end
  max_x = rt_w.to_i32
  max_y = rt_h.to_i32
  mut ri: UInt32 = 0_u32
  while ri < n
    rp = Ffi.ptr_add(p_rects, ri.to_u64 * 16_u64)
    raw_l = u_hcmd.read_u32_at(rp, 0_u64).to_i32
    raw_t = u_hcmd.read_u32_at(rp, 4_u64).to_i32
    raw_r = u_hcmd.read_u32_at(rp, 8_u64).to_i32
    raw_b = u_hcmd.read_u32_at(rp, 12_u64).to_i32
    sl = if raw_l < 0_i32 then 0_i32 elsif raw_l > max_x then max_x else raw_l end
    st = if raw_t < 0_i32 then 0_i32 elsif raw_t > max_y then max_y else raw_t end
    sr = if raw_r < sl then sl elsif raw_r > max_x then max_x else raw_r end
    sb = if raw_b < st then st elsif raw_b > max_y then max_y else raw_b end
    sw = (sr - sl).to_u32
    sh = (sb - st).to_u32
    if sw > 0_u32 && sh > 0_u32
      u_sm.device_ensure_hcmd_space!(h_device, 256_u64)
      mut rec = u_sm.device_load_hcmd_rec(h_device)
      _ = rec.cmd_begin_rendering_1rt!(
        sl, st, sw, sh,
        rt_iv_h, 1_u32, 0_u32, r_bits, g_bits, b_bits, a_bits,
        0_u64, 0_u32, 0_u32, cc_gw.VK_F32_ONE_BITS, 0_u32
      )
      _ = rec.cmd_end_rendering!
      u_sm.device_store_hcmd_rec!(h_device, rec)
    end
    ri += 1_u32
  end
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_clear_view(h_device: RawPtr, view_type: UInt32, h_view: RawPtr, p_color: RawPtr, p_rects: RawPtr, num_rects: UInt32)
  return if Ffi.null?(h_device) || Ffi.null?(h_view)
  u_sm.invalidate_view_dyn_shadow!(h_view)
  vh = u_hcmd.read_u64_at(h_view, Mem.offset_of[u_sm.Umd11View, :host_view_handle]())
  vk = u_hcmd.read_u32_at(h_view, Mem.offset_of[u_sm.Umd11View, :view_kind]())
  vmag = u_hcmd.read_u32_at(h_view, Mem.offset_of[u_sm.Umd11View, :magic]())
  # Honor Umd11View.view_kind == 1 (RTV) regardless of D3D11DDI_HANDLETYPE enum numbering,
  # and ALWAYS scope sub-rect clears to p_rects so WinUI/D2D shared atlases are never wiped!
  is_rtv = (vmag == u_sm.UMD11_VIEW_MAGIC && vk == 1_u32) || (vmag != u_sm.UMD11_VIEW_MAGIC && view_type == 1_u32)
  if is_rtv && !Ffi.null?(p_color)
    if num_rects > 0_u32 && !Ffi.null?(p_rects)
      emit_real_gpu_clear_rtv_rects!(h_device, h_view, p_color, p_rects, num_rects)
    else
      emit_real_gpu_clear_rtv!(h_device, h_view, p_color)
    end
  end
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_CLEAR_COLOR_IMAGE, vh.to_u32, num_rects, vk, view_type)
end

trusted def bump_draw_count!(h_device: RawPtr)
  off = Mem.offset_of[u_sm.Umd11Device, :draw_count]()
  u_hcmd.write_u64_at!(h_device, off, u_hcmd.read_u64_at(h_device, off) + 1_u64)
end

# Records a 100% real host-GPU Vulkan 1.3 Dynamic Rendering draw (direct or indirect) into HcmdRecorder.
trusted def emit_real_gpu_draw_impl!(
  h_device: RawPtr,
  is_indexed: Bool,
  count: UInt32,
  inst_count: UInt32,
  first_v_or_i: UInt32,
  base_vert: Int32,
  first_inst: UInt32,
  is_indirect: Bool,
  ind_buf_h: UInt64,
  ind_offset: UInt64
)
  return if !u_sm.device_gpu_ready?(h_device)
  if is_indirect
    return if ind_buf_h == 0_u64
  else
    return if count == 0_u32 || inst_count == 0_u32
  end
  cp = ctx_ptr(h_device)
  rtv_cnt = u_sm.mrt_clamp_rt_count(u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtv_count]()))
  rtv_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :rtvs]())
  mut rt_res: FixedArray[RawPtr, 8] = FixedArray.filled(Ffi.null)
  mut rt_img_h: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
  mut rt_iv_h: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
  mut rt_vk_fmts: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  mut active_rt_cnt: UInt32 = 0_u32
  mut any_rt_bound = false
  mut rt_w: UInt32 = 0_u32
  mut rt_h: UInt32 = 0_u32
  mut rt_samples: UInt32 = 1_u32
  mut a8_rt_mask: UInt32 = 0_u32
  mut rti: UInt32 = 0_u32
  while rti < rtv_cnt
    rtv_i = u_hcmd.read_vtable_slot(rtv_base, rti)
    if !Ffi.null?(rtv_i)
      cand_rt = u_hcmd.read_ptr_at(rtv_i, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
      if !Ffi.null?(cand_rt)
        cand_img = u_hcmd.read_u64_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
        cand_iv = u_sm.device_ensure_view_vk_handle!(h_device, rtv_i)
        cand_w = u_hcmd.read_u32_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :width]())
        cand_h = u_hcmd.read_u32_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :height]())
        if cand_img != 0_u64 && cand_iv != 0_u64 && cand_w > 0_u32 && cand_h > 0_u32
          ridx = rti.to_i64
          rt_res[ridx] = cand_rt
          rt_img_h[ridx] = cand_img
          rt_iv_h[ridx] = cand_iv
          # Prefer RTV's own vk_format (handles _SRGB views on _TYPELESS resources!)
          view_vk_fmt = u_hcmd.read_u32_at(rtv_i, Mem.offset_of[u_sm.Umd11View, :vk_format]())
          res_vk_fmt = u_hcmd.read_u32_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :vk_format]())
          rt_vk_fmts[ridx] = if view_vk_fmt != 0_u32 then view_vk_fmt elsif res_vk_fmt != 0_u32 then res_vk_fmt else u_fmts.VK_FORMAT_R8G8B8A8_UNORM end
          view_dxgi_rt = u_hcmd.read_u32_at(rtv_i, Mem.offset_of[u_sm.Umd11View, :dxgi_format]())
          res_dxgi_rt = u_hcmd.read_u32_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
          eff_dxgi_i = if view_dxgi_rt != 0_u32 then view_dxgi_rt else res_dxgi_rt end
          if eff_dxgi_i == u_fmts.DXGI_FORMAT_A8_UNORM
            a8_rt_mask = a8_rt_mask | (1_u32 << rti)
          end
          if !any_rt_bound
            rt_w = cand_w
            rt_h = cand_h
            raw_rt_sc = u_hcmd.read_u32_at(cand_rt, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
            rt_samples = if raw_rt_sc == 2_u32 || raw_rt_sc == 4_u32 || raw_rt_sc == 8_u32 then raw_rt_sc else 1_u32 end
            any_rt_bound = true
          else
            if cand_w < rt_w then rt_w = cand_w end
            if cand_h < rt_h then rt_h = cand_h end
          end
          active_rt_cnt = rti + 1_u32
        end
      end
    end
    rti += 1_u32
  end

  dsv = u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :dsv]())
  mut dsv_res = Ffi.null
  mut dsv_img_h: UInt64 = 0_u64
  mut dsv_iv_h: UInt64 = 0_u64
  mut dsv_vk_fmt: UInt32 = 0_u32
  mut dsv_dxgi_fmt: UInt32 = 0_u32
  mut dsv_lay: UInt32 = 0_u32
  if !Ffi.null?(dsv)
    cand_res = u_hcmd.read_ptr_at(dsv, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
    cand_iv = u_sm.device_ensure_view_vk_handle!(h_device, dsv)
    cand_fmt = u_hcmd.read_u32_at(dsv, Mem.offset_of[u_sm.Umd11View, :vk_format]())
    if !Ffi.null?(cand_res) && cand_iv != 0_u64 && cand_fmt != 0_u32
      cand_img = u_hcmd.read_u64_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
      cand_w = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :width]())
      cand_h = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :height]())
      raw_ds_sc = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :sample_count]())
      cand_sc = if raw_ds_sc == 2_u32 || raw_ds_sc == 4_u32 || raw_ds_sc == 8_u32 then raw_ds_sc else 1_u32 end
      if !any_rt_bound && cand_img != 0_u64 && cand_w > 0_u32 && cand_h > 0_u32
        # Depth/Stencil-only pass (OMSetRenderTargets(0, NULL, pDSV) — WinUI/D2D stencil clip mask!)
        dsv_res = cand_res
        dsv_img_h = cand_img
        dsv_iv_h = cand_iv
        dsv_vk_fmt = cand_fmt
        dsv_dxgi_fmt = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
        dsv_lay = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
        rt_w = cand_w
        rt_h = cand_h
        rt_samples = cand_sc
      elsif any_rt_bound && cand_img != 0_u64 && cand_w >= rt_w && cand_h >= rt_h && cand_sc == rt_samples
        dsv_res = cand_res
        dsv_img_h = cand_img
        dsv_iv_h = cand_iv
        dsv_vk_fmt = cand_fmt
        dsv_dxgi_fmt = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
        dsv_lay = u_hcmd.read_u32_at(cand_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
      end
    end
  end
  return if (!any_rt_bound && dsv_iv_h == 0_u64) || rt_w == 0_u32 || rt_h == 0_u32

  vs_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vs]())
  ps_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :ps]())
  gs_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :gs]())
  hs_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :hs]())
  ds_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :ds]())
  vs_obj = u_hcmd.read_ptr_at(vs_p, Mem.offset_of[u_sm.StageBindings, :shader]())
  ps_obj = u_hcmd.read_ptr_at(ps_p, Mem.offset_of[u_sm.StageBindings, :shader]())
  gs_obj = u_hcmd.read_ptr_at(gs_p, Mem.offset_of[u_sm.StageBindings, :shader]())
  hs_obj = u_hcmd.read_ptr_at(hs_p, Mem.offset_of[u_sm.StageBindings, :shader]())
  ds_obj = u_hcmd.read_ptr_at(ds_p, Mem.offset_of[u_sm.StageBindings, :shader]())
  return if Ffi.null?(vs_obj)
  il_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :input_layout]())
  is_a8_rt0 = (a8_rt_mask & 1_u32) != 0_u32
  vs_vk_h = u_sm.device_resolve_vs_module!(h_device, vs_obj, il_ptr)
  ps_vk_h = if !Ffi.null?(ps_obj) then u_sm.device_resolve_ps_module!(h_device, ps_obj, is_a8_rt0) else 0_u64 end
  gs_vk_h = if !Ffi.null?(gs_obj) && u_hcmd.read_u32_at(gs_obj, Mem.offset_of[u_sm.Umd11Shader, :magic]()) == u_sm.UMD11_SHADER_MAGIC
    u_hcmd.read_u64_at(gs_obj, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
  else
    0_u64
  end
  hs_vk_h = if !Ffi.null?(hs_obj) && u_hcmd.read_u32_at(hs_obj, Mem.offset_of[u_sm.Umd11Shader, :magic]()) == u_sm.UMD11_SHADER_MAGIC
    u_hcmd.read_u64_at(hs_obj, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
  else
    0_u64
  end
  ds_vk_h = if !Ffi.null?(ds_obj) && u_hcmd.read_u32_at(ds_obj, Mem.offset_of[u_sm.Umd11Shader, :magic]()) == u_sm.UMD11_SHADER_MAGIC
    u_hcmd.read_u64_at(ds_obj, Mem.offset_of[u_sm.Umd11Shader, :host_module_handle]())
  else
    0_u64
  end
  return if vs_vk_h == 0_u64
  return if !Ffi.null?(ps_obj) && ps_vk_h == 0_u64
  return if !Ffi.null?(gs_obj) && gs_vk_h == 0_u64
  return if !Ffi.null?(hs_obj) && hs_vk_h == 0_u64
  return if !Ffi.null?(ds_obj) && ds_vk_h == 0_u64

  vs_tbuf_mask = u_hcmd.read_u32_at(vs_obj, Mem.offset_of[u_sm.Umd11Shader, :texel_buf_srv_mask]())
  ps_tbuf_mask = if !Ffi.null?(ps_obj) then u_hcmd.read_u32_at(ps_obj, Mem.offset_of[u_sm.Umd11Shader, :texel_buf_srv_mask]()) else 0_u32 end

  # Sync Set 0 (PS) and Set 1 (VS) descriptor sets FIRST (may rotate vk_ds_ps / vk_ds_vs
  # into the next 8-slot ring entry without stalling the GPU!), THEN resolve pl_h/ds_ps/ds_vs
  # so cmd_bind_descriptor_set_one! binds the freshly-populated rotated descriptor sets!
  _ = u_sm.device_sync_stage_descriptors_mrt!(h_device, ps_tbuf_mask, vs_tbuf_mask, rt_img_h, active_rt_cnt, dsv_img_h)
  mut pl_h: UInt64 = 0_u64
  mut ds_ps: UInt64 = 0_u64
  mut ds_vs: UInt64 = 0_u64
  return if !u_sm.device_resolve_desc_layout_and_sets!(h_device, ps_tbuf_mask, vs_tbuf_mask, mut pl_h, mut ds_ps, mut ds_vs)

  pipe_h = u_sm.device_get_or_create_gfx_pipeline!(
    h_device, vs_vk_h, ps_vk_h, pl_h, active_rt_cnt, rt_vk_fmts, dsv_vk_fmt, rt_samples, a8_rt_mask,
    gs_vk_h, hs_vk_h, ds_vk_h
  )
  return if pipe_h == 0_u64

  u_sm.device_ensure_hcmd_space!(h_device, 3072_u64)

  mut rec = u_sm.device_load_hcmd_rec(h_device)
  # Transition all active non-aliasing PS/VS SRV images to SHADER_READ_ONLY_OPTIMAL before rendering
  mut stg: UInt32 = 0_u32
  while stg < 2_u32
    sp_base = Ffi.ptr_add(cp, if stg == 0_u32 then Mem.offset_of[u_sm.Umd11ContextState, :ps]() else Mem.offset_of[u_sm.Umd11ContextState, :vs]() end)
    srv_base = Ffi.ptr_add(sp_base, Mem.offset_of[u_sm.StageBindings, :srvs]())
    mut si: UInt32 = 0_u32
    while si < 16_u32
      srv_obj = u_hcmd.read_vtable_slot(srv_base, si)
      if !Ffi.null?(srv_obj) && u_hcmd.read_u32_at(srv_obj, Mem.offset_of[u_sm.Umd11View, :magic]()) == u_sm.UMD11_VIEW_MAGIC
        sres = u_hcmd.read_ptr_at(srv_obj, Mem.offset_of[u_sm.Umd11View, :resource_ptr]())
        if !Ffi.null?(sres) && u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :magic]()) == u_sm.UMD11_RESOURCE_MAGIC
          simg = u_hcmd.read_u64_at(sres, Mem.offset_of[u_sm.Umd11Resource, :vk_img_h]())
          if simg != 0_u64 && !u_sm.img_in_rt_list?(simg, rt_img_h, active_rt_cnt) && simg != dsv_img_h
            slay = u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
            if slay != cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
              sdim = u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :dimension]())
              smips_r = u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :mip_levels]())
              slays_r = u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :depth_or_layers]())
              smips = if smips_r > 0_u32 then smips_r else 1_u32 end
              slays = if sdim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 elsif slays_r > 0_u32 then slays_r else 1_u32 end
              sfmt = u_hcmd.read_u32_at(sres, Mem.offset_of[u_sm.Umd11Resource, :dxgi_format]())
              sasp = image_aspect_for_dxgi(sfmt)
              _ = rec.cmd_pipeline_barrier2_image64!(
                u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
                u_sm.VK_STAGE2_VERTEX_SHADER | u_sm.VK_STAGE2_FRAGMENT_SHADER, u_sm.VK_ACCESS2_SHADER_READ,
                simg, slay, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sasp, 0_u32, smips, 0_u32, slays
              )
              u_hcmd.write_u32_at!(sres, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            end
          end
        end
      end
      si += 1_u32
    end
    stg += 1_u32
  end

  # Transition every bound RTV image (0..active_rt_cnt) to COLOR_ATTACHMENT_OPTIMAL
  mut bti: UInt32 = 0_u32
  while bti < active_rt_cnt
    bidx = bti.to_i64
    if rt_iv_h[bidx] != 0_u64 && rt_img_h[bidx] != 0_u64 && !Ffi.null?(rt_res[bidx])
      cur_rt_lay = u_hcmd.read_u32_at(rt_res[bidx], Mem.offset_of[u_sm.Umd11Resource, :vk_layout]())
      if cur_rt_lay != cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        _ = rec.cmd_pipeline_barrier2_image64!(
          u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
          u_sm.VK_STAGE2_COLOR_ATTACHMENT_OUTPUT, u_sm.VK_ACCESS2_COLOR_ATTACHMENT_READ | u_sm.VK_ACCESS2_COLOR_ATTACHMENT_WRITE,
          rt_img_h[bidx], cur_rt_lay, cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
        )
        u_hcmd.write_u32_at!(rt_res[bidx], Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
      end
    end
    bti += 1_u32
  end
  dsv_has_st = u_sm.vk_format_has_stencil?(dsv_vk_fmt)
  if dsv_iv_h != 0_u64 && dsv_img_h != 0_u64 && dsv_lay != cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    dsv_asp = image_aspect_for_dxgi_all(dsv_dxgi_fmt)
    _ = rec.cmd_pipeline_barrier2_image64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_EARLY_FRAGMENT_TESTS | u_sm.VK_STAGE2_LATE_FRAGMENT_TESTS,
      u_sm.VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_READ | u_sm.VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_WRITE,
      dsv_img_h, dsv_lay, cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, dsv_asp, 0_u32, 1_u32, 0_u32, 1_u32
    )
    u_hcmd.write_u32_at!(dsv_res, Mem.offset_of[u_sm.Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
  end

  if is_indirect
    # Ensure any preceding host write / CS UAV / CopyBuffer write to the indirect-args buffer is visible to DRAW_INDIRECT.
    _ = rec.cmd_pipeline_barrier2_buffer64!(
      u_sm.VK_STAGE2_ALL_COMMANDS, u_sm.VK_ACCESS2_MEMORY_WRITE,
      u_sm.VK_STAGE2_DRAW_INDIRECT, u_sm.VK_ACCESS2_INDIRECT_COMMAND_READ,
      ind_buf_h, 0_u64, 0xFFFF_FFFF_FFFF_FFFF_u64
    )
  end

  # Begin dynamic rendering with all `active_rt_cnt` color attachments (LOAD_OP_LOAD=0, STORE_OP_STORE=0) + optional DSV
  empty_att = cc_vk.HcmdRenderingAttachment.color(0_u64, 2_u32, 1_u32, 0_u32, 0_u32, 0_u32, 0_u32)
  mut cols: FixedArray[cc_vk.HcmdRenderingAttachment, 8] = FixedArray.filled(empty_att)
  mut ci_att: UInt32 = 0_u32
  while ci_att < active_rt_cnt
    cidx = ci_att.to_i64
    if rt_iv_h[cidx] != 0_u64
      cols[cidx] = cc_vk.HcmdRenderingAttachment.color(rt_iv_h[cidx], 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32)
    end
    ci_att += 1_u32
  end
  has_d = dsv_iv_h != 0_u64
  d_att = if has_d then cc_vk.HcmdRenderingAttachment.depth_stencil(dsv_iv_h, 0_u32, 0_u32, cc_gw.VK_F32_ONE_BITS, 0_u32) else empty_att end
  eff_s = has_d && dsv_has_st
  s_att = if eff_s then cc_vk.HcmdRenderingAttachment.depth_stencil(dsv_iv_h, 0_u32, 0_u32, cc_gw.VK_F32_ONE_BITS, 0_u32) else empty_att end
  _ = rec.cmd_begin_rendering!(
    0_u32, 0_i32, 0_i32, rt_w, rt_h, 1_u32, 0_u32,
    cols, active_rt_cnt, has_d, d_att, eff_s, s_att
  )
  _ = rec.cmd_bind_pipeline!(0_u32, pipe_h)
  bf_p = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :blend_factor]())
  bf_a = u_hcmd.read_u32_at(bf_p, 12_u64)
  _ = rec.cmd_set_blend_constants!(
    if is_a8_rt0 then bf_a else u_hcmd.read_u32_at(bf_p, 0_u64) end,
    if is_a8_rt0 then bf_a else u_hcmd.read_u32_at(bf_p, 4_u64) end,
    if is_a8_rt0 then bf_a else u_hcmd.read_u32_at(bf_p, 8_u64) end,
    bf_a
  )
  st_ref = u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :stencil_ref]())
  _ = rec.cmd_set_stencil_reference!(3_u32, st_ref)
  if pl_h != 0_u64 && ds_ps != 0_u64
    _ = rec.cmd_bind_descriptor_set_one!(pl_h, 0_u32, 0_u32, ds_ps)
  end
  if pl_h != 0_u64 && ds_vs != 0_u64
    _ = rec.cmd_bind_descriptor_set_one!(pl_h, 0_u32, 1_u32, ds_vs)
  end

  # Bind all active vertex buffers
  vb_h_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vb_handles]())
  vb_o_base = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :vb_offsets]())
  mut slot: UInt32 = 0_u32
  while slot < 16_u32
    vb_res = u_hcmd.read_vtable_slot(vb_h_base, slot)
    if !Ffi.null?(vb_res)
      vb_h = u_hcmd.read_u64_at(vb_res, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
      if vb_h != 0_u64
        vb_off = u_hcmd.read_u32_at(vb_o_base, slot.to_u64 * 4_u64)
        _ = rec.cmd_bind_vertex_buffer_one!(slot, vb_h, vb_off.to_u64)
      end
    end
    slot += 1_u32
  end

  if is_indexed
    ib_res = u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_buffer]())
    if !Ffi.null?(ib_res)
      ib_h = u_hcmd.read_u64_at(ib_res, Mem.offset_of[u_sm.Umd11Resource, :vk_buf_h]())
      if ib_h != 0_u64
        ib_fmt = u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_format]())
        ib_off = u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :index_offset]())
        idx_ty = if ib_fmt == u_fmts.DXGI_FORMAT_R16_UINT then 0_u32 else 1_u32 end
        _ = rec.cmd_bind_index_buffer!(ib_h, ib_off.to_u64, idx_ty)
      end
    end
  end

  # Dynamic negative-height Vulkan viewport (D3D11 Y-up parity)
  vp_cnt = u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :viewport_count]())
  if vp_cnt > 0_u32
    vp0 = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :viewports]())
    _ = rec.cmd_set_viewport!(
      0_u16,
      u_hcmd.read_u32_at(vp0, 0_u64), u_hcmd.read_u32_at(vp0, 4_u64),
      u_hcmd.read_u32_at(vp0, 8_u64), u_hcmd.read_u32_at(vp0, 12_u64),
      u_hcmd.read_u32_at(vp0, 16_u64), u_hcmd.read_u32_at(vp0, 20_u64)
    )
  else
    mut def_vp = u_sm.VkViewportC.new(
      x: 0.0_f32, y: rt_h.to_f32, width: rt_w.to_f32, height: 0.0_f32 - rt_h.to_f32,
      min_depth: 0.0_f32, max_depth: 1.0_f32
    )
    dvp = Mem.addr_of(def_vp)
    _ = rec.cmd_set_viewport!(
      0_u16,
      u_hcmd.read_u32_at(dvp, 0_u64), u_hcmd.read_u32_at(dvp, 4_u64),
      u_hcmd.read_u32_at(dvp, 8_u64), u_hcmd.read_u32_at(dvp, 12_u64),
      u_hcmd.read_u32_at(dvp, 16_u64), u_hcmd.read_u32_at(dvp, 20_u64)
    )
  end

  # Dynamic scissor (defaults to full RT bounds unless ScissorEnable && scissor_count > 0)
  rs_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :rast_state]())
  scis_en = if !Ffi.null?(rs_ptr) then u_hcmd.read_u32_at(rs_ptr, Mem.offset_of[u_sm.Umd11RasterizerState, :scissor_enable]()) != 0_u32 else false end
  sc_cnt = u_hcmd.read_u32_at(cp, Mem.offset_of[u_sm.Umd11ContextState, :scissor_count]())
  if scis_en && sc_cnt > 0_u32
    sc0 = Ffi.ptr_add(cp, Mem.offset_of[u_sm.Umd11ContextState, :scissors]())
    raw_sl = u_hcmd.read_u32_at(sc0, 0_u64).to_i32
    raw_st = u_hcmd.read_u32_at(sc0, 4_u64).to_i32
    raw_sr = u_hcmd.read_u32_at(sc0, 8_u64).to_i32
    raw_sb = u_hcmd.read_u32_at(sc0, 12_u64).to_i32
    max_x = rt_w.to_i32
    max_y = rt_h.to_i32
    sl = if raw_sl < 0_i32 then 0_i32 elsif raw_sl > max_x then max_x else raw_sl end
    st = if raw_st < 0_i32 then 0_i32 elsif raw_st > max_y then max_y else raw_st end
    sr = if raw_sr < sl then sl elsif raw_sr > max_x then max_x else raw_sr end
    sb = if raw_sb < st then st elsif raw_sb > max_y then max_y else raw_sb end
    sw = (sr - sl).to_u32
    sh = (sb - st).to_u32
    _ = rec.cmd_set_scissor!(0_u16, sl, st, sw, sh)
  else
    _ = rec.cmd_set_scissor!(0_u16, 0_i32, 0_i32, rt_w, rt_h)
  end

  if is_indirect
    if is_indexed
      _ = rec.cmd_draw_indexed_indirect!(ind_buf_h, ind_offset, 1_u32, 20_u32)
    else
      _ = rec.cmd_draw_indirect!(ind_buf_h, ind_offset, 1_u32, 16_u32)
    end
  elsif is_indexed
    _ = rec.cmd_draw_indexed!(count, inst_count, first_v_or_i, base_vert, first_inst)
  else
    _ = rec.cmd_draw!(count, inst_count, first_v_or_i, first_inst)
  end
  _ = rec.cmd_end_rendering!
  u_sm.device_store_hcmd_rec!(h_device, rec)
end

trusted def emit_real_gpu_draw!(
  h_device: RawPtr,
  is_indexed: Bool,
  count: UInt32,
  inst_count: UInt32,
  first_v_or_i: UInt32,
  base_vert: Int32,
  first_inst: UInt32
)
  emit_real_gpu_draw_impl!(h_device, is_indexed, count, inst_count, first_v_or_i, base_vert, first_inst, false, 0_u64, 0_u64)
end

pub trusted def emit_real_gpu_draw_indirect!(
  h_device: RawPtr,
  is_indexed: Bool,
  ind_buf_h: UInt64,
  ind_offset: UInt64
)
  emit_real_gpu_draw_impl!(h_device, is_indexed, 0_u32, 0_u32, 0_u32, 0_i32, 0_u32, true, ind_buf_h, ind_offset)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw(h_device: RawPtr, vertex_count: UInt32, start_vertex: UInt32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  emit_real_gpu_draw!(h_device, false, vertex_count, 1_u32, start_vertex, 0_i32, 0_u32)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW, vertex_count, 1_u32, start_vertex, 0_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_indexed(h_device: RawPtr, index_count: UInt32, start_index: UInt32, base_vertex: Int32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  emit_real_gpu_draw!(h_device, true, index_count, 1_u32, start_index, base_vertex, 0_u32)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW_INDEXED, index_count, 1_u32, start_index, base_vertex.to_u32)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_instanced(h_device: RawPtr, vert_per_inst: UInt32, inst_count: UInt32, start_vert: UInt32, start_inst: UInt32)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  emit_real_gpu_draw!(h_device, false, vert_per_inst, inst_count, start_vert, 0_i32, start_inst)
  u_sm.device_record_hcmd_u32_4!(h_device, u_hcmd.HCMD_DRAW, vert_per_inst, inst_count, start_vert, start_inst)
end

#[extern_c(no_unwind, system)]
pub trusted def ddi_draw_indexed_instanced(
  h_device: RawPtr, idx_per_inst: UInt32, inst_count: UInt32,
  start_idx: UInt32, base_vert: Int32, start_inst: UInt32
)
  return if Ffi.null?(h_device)
  bump_draw_count!(h_device)
  emit_real_gpu_draw!(h_device, true, idx_per_inst, inst_count, start_idx, base_vert, start_inst)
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
