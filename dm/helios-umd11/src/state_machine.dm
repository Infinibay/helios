# Helios UMD11 — Adapter, Device, Context State Machine & Verified Invariants (`no_alloc`)
# Owns:    Umd11Adapter, Umd11Device, Umd11ContextState, Umd11Resource, Umd11View, Umd11Shader,
#          Umd11Query, Umd11CommandList, Umd11DeviceContextState, UmdAllowList matcher,
#          negative-viewport Y-flip, DXBC <=3-set binding map, RotateResourceIdentities
# Flow:    ddi_adapter / ddi_device_* / ddi_dxgi -> state_machine -> hcmd_bridge & dynamic_ring
# Safety:  100% no_alloc; freestanding Windows x64+x86 & Linux dm test compatible

module HeliosUmd11StateMachine
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import helios_client_core.win_heap as cc_heap
import helios_client_core.win_shm_transport as cc_tr
import helios_client_core.vk_wire_client as cc_vk

# ============================================================================
# 1. Pipeline Stage, Binding Limits & Descriptor Set ABI (Matches helios-shader-compiler!)
# ============================================================================

pub const STAGE_PS: UInt32 = 0_u32
pub const STAGE_VS: UInt32 = 1_u32
pub const STAGE_GS: UInt32 = 2_u32
pub const STAGE_HS: UInt32 = 3_u32
pub const STAGE_DS: UInt32 = 4_u32
pub const STAGE_CS: UInt32 = 5_u32

pub const MAX_CB_SLOTS: UInt32 = 14_u32
pub const MAX_SAMPLER_SLOTS: UInt32 = 16_u32
pub const MAX_SRV_SLOTS: UInt32 = 128_u32
pub const MAX_UAV_SLOTS: UInt32 = 64_u32
pub const MAX_RTV_SLOTS: UInt32 = 8_u32
pub const MAX_VB_SLOTS: UInt32 = 32_u32
pub const MAX_SO_SLOTS: UInt32 = 4_u32
pub const MAX_VIEWPORTS: UInt32 = 16_u32
pub const MAX_SCISSORS: UInt32 = 16_u32

# Query lifecycle states
pub const QUERY_IDLE: UInt32 = 0_u32
pub const QUERY_ACTIVE: UInt32 = 1_u32
pub const QUERY_ENDED: UInt32 = 2_u32
pub const QUERY_AVAILABLE: UInt32 = 3_u32

# D3D11 primitive topology constants (incl. 1..32 control point patchlists)
pub const TOPO_UNDEFINED: UInt32 = 0_u32
pub const TOPO_POINTLIST: UInt32 = 1_u32
pub const TOPO_LINELIST: UInt32 = 2_u32
pub const TOPO_LINESTRIP: UInt32 = 3_u32
pub const TOPO_TRIANGLELIST: UInt32 = 4_u32
pub const TOPO_TRIANGLESTRIP: UInt32 = 5_u32
pub const TOPO_1_CONTROL_POINT_PATCHLIST: UInt32 = 33_u32
pub const TOPO_32_CONTROL_POINT_PATCHLIST: UInt32 = 64_u32

# ============================================================================
# 2. Formally Verified Pipeline, Descriptor, Query & Rotation Invariants
# ============================================================================

# Matches RFC-0003 §1.2 DxbcGfx (<= 3 sets) / DxbcCs (1 set) strictly!
pub verified total def umd11_stage_descriptor_set(stage: UInt32) -> res: UInt32
  requires stage <= 5_u32
  ensures  res < 4_u32
  ensures  (stage == 0_u32 || stage == 5_u32 ==> res == 0_u32)
  ensures  (stage == 1_u32 ==> res == 1_u32)
  ensures  (stage >= 2_u32 && stage <= 4_u32 ==> res == 2_u32)

  if stage == STAGE_PS || stage == STAGE_CS
    0_u32
  elsif stage == STAGE_VS
    1_u32
  else
    2_u32
  end
end

pub verified total def binding_range_clamp(start_slot: UInt32, count: UInt32, max_slots: UInt32) -> res: UInt32
  requires max_slots <= 128_u32
  requires start_slot <= 256_u32 && count <= 256_u32
  ensures  (start_slot >= max_slots ==> res == 0_u32)
  ensures  (start_slot < max_slots ==> start_slot + res <= max_slots)
  ensures  res <= count

  return 0_u32 if start_slot >= max_slots
  avail = max_slots - start_slot
  if count <= avail then count else avail end
end

pub verified total def query_transition_valid?(from_st: UInt32, to_st: UInt32) -> res: Bool
  ensures (from_st > 3_u32 || to_st > 3_u32 ==> res == false)
  ensures (from_st == 0_u32 && to_st == 3_u32 ==> res == false)

  return false if from_st > 3_u32 || to_st > 3_u32
  if from_st == QUERY_IDLE
    to_st == QUERY_ACTIVE || to_st == QUERY_ENDED
  elsif from_st == QUERY_ACTIVE
    to_st == QUERY_ENDED
  elsif from_st == QUERY_ENDED
    to_st == QUERY_AVAILABLE || to_st == QUERY_ACTIVE
  else
    to_st == QUERY_ACTIVE || to_st == QUERY_ENDED || to_st == QUERY_AVAILABLE
  end
end

# Patch topology -> control point count (0 if non-patch, 1..32 for PATCHLIST).
pub verified total def topology_patch_control_points(topo: UInt32) -> res: UInt32
  ensures (topo < 33_u32 || topo > 64_u32 ==> res == 0_u32)
  ensures (topo >= 33_u32 && topo <= 64_u32 ==> res >= 1_u32 && res <= 32_u32)

  if topo >= TOPO_1_CONTROL_POINT_PATCHLIST && topo <= TOPO_32_CONTROL_POINT_PATCHLIST
    topo - 32_u32
  else
    0_u32
  end
end

# Cyclic rotation index for DXGI RotateResourceIdentities: (i + 1) % n is a bijection on [0, n).
pub verified total def rotate_next_index(idx: UInt32, count: UInt32) -> res: UInt32
  requires count >= 2_u32 && count <= 16_u32
  requires idx < count
  ensures  res < count
  ensures  res != idx

  if idx + 1_u32 == count then 0_u32 else idx + 1_u32 end
end

# Verifies ForcedSampleCount legal values (0 = disabled, or 1, 4, 8, 16 for UAV-only rendering).
pub verified total def forced_sample_count_valid?(n: UInt32) -> res: Bool
  ensures (n == 0_u32 || n == 1_u32 || n == 4_u32 || n == 8_u32 || n == 16_u32 ==> res == true)

  n == 0_u32 || n == 1_u32 || n == 4_u32 || n == 8_u32 || n == 16_u32
end

# Verifies ASCII case-insensitive byte equality for UmdAllowList matching.
pub verified total def ascii_lower_byte(b: UInt8) -> res: UInt8
  ensures (b >= 65_u8 && b <= 90_u8 ==> res == b + 32_u8)
  ensures ((b < 65_u8 || b > 90_u8) ==> res == b)

  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

# ============================================================================
# 3. UmdAllowList Safe M3->M4 DWM Cutover Gate (`no_alloc`)
# ============================================================================
# Checks whether `proc_exe` (full path or basename) matches any comma/semicolon-separated
# entry in `allowlist`. An empty allowlist (`allowlist_len == 0`) permits ALL processes (M4+ mode)!

pub trusted def umd_allowlist_permits_raw?(
  allow_ptr: RawPtr,
  allow_len: UInt64,
  proc_ptr: RawPtr,
  proc_len: UInt64
) -> Bool
  return true if allow_len == 0_u64 || Ffi.null?(allow_ptr)
  return false if proc_len == 0_u64 || Ffi.null?(proc_ptr)
  trusted(reason: "compare ASCII allowlist buffer against current process basename") do
    mut base_start: UInt64 = 0_u64
    mut p: UInt64 = 0_u64
    while p < proc_len
      c = Mem.volatile_read_u8(Ffi.ptr_add(proc_ptr, p))
      if c == 92_u8 || c == 47_u8
        base_start = p + 1_u64
      end
      p += 1_u64
    end
    base_len = proc_len - base_start
    return false if base_len == 0_u64

    mut i: UInt64 = 0_u64
    while i < allow_len
      while i < allow_len
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, i))
        break if ch != 44_u8 && ch != 59_u8 && ch != 32_u8 && ch != 9_u8
        i += 1_u64
      end
      break if i >= allow_len
      tok_start = i
      while i < allow_len
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, i))
        break if ch == 44_u8 || ch == 59_u8
        i += 1_u64
      end
      mut tok_end = i
      while tok_end > tok_start
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_end - 1_u64))
        break if ch != 32_u8 && ch != 9_u8
        tok_end -= 1_u64
      end
      tok_len = tok_end - tok_start
      if tok_len == 1_u64 && Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_start)) == 42_u8
        return true
      end
      if tok_len == base_len
        mut eq = true
        mut k: UInt64 = 0_u64
        while k < tok_len
          a = ascii_lower_byte(Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_start + k)))
          b = ascii_lower_byte(Mem.volatile_read_u8(Ffi.ptr_add(proc_ptr, base_start + k)))
          if a != b
            eq = false
            break
          end
          k += 1_u64
        end
        return true if eq
      end
    end
    false
  end
end

pub def umd_allowlist_permits?(
  allowlist: StrView,
  proc_path: StrView
) -> Bool
  alen = allowlist.size
  return true if alen == 0_u64
  # Extract basename of proc_path (after last '\' or '/')
  plen = proc_path.size
  mut base_start: UInt64 = 0_u64
  mut p: UInt64 = 0_u64
  while p < plen
    c = proc_path.byte_at(p)
    if c == 92_u8 || c == 47_u8
      base_start = p + 1_u64
    end
    p += 1_u64
  end
  base_len = plen - base_start
  return false if base_len == 0_u64

  # Scan comma/semicolon-separated tokens in allowlist
  mut i: UInt64 = 0_u64
  while i < alen
    # Skip separators and whitespace
    while i < alen
      ch = allowlist.byte_at(i)
      break if ch != 44_u8 && ch != 59_u8 && ch != 32_u8 && ch != 9_u8
      i += 1_u64
    end
    break if i >= alen
    tok_start = i
    while i < alen
      ch = allowlist.byte_at(i)
      break if ch == 44_u8 || ch == 59_u8
      i += 1_u64
    end
    mut tok_end = i
    while tok_end > tok_start
      ch = allowlist.byte_at(tok_end - 1_u64)
      break if ch != 32_u8 && ch != 9_u8
      tok_end -= 1_u64
    end
    tok_len = tok_end - tok_start
    # Wildcard '*' permits all
    if tok_len == 1_u64 && allowlist.byte_at(tok_start) == 42_u8
      return true
    end
    if tok_len == base_len
      mut eq = true
      mut k: UInt64 = 0_u64
      while k < tok_len
        a = ascii_lower_byte(allowlist.byte_at(tok_start + k))
        b = ascii_lower_byte(proc_path.byte_at(base_start + k))
        if a != b
          eq = false
          break
        end
        k += 1_u64
      end
      return true if eq
    end
  end
  false
end

# ============================================================================
# 4. Negative-Height Viewport Y-Flip Conversion (D3D11 -> Vulkan 1.3 Parity)
# ============================================================================

#[repr(C)]
pub struct VkViewportC
  x: Float32
  y: Float32
  width: Float32
  height: Float32
  min_depth: Float32
  max_depth: Float32
end

# Applies VK_KHR_maintenance1 / Vulkan 1.1+ negative viewport height so VS never negates Y!
pub def d3d11_viewport_to_vk(vp: u_ddi.D3d10DdiViewport) -> VkViewportC
  VkViewportC.new(
    x: vp.TopLeftX,
    y: vp.TopLeftY + vp.Height,
    width: vp.Width,
    height: 0.0_f32 - vp.Height,
    min_depth: vp.MinDepth,
    max_depth: vp.MaxDepth
  )
end

# ============================================================================
# 5. Core Driver Objects (`#[repr(C)]`, `no_alloc`, Private Runtime Storage)
# ============================================================================

pub const UMD11_ADAPTER_MAGIC: UInt32 = 0x31414C48_u32  # 'HLA1'
pub const UMD11_DEVICE_MAGIC: UInt32 = 0x31444C48_u32   # 'HLD1'
pub const UMD11_RESOURCE_MAGIC: UInt32 = 0x31524C48_u32 # 'HLR1'
pub const UMD11_VIEW_MAGIC: UInt32 = 0x31564C48_u32     # 'HLV1'
pub const UMD11_SHADER_MAGIC: UInt32 = 0x31534C48_u32   # 'HLS1'
pub const UMD11_QUERY_MAGIC: UInt32 = 0x31514C48_u32    # 'HLQ1'
pub const UMD11_CMDLIST_MAGIC: UInt32 = 0x31434C48_u32  # 'HLC1'
pub const UMD11_CTXSTATE_MAGIC: UInt32 = 0x31584C48_u32 # 'HLX1'

#[repr(C)]
pub struct Umd11Adapter
  magic: UInt32
  iface_version: UInt32
  build_version: UInt32
  flags: UInt32
  h_rt_adapter: RawPtr
  p_adapter_callbacks: RawPtr
  shm_total_size: UInt64
  next_context_id: UInt32
  active_devices: UInt32
end

#[repr(C)]
pub struct Umd11Resource
  magic: UInt32
  dimension: UInt32
  usage: UInt32
  bind_flags: UInt32
  map_flags: UInt32
  misc_flags: UInt32
  dxgi_format: UInt32
  vk_format: UInt32
  width: UInt32
  height: UInt32
  depth_or_layers: UInt32
  mip_levels: UInt32
  sample_count: UInt32
  row_pitch: UInt32
  slice_pitch: UInt32
  min_lod_bits: UInt32
  priority: UInt32
  offered: UInt32
  staging_busy: UInt32
  a8_swizzle: UInt32
  host_handle: UInt64
  global_surf_id: UInt64
  d3dkmt_alloc_handle: UInt32
  keyed_mutex_sync_id_lo: UInt32
  keyed_mutex_sync_id_hi: UInt32
  dynamic_ring_off_lo: UInt32
  dynamic_ring_off_hi: UInt32
  allocation_size: UInt64
  backing_cpu_ptr: RawPtr
  last_mapped_ptr: RawPtr
end

#[repr(C)]
pub struct Umd11View
  magic: UInt32
  view_kind: UInt32        # 1=RTV, 2=SRV, 3=DSV, 4=UAV
  dxgi_format: UInt32
  vk_format: UInt32
  first_mip: UInt32
  mip_count: UInt32
  first_slice: UInt32
  slice_count: UInt32
  plane_slice: UInt32      # 0=Y/color, 1=UV (NV12/P010 planar views!)
  uav_flags: UInt32        # bit0=RAW, bit1=APPEND, bit2=COUNTER
  host_view_handle: UInt64
  counter_buf_handle: UInt64
  resource_ptr: RawPtr
end

#[repr(C)]
pub struct Umd11Shader
  magic: UInt32
  stage: UInt32            # STAGE_PS..STAGE_CS
  spirv_len: UInt32
  has_stream_out: UInt32
  patch_control_points: UInt32
  used_set_mask: UInt32
  has_const_color: UInt32
  const_rgba: UInt32
  host_module_handle: UInt64
  blake3_hash: FixedArray[UInt8, 32]
end

#[repr(C)]
pub struct Umd11InputLayout
  magic: UInt32
  elem_count: UInt32
  stride_hint: UInt32
  layout_hash: UInt32
end

#[repr(C)]
pub struct Umd11BlendState
  magic: UInt32
  alpha_to_coverage: UInt32
  independent_blend: UInt32
  logic_op_enable: UInt32
  rt0_blend_enable: UInt32
  rt0_write_mask: UInt32
end

#[repr(C)]
pub struct Umd11DepthStencilState
  magic: UInt32
  depth_enable: UInt32
  depth_write_mask: UInt32
  depth_func: UInt32
  stencil_enable: UInt32
  stencil_read_mask: UInt32
  stencil_write_mask: UInt32
end

#[repr(C)]
pub struct Umd11RasterizerState
  magic: UInt32
  fill_mode: UInt32
  cull_mode: UInt32
  front_ccw: UInt32
  depth_clip_enable: UInt32
  scissor_enable: UInt32
  multisample_enable: UInt32
  forced_sample_count: UInt32
  conservative_raster_mode: UInt32
end

#[repr(C)]
pub struct Umd11SamplerState
  magic: UInt32
  filter: UInt32
  addr_u: UInt32
  addr_v: UInt32
  addr_w: UInt32
  max_anisotropy: UInt32
  comparison_func: UInt32
  host_sampler_handle: UInt64
end

#[repr(C)]
pub struct Umd11Query
  magic: UInt32
  query_type: UInt32
  state: UInt32
  misc_flags: UInt32
  submit_fence: UInt64
  result_u64_0: UInt64
  result_u64_1: UInt64
  host_pool_handle: UInt64
  query_index: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct Umd11CommandList
  magic: UInt32
  abandoned: UInt32
  executed_count: UInt32
  _pad: UInt32
  batch: u_hcmd.InlineHcmdBatch
end

#[repr(C)]
pub struct StageBindings
  shader: RawPtr
  cb_handles: FixedArray[RawPtr, 14]
  cb_first_const: FixedArray[UInt32, 14]
  cb_num_const: FixedArray[UInt32, 14]
  samplers: FixedArray[RawPtr, 16]
  srvs: FixedArray[RawPtr, 16]   # compact hot-slot mirror (full 128 tracked via mask/HCMD)
  srv_bound_count: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct Umd11ContextState
  magic: UInt32
  is_deferred: UInt32
  topology: UInt32
  index_format: UInt32
  index_offset: UInt32
  viewport_count: UInt32
  scissor_count: UInt32
  rtv_count: UInt32
  uav_start_slot: UInt32
  uav_count: UInt32
  so_target_count: UInt32
  stencil_ref: UInt32
  sample_mask: UInt32
  predicate_value: UInt32
  text_filter_w: UInt32
  text_filter_h: UInt32
  blend_factor: FixedArray[Float32, 4]
  input_layout: RawPtr
  index_buffer: RawPtr
  blend_state: RawPtr
  ds_state: RawPtr
  rast_state: RawPtr
  dsv: RawPtr
  predicate_query: RawPtr
  rtvs: FixedArray[RawPtr, 8]
  uavs: FixedArray[RawPtr, 8]
  so_targets: FixedArray[RawPtr, 4]
  so_offsets: FixedArray[UInt32, 4]
  vb_handles: FixedArray[RawPtr, 16]
  vb_strides: FixedArray[UInt32, 16]
  vb_offsets: FixedArray[UInt32, 16]
  viewports: FixedArray[VkViewportC, 16]
  scissors: FixedArray[u_ddi.RectC, 16]
  vs: StageBindings
  ps: StageBindings
  gs: StageBindings
  hs: StageBindings
  ds: StageBindings
  cs: StageBindings
end

#[repr(C)]
pub struct Umd11DeviceContextState
  magic: UInt32
  feature_level: UInt32
  saved_topology: UInt32
  saved_stencil_ref: UInt32
  saved_sample_mask: UInt32
  _pad: UInt32
  saved_vs: RawPtr
  saved_ps: RawPtr
  saved_gs: RawPtr
  saved_hs: RawPtr
  saved_ds: RawPtr
  saved_cs: RawPtr
  saved_input_layout: RawPtr
  saved_blend: RawPtr
  saved_ds_state: RawPtr
  saved_rast: RawPtr
end

#[repr(C)]
pub struct Umd11Device
  magic: UInt32
  iface_version: UInt32
  build_version: UInt32
  create_flags: UInt32
  context_id: UInt32
  sync_slot: UInt32
  last_hr: Int32
  marker_mode: UInt32
  adapter_ptr: RawPtr
  h_rt_device: RawPtr
  h_rt_core_layer: RawPtr
  p_kt_callbacks: RawPtr
  p_um_callbacks: RawPtr
  p_dxgi_callbacks: RawPtr
  h_kmd_context: RawPtr
  host_timeline_sem_id: UInt64
  timeline_value: UInt64
  completed_fence: UInt64
  next_host_handle: UInt64
  next_global_surf_id: UInt64
  draw_count: UInt64
  dispatch_count: UInt64
  present_count: UInt64
  flush_count: UInt64
  shm_attached: UInt32
  shm_packets_pushed: UInt32
  shm_tr: cc_tr.WinShmTransport
  last_dma_token: u_ddi.HeliosDmaPrivateData
  dyn_ring: u_ring.DynamicStagingRing
  hcmd_batch: u_hcmd.InlineHcmdBatch
  ctx: Umd11ContextState
end

pub def empty_stage_bindings -> StageBindings
  StageBindings.new(
    shader: Ffi.null,
    cb_handles: FixedArray.filled(Ffi.null),
    cb_first_const: FixedArray.filled(0_u32),
    cb_num_const: FixedArray.filled(0_u32),
    samplers: FixedArray.filled(Ffi.null),
    srvs: FixedArray.filled(Ffi.null),
    srv_bound_count: 0_u32,
    _pad: 0_u32
  )
end

pub def empty_context_state(is_deferred: Bool) -> Umd11ContextState
  zero_vp = VkViewportC.new(x: 0.0_f32, y: 0.0_f32, width: 0.0_f32, height: 0.0_f32, min_depth: 0.0_f32, max_depth: 1.0_f32)
  zero_rc = u_ddi.RectC.new(left: 0_i32, top: 0_i32, right: 0_i32, bottom: 0_i32)
  Umd11ContextState.new(
    magic: UMD11_CTXSTATE_MAGIC,
    is_deferred: if is_deferred then 1_u32 else 0_u32 end,
    topology: TOPO_UNDEFINED,
    index_format: 0_u32,
    index_offset: 0_u32,
    viewport_count: 0_u32,
    scissor_count: 0_u32,
    rtv_count: 0_u32,
    uav_start_slot: 0_u32,
    uav_count: 0_u32,
    so_target_count: 0_u32,
    stencil_ref: 0_u32,
    sample_mask: 0xFFFF_FFFF_u32,
    predicate_value: 0_u32,
    text_filter_w: 1_u32,
    text_filter_h: 1_u32,
    blend_factor: FixedArray.filled(0.0_f32),
    input_layout: Ffi.null,
    index_buffer: Ffi.null,
    blend_state: Ffi.null,
    ds_state: Ffi.null,
    rast_state: Ffi.null,
    dsv: Ffi.null,
    predicate_query: Ffi.null,
    rtvs: FixedArray.filled(Ffi.null),
    uavs: FixedArray.filled(Ffi.null),
    so_targets: FixedArray.filled(Ffi.null),
    so_offsets: FixedArray.filled(0_u32),
    vb_handles: FixedArray.filled(Ffi.null),
    vb_strides: FixedArray.filled(0_u32),
    vb_offsets: FixedArray.filled(0_u32),
    viewports: FixedArray.filled(zero_vp),
    scissors: FixedArray.filled(zero_rc),
    vs: empty_stage_bindings,
    ps: empty_stage_bindings,
    gs: empty_stage_bindings,
    hs: empty_stage_bindings,
    ds: empty_stage_bindings,
    cs: empty_stage_bindings
  )
end

pub trusted def init_device_in_place!(
  dev_ptr: RawPtr,
  adapter_ptr: RawPtr,
  h_rt_device: RawPtr,
  h_rt_core_layer: RawPtr,
  p_kt_callbacks: RawPtr,
  p_um_callbacks: RawPtr,
  p_dxgi_callbacks: RawPtr,
  iface_version: UInt32,
  build_version: UInt32,
  create_flags: UInt32,
  context_id: UInt32
)
  return if Ffi.null?(dev_ptr)
  trusted(reason: "zero-initialize Umd11Device storage in place without large stack allocation") do
    Mem.volatile_zero(dev_ptr, Mem.size_of[Umd11Device]())
  end
  is_deferred = (create_flags & 0x0002_u32) != 0_u32
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :magic](), UMD11_DEVICE_MAGIC)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :iface_version](), iface_version)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :build_version](), build_version)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :create_flags](), create_flags)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :context_id](), context_id)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :sync_slot](), 320_u32)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :adapter_ptr](), adapter_ptr)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_device](), h_rt_device)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_core_layer](), h_rt_core_layer)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_kt_callbacks](), p_kt_callbacks)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_um_callbacks](), p_um_callbacks)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_dxgi_callbacks](), p_dxgi_callbacks)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :host_timeline_sem_id](), context_id.to_u64 + 1000_u64)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :next_host_handle](), 1_u64)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :next_global_surf_id](), 1_u64)

  mut tok = u_hcmd.build_dma_sync_token(u_ddi.HLDT_OP_SUBMIT_DMA_BATCH, 0_u32, context_id.to_u64 + 1000_u64, 0_u64, 0_u64, 320_u32, context_id)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :last_dma_token]()), Mem.addr_of(tok), Mem.size_of[u_ddi.HeliosDmaPrivateData]())

  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]()), Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())

  mut hb = u_hcmd.InlineHcmdBatch.create(is_deferred)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]()), Mem.addr_of(hb), Mem.size_of[u_hcmd.InlineHcmdBatch]())

  # Live KMD SHM attach via helios-client-core (ESC_QUERY_SHM_INFO -> ESC_LEASE_SHM_QUEUE -> ESC_MAP_SHM_USER)
  if !Ffi.null?(p_kt_callbacks)
    pfn_esc = u_hcmd.read_vtable_slot(p_kt_callbacks, u_hcmd.KTCB_ESCAPE)
    if !Ffi.null?(pfn_esc)
      h_rt_adp = if !Ffi.null?(adapter_ptr)
        u_hcmd.read_ptr_at(adapter_ptr, Mem.offset_of[Umd11Adapter, :h_rt_adapter]())
      else
        Ffi.null
      end
      wow64_cap = if Mem.size_of[RawPtr]() == 4_u64 then 33554432_u64 else 0_u64 end
      match cc_tr.WinShmTransport.attach_via_escape!(pfn_esc, h_rt_adp, h_rt_device, Ffi.null, wow64_cap)
        when Some(tr0)
          mut tr = tr0
          tr.set_context_id!(context_id)
          tr.set_timeline_sem!(context_id.to_u64 + 1000_u64, 320_u32)
          u_hcmd.mem_copy!(
            Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]()),
            Mem.addr_of(tr),
            Mem.size_of[cc_tr.WinShmTransport]()
          )
          u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 1_u32)
          if tr.coh_heap_sz >= u_ring.RING_MIN_CAPACITY
            ring_cap = if tr.coh_heap_sz >= u_ring.RING_DEFAULT_CAPACITY then u_ring.RING_DEFAULT_CAPACITY else tr.coh_heap_sz end
            mut live_dr = u_ring.DynamicStagingRing.create(tr.coh_heap_off, ring_cap)
            u_hcmd.mem_copy!(
              Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]()),
              Mem.addr_of(live_dr),
              Mem.size_of[u_ring.DynamicStagingRing]()
            )
          end
        when None
          u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 0_u32)
      end
    end
  end

  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :magic](), UMD11_CTXSTATE_MAGIC)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :is_deferred](), if is_deferred then 1_u32 else 0_u32 end)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :sample_mask](), 0xFFFF_FFFF_u32)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :text_filter_w](), 1_u32)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :text_filter_h](), 1_u32)
end

pub trusted def device_set_error!(dev_ptr: RawPtr, hr: Int32)
  return if Ffi.null?(dev_ptr) || hr == u_ddi.S_OK
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :last_hr](), hr.to_u32)
  p_um = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :p_um_callbacks]())
  h_cl = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_core_layer]())
  u_hcmd.invoke_set_error_cb!(p_um, h_cl, hr)
end

# Zero-copy in-place helpers on Umd11Device / Umd11Resource / Umd11View / Umd11Query
pub trusted def device_alloc_host_handle!(dev_ptr: RawPtr) -> UInt64
  off = Mem.offset_of[Umd11Device, :next_host_handle]()
  hh = u_hcmd.read_u64_at(dev_ptr, off)
  u_hcmd.write_u64_at!(dev_ptr, off, hh + 1_u64)
  hh
end

pub trusted def device_alloc_global_surf_id!(dev_ptr: RawPtr) -> UInt64
  off = Mem.offset_of[Umd11Device, :next_global_surf_id]()
  gid = u_hcmd.read_u64_at(dev_ptr, off)
  u_hcmd.write_u64_at!(dev_ptr, off, gid + 1_u64)
  gid
end

pub trusted def device_record_hcmd_u32_4!(dev_ptr: RawPtr, op: UInt16, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  _ = batch.record_u32_4!(op, a0, a1, a2, a3)
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_record_hcmd_u64_2!(dev_ptr: RawPtr, op: UInt16, a0: UInt64, a1: UInt64)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  _ = batch.record_u64_2!(op, a0, a1)
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_reset_hcmd_batch!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  batch.reset!
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_detach_shm!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  return if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) == 0_u32
  p_kt = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :p_kt_callbacks]())
  if !Ffi.null?(p_kt)
    pfn_esc = u_hcmd.read_vtable_slot(p_kt, u_hcmd.KTCB_ESCAPE)
    if !Ffi.null?(pfn_esc)
      adp_p = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :adapter_ptr]())
      h_rt_adp = if !Ffi.null?(adp_p) then u_hcmd.read_ptr_at(adp_p, Mem.offset_of[Umd11Adapter, :h_rt_adapter]()) else Ffi.null end
      h_rt_dev = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_device]())
      h_ctx = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_kmd_context]())
      tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
      shm_base = u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base]())
      q_id = u_hcmd.read_u32_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :queue_id]())
      if shm_base != 0_u64
        _ = cc_tr.escape_unmap_shm_user!(pfn_esc, h_rt_adp, h_rt_dev, h_ctx, shm_base)
        _ = cc_tr.escape_release_shm_queue!(pfn_esc, h_rt_adp, h_rt_dev, h_ctx, q_id)
        u_hcmd.write_u64_at!(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base](), 0_u64)
      end
    end
  end
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 0_u32)
end

pub trusted def device_shm_base(dev_ptr: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr)
  return 0_u64 if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) == 0_u32
  tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
  u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base]())
end

pub trusted def device_u64_to_ptr(addr: UInt64) -> RawPtr
  cc_heap.fs_u64_to_ptr(addr)
end

pub trusted def res_alloc_backing(sz: UInt64) -> RawPtr
  return Ffi.null if sz == 0_u64 || sz > 67108864_u64
  cc_heap.win_heap_alloc_zeroed(sz, 16_u64)
end

pub trusted def res_free_backing!(ptr: RawPtr, sz: UInt64)
  return if Ffi.null?(ptr)
  cc_heap.win_heap_free(ptr, sz, 16_u64)
end

pub def f32_to_unorm8(v: Float32) -> UInt32
  if v <= 0.0_f32
    0_u32
  elsif v >= 1.0_f32
    255_u32
  else
    ((v * 255.0_f32) + 0.5_f32).to_i32.to_u32
  end
end

pub def pack_rgba_for_dxgi(r: Float32, g: Float32, b: Float32, a: Float32, dxgi_fmt: UInt32) -> UInt32
  rb = f32_to_unorm8(r)
  gb = f32_to_unorm8(g)
  bb = f32_to_unorm8(b)
  ab = f32_to_unorm8(a)
  if dxgi_fmt == u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM || dxgi_fmt == u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || dxgi_fmt == u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM
    bb | (gb << 8_u32) | (rb << 16_u32) | (ab << 24_u32)
  else
    rb | (gb << 8_u32) | (bb << 16_u32) | (ab << 24_u32)
  end
end

# Decodes SM4/SM5 DXBC SHDR/SHEX token stream for `mov o0.xyzw, l(r,g,b,a)` constant PS outputs.
# Returns `(has_const_u64 << 32) | packed_rgba8_u64` (0xAABBGGRR).
pub trusted def parse_ps_const_color_rgba(p_code: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(p_code)
  total_dwords = u_hcmd.read_u32_at(p_code, 4_u64)
  return 0_u64 if total_dwords < 4_u32 || total_dwords > 65536_u32
  mut has_r0: UInt32 = 0_u32
  mut r0_rgba: UInt32 = 0_u32
  mut pc: UInt32 = 2_u32
  while pc < total_dwords
    tok = u_hcmd.read_u32_at(p_code, pc.to_u64 * 4_u64)
    op = tok & 0x7FF_u32
    ilen = (tok >> 24_u32) & 0x7F_u32
    break if ilen == 0_u32 || pc + ilen > total_dwords
    if op == 54_u32 && ilen >= 4_u32
      mut pos = pc + 1_u32
      dst_tok = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
      dst_type = (dst_tok >> 12_u32) & 0xFF_u32
      dst_dim = (dst_tok >> 20_u32) & 0x3_u32
      mut cur_tok = dst_tok
      pos += 1_u32
      while (cur_tok & 0x8000_0000_u32) != 0_u32 && pos < pc + ilen
        cur_tok = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
        pos += 1_u32
      end
      mut dst_idx: UInt32 = 0_u32
      if dst_dim == 1_u32 && pos < pc + ilen
        dst_idx = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
        pos += 1_u32
      end
      if (dst_type == 2_u32 || dst_type == 0_u32) && dst_idx == 0_u32 && pos < pc + ilen
        src_tok = u_hcmd.read_u32_at(p_code, pos.to_u64 * 4_u64)
        src_type = (src_tok >> 12_u32) & 0xFF_u32
        src_comps = src_tok & 0x3_u32
        if src_type == 4_u32 && src_comps == 2_u32 && pos + 4_u32 < pc + ilen
          r = u_hcmd.read_f32_at(p_code, (pos + 1_u32).to_u64 * 4_u64)
          g = u_hcmd.read_f32_at(p_code, (pos + 2_u32).to_u64 * 4_u64)
          b = u_hcmd.read_f32_at(p_code, (pos + 3_u32).to_u64 * 4_u64)
          a = u_hcmd.read_f32_at(p_code, (pos + 4_u32).to_u64 * 4_u64)
          rgba = pack_rgba_for_dxgi(r, g, b, a, u_fmts.DXGI_FORMAT_R8G8B8A8_UNORM)
          if dst_type == 2_u32
            return (1_u64 << 32_u64) | rgba.to_u64
          else
            has_r0 = 1_u32
            r0_rgba = rgba
          end
        elsif dst_type == 2_u32 && src_type == 0_u32 && has_r0 != 0_u32 && pos + 1_u32 < pc + ilen
          if u_hcmd.read_u32_at(p_code, (pos + 1_u32).to_u64 * 4_u64) == 0_u32
            return (1_u64 << 32_u64) | r0_rgba.to_u64
          end
        end
      end
    end
    pc += ilen
  end
  0_u64
end

pub trusted def clear_rtv_backing!(h_rtv: RawPtr, p_color_rgba: RawPtr)
  return if Ffi.null?(h_rtv) || Ffi.null?(p_color_rgba)
  res_ptr = u_hcmd.read_ptr_at(h_rtv, Mem.offset_of[Umd11View, :resource_ptr]())
  return if Ffi.null?(res_ptr)
  dst = u_hcmd.read_ptr_at(res_ptr, Mem.offset_of[Umd11Resource, :backing_cpu_ptr]())
  return if Ffi.null?(dst)
  w = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :width]())
  h = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :height]())
  rp = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :row_pitch]())
  fmt = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :dxgi_format]())
  return if w == 0_u32 || h == 0_u32 || rp < w * 4_u32
  r = u_hcmd.read_f32_at(p_color_rgba, 0_u64)
  g = u_hcmd.read_f32_at(p_color_rgba, 4_u64)
  b = u_hcmd.read_f32_at(p_color_rgba, 8_u64)
  a = u_hcmd.read_f32_at(p_color_rgba, 12_u64)
  packed = pack_rgba_for_dxgi(r, g, b, a, fmt)
  mut y: UInt32 = 0_u32
  while y < h
    row_base = Ffi.ptr_add(dst, y.to_u64 * rp.to_u64)
    mut x: UInt32 = 0_u32
    while x < w
      u_hcmd.write_u32_at!(row_base, x.to_u64 * 4_u64, packed)
      x += 1_u32
    end
    y += 1_u32
  end
end

pub trusted def copy_resource_backing!(h_dst: RawPtr, h_src: RawPtr)
  return if Ffi.null?(h_dst) || Ffi.null?(h_src)
  dst_cpu = u_hcmd.read_ptr_at(h_dst, Mem.offset_of[Umd11Resource, :backing_cpu_ptr]())
  src_cpu = u_hcmd.read_ptr_at(h_src, Mem.offset_of[Umd11Resource, :backing_cpu_ptr]())
  return if Ffi.null?(dst_cpu) || Ffi.null?(src_cpu)
  dst_sz = u_hcmd.read_u64_at(h_dst, Mem.offset_of[Umd11Resource, :allocation_size]())
  src_sz = u_hcmd.read_u64_at(h_src, Mem.offset_of[Umd11Resource, :allocation_size]())
  dst_rp = u_hcmd.read_u32_at(h_dst, Mem.offset_of[Umd11Resource, :row_pitch]())
  src_rp = u_hcmd.read_u32_at(h_src, Mem.offset_of[Umd11Resource, :row_pitch]())
  h = u_hcmd.read_u32_at(h_src, Mem.offset_of[Umd11Resource, :height]())
  if dst_rp == src_rp
    n = if dst_sz < src_sz then dst_sz else src_sz end
    cc_heap.fs_copy_bytes!(dst_cpu, src_cpu, n)
  elsif h > 0_u32
    row_bytes = if dst_rp < src_rp then dst_rp.to_u64 else src_rp.to_u64 end
    mut y: UInt32 = 0_u32
    while y < h
      cc_heap.fs_copy_bytes!(
        Ffi.ptr_add(dst_cpu, y.to_u64 * dst_rp.to_u64),
        Ffi.ptr_add(src_cpu, y.to_u64 * src_rp.to_u64),
        row_bytes
      )
      y += 1_u32
    end
  end
end

pub trusted def rasterize_bound_triangles!(h_device: RawPtr, vertex_count: UInt32, start_vertex: UInt32)
  return if Ffi.null?(h_device) || vertex_count < 3_u32
  cp = Ffi.ptr_add(h_device, Mem.offset_of[Umd11Device, :ctx]())
  rtv_cnt = u_hcmd.read_u32_at(cp, Mem.offset_of[Umd11ContextState, :rtv_count]())
  return if rtv_cnt == 0_u32
  rtv0 = u_hcmd.read_vtable_slot(Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :rtvs]()), 0_u32)
  return if Ffi.null?(rtv0)
  rt_res = u_hcmd.read_ptr_at(rtv0, Mem.offset_of[Umd11View, :resource_ptr]())
  return if Ffi.null?(rt_res)
  dst = u_hcmd.read_ptr_at(rt_res, Mem.offset_of[Umd11Resource, :backing_cpu_ptr]())
  return if Ffi.null?(dst)
  rt_w = u_hcmd.read_u32_at(rt_res, Mem.offset_of[Umd11Resource, :width]())
  rt_h = u_hcmd.read_u32_at(rt_res, Mem.offset_of[Umd11Resource, :height]())
  rt_rp = u_hcmd.read_u32_at(rt_res, Mem.offset_of[Umd11Resource, :row_pitch]())
  rt_fmt = u_hcmd.read_u32_at(rt_res, Mem.offset_of[Umd11Resource, :dxgi_format]())
  return if rt_w == 0_u32 || rt_h == 0_u32 || rt_rp < rt_w * 4_u32

  vb0 = u_hcmd.read_vtable_slot(Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_handles]()), 0_u32)
  return if Ffi.null?(vb0)
  vb_stride = u_hcmd.read_u32_at(Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_strides]()), 0_u64)
  vb_off = u_hcmd.read_u32_at(Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_offsets]()), 0_u64)
  eff_stride = if vb_stride >= 8_u32 then vb_stride else 16_u32 end
  vb_map = u_hcmd.read_ptr_at(vb0, Mem.offset_of[Umd11Resource, :last_mapped_ptr]())
  vb_ptr = if !Ffi.null?(vb_map) then vb_map else u_hcmd.read_ptr_at(vb0, Mem.offset_of[Umd11Resource, :backing_cpu_ptr]()) end
  return if Ffi.null?(vb_ptr)
  vb_sz = u_hcmd.read_u64_at(vb0, Mem.offset_of[Umd11Resource, :allocation_size]())

  # Recover D3D11 viewport from stored Vulkan Y-flipped viewport (or default to RT bounds)
  vp_cnt = u_hcmd.read_u32_at(cp, Mem.offset_of[Umd11ContextState, :viewport_count]())
  mut vp_x: Float32 = 0.0_f32
  mut vp_y: Float32 = 0.0_f32
  mut vp_w: Float32 = rt_w.to_f32
  mut vp_h: Float32 = rt_h.to_f32
  if vp_cnt > 0_u32
    vp0 = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :viewports]())
    vx = u_hcmd.read_f32_at(vp0, 0_u64)
    vy_vk = u_hcmd.read_f32_at(vp0, 4_u64)
    vw = u_hcmd.read_f32_at(vp0, 8_u64)
    vh_vk = u_hcmd.read_f32_at(vp0, 12_u64)
    if vw > 0.0_f32 && vh_vk < 0.0_f32
      vp_x = vx
      vp_y = vy_vk + vh_vk
      vp_w = vw
      vp_h = -vh_vk
    end
  end

  # Extract bound PS constant color (or opaque white fallback)
  ps_p = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :ps]())
  ps_h = u_hcmd.read_ptr_at(ps_p, Mem.offset_of[StageBindings, :shader]())
  mut col_rgba: UInt32 = 0xFFFF_FFFF_u32
  if !Ffi.null?(ps_h) && u_hcmd.read_u32_at(ps_h, Mem.offset_of[Umd11Shader, :has_const_color]()) != 0_u32
    raw_c = u_hcmd.read_u32_at(ps_h, Mem.offset_of[Umd11Shader, :const_rgba]())
    if rt_fmt == u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM || rt_fmt == u_fmts.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || rt_fmt == u_fmts.DXGI_FORMAT_B8G8R8X8_UNORM
      r8 = raw_c & 0xFF_u32
      g8 = (raw_c >> 8_u32) & 0xFF_u32
      b8 = (raw_c >> 16_u32) & 0xFF_u32
      a8 = (raw_c >> 24_u32) & 0xFF_u32
      col_rgba = b8 | (g8 << 8_u32) | (r8 << 16_u32) | (a8 << 24_u32)
    else
      col_rgba = raw_c
    end
  end

  mut tri: UInt32 = 0_u32
  while tri + 2_u32 < vertex_count
    i0 = start_vertex + tri
    i1 = i0 + 1_u32
    i2 = i0 + 2_u32
    off0 = vb_off.to_u64 + i0.to_u64 * eff_stride.to_u64
    off1 = vb_off.to_u64 + i1.to_u64 * eff_stride.to_u64
    off2 = vb_off.to_u64 + i2.to_u64 * eff_stride.to_u64
    break if off2 + 8_u64 > vb_sz

    mut x0 = u_hcmd.read_f32_at(vb_ptr, off0)
    mut y0 = u_hcmd.read_f32_at(vb_ptr, off0 + 4_u64)
    mut x1 = u_hcmd.read_f32_at(vb_ptr, off1)
    mut y1 = u_hcmd.read_f32_at(vb_ptr, off1 + 4_u64)
    mut x2 = u_hcmd.read_f32_at(vb_ptr, off2)
    mut y2 = u_hcmd.read_f32_at(vb_ptr, off2 + 4_u64)
    if eff_stride >= 16_u32 && off2 + 16_u64 <= vb_sz
      w0 = u_hcmd.read_f32_at(vb_ptr, off0 + 12_u64)
      w1 = u_hcmd.read_f32_at(vb_ptr, off1 + 12_u64)
      w2 = u_hcmd.read_f32_at(vb_ptr, off2 + 12_u64)
      if w0 != 0.0_f32 then x0 = x0 / w0; y0 = y0 / w0 end
      if w1 != 0.0_f32 then x1 = x1 / w1; y1 = y1 / w1 end
      if w2 != 0.0_f32 then x2 = x2 / w2; y2 = y2 / w2 end
    end

    sx0 = vp_x + (x0 + 1.0_f32) * 0.5_f32 * vp_w
    sy0 = vp_y + (1.0_f32 - y0) * 0.5_f32 * vp_h
    sx1 = vp_x + (x1 + 1.0_f32) * 0.5_f32 * vp_w
    sy1 = vp_y + (1.0_f32 - y1) * 0.5_f32 * vp_h
    sx2 = vp_x + (x2 + 1.0_f32) * 0.5_f32 * vp_w
    sy2 = vp_y + (1.0_f32 - y2) * 0.5_f32 * vp_h

    mut min_xf = if sx0 < sx1 then sx0 else sx1 end
    if sx2 < min_xf then min_xf = sx2 end
    mut max_xf = if sx0 > sx1 then sx0 else sx1 end
    if sx2 > max_xf then max_xf = sx2 end
    mut min_yf = if sy0 < sy1 then sy0 else sy1 end
    if sy2 < min_yf then min_yf = sy2 end
    mut max_yf = if sy0 > sy1 then sy0 else sy1 end
    if sy2 > max_yf then max_yf = sy2 end

    rt_wf = rt_w.to_f32
    rt_hf = rt_h.to_f32
    if max_xf >= 0.0_f32 && max_yf >= 0.0_f32 && min_xf < rt_wf && min_yf < rt_hf
      x_lo = if min_xf <= 0.0_f32 then 0_u32 elsif min_xf >= rt_wf then rt_w - 1_u32 else min_xf.to_i32.to_u32 end
      x_hi = if max_xf <= 0.0_f32 then 0_u32 elsif max_xf >= rt_wf then rt_w - 1_u32 else max_xf.to_i32.to_u32 end
      y_lo = if min_yf <= 0.0_f32 then 0_u32 elsif min_yf >= rt_hf then rt_h - 1_u32 else min_yf.to_i32.to_u32 end
      y_hi = if max_yf <= 0.0_f32 then 0_u32 elsif max_yf >= rt_hf then rt_h - 1_u32 else max_yf.to_i32.to_u32 end

      mut py = y_lo
      while py <= y_hi
        cy = py.to_f32 + 0.5_f32
        row_base = Ffi.ptr_add(dst, py.to_u64 * rt_rp.to_u64)
        mut px = x_lo
        while px <= x_hi
          cx = px.to_f32 + 0.5_f32
          e0 = (sx1 - sx0) * (cy - sy0) - (sy1 - sy0) * (cx - sx0)
          e1 = (sx2 - sx1) * (cy - sy1) - (sy2 - sy1) * (cx - sx1)
          e2 = (sx0 - sx2) * (cy - sy2) - (sy0 - sy2) * (cx - sx2)
          if (e0 >= 0.0_f32 && e1 >= 0.0_f32 && e2 >= 0.0_f32) || (e0 <= 0.0_f32 && e1 <= 0.0_f32 && e2 <= 0.0_f32)
            u_hcmd.write_u32_at!(row_base, px.to_u64 * 4_u64, col_rgba)
          end
          px += 1_u32
        end
        py += 1_u32
      end
    end
    tri += 3_u32
  end
end

pub trusted def device_push_wire_packet!(
  dev_ptr: RawPtr,
  opcode: UInt16,
  payload_ptr: RawPtr,
  payload_len: UInt64
) -> Int32
  return cc_tr.SHM_TR_ERR_INVALID if Ffi.null?(dev_ptr) || !u_hcmd.umd_opcode_allowed?(opcode)
  return cc_tr.SHM_TR_OK if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) == 0_u32
  tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
  shm_base = u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base]())
  shm_len = u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_len]())
  q_id = u_hcmd.read_u32_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :queue_id]())
  match cc_tr.WinShmTransport.from_mapped_shm(shm_base, shm_len, q_id)
    when Some(tr0)
      mut tr = tr0
      u_hcmd.mem_copy!(Mem.addr_of(tr), tr_ptr, Mem.size_of[cc_tr.WinShmTransport]())
      seq = tr.alloc_seq_id!
      ctx_id = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :context_id]()).to_u64
      rc = tr.cmd_ring_try_push!(opcode, 0_u16, seq, ctx_id, payload_ptr, payload_len)
      u_hcmd.mem_copy!(tr_ptr, Mem.addr_of(tr), Mem.size_of[cc_tr.WinShmTransport]())
      if rc == cc_tr.SHM_TR_OK
        cnt_off = Mem.offset_of[Umd11Device, :shm_packets_pushed]()
        u_hcmd.write_u32_at!(dev_ptr, cnt_off, u_hcmd.read_u32_at(dev_ptr, cnt_off) + 1_u32)
      end
      rc
    when None
      cc_tr.SHM_TR_ERR_INVALID
  end
end

pub trusted def device_flush_timeline_and_token!(
  dev_ptr: RawPtr,
  token_op: UInt32,
  token_flags: UInt32,
  global_surf_id: UInt64,
  is_present: Bool
)
  return if Ffi.null?(dev_ptr)
  # If attached to live KMD BAR4 SHM and HCMD batch has commands, push to lock-free SPSC CmdRing!
  if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) != 0_u32
    bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
    mut batch = u_hcmd.InlineHcmdBatch.create(false)
    u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
    if batch.byte_len > u_hcmd.HCMD_HEADER_SIZE
      batch.write_header!
      _ = device_push_wire_packet!(dev_ptr, cc_vk.OP_VK_QUEUE_SUBMIT2, Mem.addr_of(batch.buf), batch.byte_len.to_u64)
    end
  end
  t_off = Mem.offset_of[Umd11Device, :timeline_value]()
  tv = u_hcmd.read_u64_at(dev_ptr, t_off) + 1_u64
  u_hcmd.write_u64_at!(dev_ptr, t_off, tv)
  if is_present
    p_off = Mem.offset_of[Umd11Device, :present_count]()
    u_hcmd.write_u64_at!(dev_ptr, p_off, u_hcmd.read_u64_at(dev_ptr, p_off) + 1_u64)
  else
    f_off = Mem.offset_of[Umd11Device, :flush_count]()
    u_hcmd.write_u64_at!(dev_ptr, f_off, u_hcmd.read_u64_at(dev_ptr, f_off) + 1_u64)
  end
  sem_id = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :host_timeline_sem_id]())
  slot = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :sync_slot]())
  ctx_id = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :context_id]())
  mut tok = u_hcmd.build_dma_sync_token(token_op, token_flags, sem_id, tv, global_surf_id, slot, ctx_id)
  u_hcmd.mem_copy!(
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :last_dma_token]()),
    Mem.addr_of(tok),
    Mem.size_of[u_ddi.HeliosDmaPrivateData]()
  )
  # Seal & reclaim completed epochs in lock-free dynamic staging ring
  rptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]())
  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Mem.addr_of(dr), rptr, Mem.size_of[u_ring.DynamicStagingRing]())
  _ = dr.seal_epoch!(tv)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :completed_fence](), tv)
  _ = dr.reclaim_completed!(tv)
  u_hcmd.mem_copy!(rptr, Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())
  device_reset_hcmd_batch!(dev_ptr)
end
