# WDDM Guest Tests — Exact Win32, DXGI, D3D11, D3D12 & D3DKMT C-ABI Structs (`no_alloc`)
# Owns:    #[repr(C)] structs, COM IID GUIDs, vtable slot indices, and cross-arch layout verifier.
# Flow:    Used by test_d3d11, test_ogl, test_d3d12, test_wddm_chaos on BOTH Win64 x64 & Win32 x86.
# Failure: `verify_win_abi_layouts` folds to `true` in LLVM IR on x64 & x86; catches any drift.

module WddmGuestWinAbi
no_alloc

# ============================================================================
# 1. Exact COM GUIDs (Verified Against MinGW dxgi.h / d3d11.h / d3d12.h)
# ============================================================================

#[repr(C)]
pub struct WinGuid
  data1: UInt32
  data2: UInt16
  data3: UInt16
  d4_0: UInt8
  d4_1: UInt8
  d4_2: UInt8
  d4_3: UInt8
  d4_4: UInt8
  d4_5: UInt8
  d4_6: UInt8
  d4_7: UInt8
end

pub def guid_new(
  d1: UInt32, d2: UInt16, d3: UInt16,
  b0: UInt8, b1: UInt8, b2: UInt8, b3: UInt8,
  b4: UInt8, b5: UInt8, b6: UInt8, b7: UInt8
) -> WinGuid
  WinGuid.new(
    data1: d1, data2: d2, data3: d3,
    d4_0: b0, d4_1: b1, d4_2: b2, d4_3: b3,
    d4_4: b4, d4_5: b5, d4_6: b6, d4_7: b7
  )
end

pub def iid_idxgi_factory1 -> WinGuid
  guid_new(0x770A_AE78_u32, 0xF26F_u16, 0x4DBA_u16, 0xA8_u8, 0x29_u8, 0x25_u8, 0x3C_u8, 0x83_u8, 0xD1_u8, 0xB3_u8, 0x87_u8)
end

pub def iid_idxgi_device -> WinGuid
  guid_new(0x54EC_77FA_u32, 0x1377_u16, 0x44E6_u16, 0x8C_u8, 0x32_u8, 0x88_u8, 0xFD_u8, 0x5F_u8, 0x44_u8, 0xC8_u8, 0x4C_u8)
end

pub def iid_id3d11_texture2d -> WinGuid
  guid_new(0x6F15_AAF2_u32, 0xD208_u16, 0x4E89_u16, 0x9A_u8, 0xB4_u8, 0x48_u8, 0x95_u8, 0x35_u8, 0xD3_u8, 0x4F_u8, 0x9C_u8)
end

pub def iid_id3d12_device -> WinGuid
  guid_new(0x1898_19F1_u32, 0x1DB6_u16, 0x4B57_u16, 0xBE_u8, 0x54_u8, 0x18_u8, 0x21_u8, 0x33_u8, 0x9B_u8, 0x85_u8, 0xF7_u8)
end

pub def iid_id3d12_command_queue -> WinGuid
  guid_new(0x0EC8_70A6_u32, 0x5D7E_u16, 0x4C22_u16, 0x8C_u8, 0xFC_u8, 0x5B_u8, 0xAA_u8, 0xE0_u8, 0x76_u8, 0x16_u8, 0xED_u8)
end

pub def iid_id3d12_command_allocator -> WinGuid
  guid_new(0x6102_DEE4_u32, 0xAF59_u16, 0x4B09_u16, 0xB9_u8, 0x99_u8, 0xB4_u8, 0x4D_u8, 0x73_u8, 0xF0_u8, 0x9B_u8, 0x24_u8)
end

pub def iid_id3d12_graphics_command_list -> WinGuid
  guid_new(0x5B16_0D0F_u32, 0xAC1B_u16, 0x4185_u16, 0x8B_u8, 0xA8_u8, 0xB3_u8, 0xAE_u8, 0x42_u8, 0xA5_u8, 0xA4_u8, 0x55_u8)
end

pub def iid_id3d12_descriptor_heap -> WinGuid
  guid_new(0x8EFB_471D_u32, 0x616C_u16, 0x4F49_u16, 0x90_u8, 0xF7_u8, 0x12_u8, 0x7B_u8, 0xB7_u8, 0x63_u8, 0xFA_u8, 0x51_u8)
end

pub def iid_id3d12_fence -> WinGuid
  guid_new(0x0A75_3DCF_u32, 0xC4D8_u16, 0x4B91_u16, 0xAD_u8, 0xF6_u8, 0xBE_u8, 0x5A_u8, 0x60_u8, 0xD9_u8, 0x5A_u8, 0x76_u8)
end

pub def iid_id3d12_resource -> WinGuid
  guid_new(0x6964_42BE_u32, 0xA72E_u16, 0x4059_u16, 0xBC_u8, 0x79_u8, 0x5B_u8, 0x5C_u8, 0x98_u8, 0x04_u8, 0x0F_u8, 0xAD_u8)
end

pub def iid_id3d12_root_signature -> WinGuid
  guid_new(0xC54A_6B66_u32, 0x72DF_u16, 0x4EE8_u16, 0x8B_u8, 0xE5_u8, 0xA9_u8, 0x46_u8, 0xA1_u8, 0x42_u8, 0x92_u8, 0x14_u8)
end

pub def iid_id3d12_pipeline_state -> WinGuid
  guid_new(0x765A_30F3_u32, 0xF624_u16, 0x4C6F_u16, 0xA8_u8, 0x28_u8, 0xAC_u8, 0xE9_u8, 0x48_u8, 0x62_u8, 0x24_u8, 0x45_u8)
end

pub def iid_idxgi_surface -> WinGuid
  guid_new(0xCAFC_B56C_u32, 0x6AC3_u16, 0x4889_u16, 0xBF_u8, 0x47_u8, 0x9E_u8, 0x23_u8, 0xBB_u8, 0xD2_u8, 0x60_u8, 0xEC_u8)
end

pub def iid_id2d1_factory -> WinGuid
  guid_new(0x0615_2247_u32, 0x6F50_u16, 0x465A_u16, 0x92_u8, 0x45_u8, 0x11_u8, 0x8B_u8, 0xFD_u8, 0x3B_u8, 0x60_u8, 0x07_u8)
end

pub def iid_id2d1_factory1 -> WinGuid
  guid_new(0xBB12_D362_u32, 0xDAEE_u16, 0x4B9A_u16, 0xAA_u8, 0x1D_u8, 0x14_u8, 0xBA_u8, 0x40_u8, 0x1C_u8, 0xFA_u8, 0x1F_u8)
end

pub def iid_idwrite_factory -> WinGuid
  guid_new(0xB859_EE5A_u32, 0xD838_u16, 0x4B5B_u16, 0xA2_u8, 0xE8_u8, 0x1A_u8, 0xDC_u8, 0x7D_u8, 0x93_u8, 0xDB_u8, 0x48_u8)
end

# ============================================================================
# 2. Win32 Window, PixelFormat & Process Structs
# ============================================================================

# WNDCLASSEXA: 80B on x64, 48B on x86
#[repr(C)]
pub struct WinWndClassExA
  cb_size: UInt32
  style: UInt32
  lpfn_wnd_proc: RawPtr
  cb_cls_extra: Int32
  cb_wnd_extra: Int32
  h_instance: RawPtr
  h_icon: RawPtr
  h_cursor: RawPtr
  hbr_background: RawPtr
  lpsz_menu_name: RawPtr
  lpsz_class_name: RawPtr
  h_icon_sm: RawPtr
end

# PIXELFORMATDESCRIPTOR: 40B on BOTH x64 & x86
#[repr(C)]
pub struct WinPixelFormatDescriptor
  n_size: UInt16
  n_version: UInt16
  dw_flags: UInt32
  i_pixel_type: UInt8
  c_color_bits: UInt8
  c_red_bits: UInt8
  c_red_shift: UInt8
  c_green_bits: UInt8
  c_green_shift: UInt8
  c_blue_bits: UInt8
  c_blue_shift: UInt8
  c_alpha_bits: UInt8
  c_alpha_shift: UInt8
  c_accum_bits: UInt8
  c_accum_red_bits: UInt8
  c_accum_green_bits: UInt8
  c_accum_blue_bits: UInt8
  c_accum_alpha_bits: UInt8
  c_depth_bits: UInt8
  c_stencil_bits: UInt8
  c_aux_buffers: UInt8
  i_layer_type: UInt8
  b_reserved: UInt8
  dw_layer_mask: UInt32
  dw_visible_mask: UInt32
  dw_damage_mask: UInt32
end

# STARTUPINFOA: 104B on x64, 68B on x86
#[repr(C)]
pub struct WinStartupInfoA
  cb: UInt32
  lp_reserved: RawPtr
  lp_desktop: RawPtr
  lp_title: RawPtr
  dw_x: UInt32
  dw_y: UInt32
  dw_x_size: UInt32
  dw_y_size: UInt32
  dw_x_count_chars: UInt32
  dw_y_count_chars: UInt32
  dw_fill_attribute: UInt32
  dw_flags: UInt32
  w_show_window: UInt16
  cb_reserved2: UInt16
  lp_reserved2: RawPtr
  h_std_input: RawPtr
  h_std_output: RawPtr
  h_std_error: RawPtr
end

# PROCESS_INFORMATION: 24B on x64, 16B on x86
#[repr(C)]
pub struct WinProcessInformation
  h_process: RawPtr
  h_thread: RawPtr
  dw_process_id: UInt32
  dw_thread_id: UInt32
end

# ============================================================================
# 3. DXGI & D3D11 Structs
# ============================================================================

#[repr(C)]
pub struct WinLuid
  low_part: UInt32
  high_part: Int32
end

# DXGI_ADAPTER_DESC: 304B on x64, 292B on x86
#[repr(C)]
pub struct DxgiAdapterDesc
  description: FixedArray[UInt16, 128]  # 0x00..0xFF (256B)
  vendor_id: UInt32                     # 0x100
  device_id: UInt32                     # 0x104
  sub_sys_id: UInt32                    # 0x108
  revision: UInt32                      # 0x10C
  dedicated_video_memory: RawPtr        # 0x110 (SIZE_T: 8B x64 / 4B x86)
  dedicated_system_memory: RawPtr
  shared_system_memory: RawPtr
  adapter_luid: WinLuid                 # 0x128 x64 / 0x11C x86
end

# DXGI_ADAPTER_DESC1: 312B on x64, 296B on x86
#[repr(C)]
pub struct DxgiAdapterDesc1
  description: FixedArray[UInt16, 128]  # 0x00..0xFF (256B)
  vendor_id: UInt32                     # 0x100
  device_id: UInt32                     # 0x104
  sub_sys_id: UInt32                    # 0x108
  revision: UInt32                      # 0x10C
  dedicated_video_memory: RawPtr        # 0x110 (SIZE_T)
  dedicated_system_memory: RawPtr
  shared_system_memory: RawPtr
  adapter_luid: WinLuid                 # 0x128 x64 / 0x11C x86
  flags: UInt32                         # 0x130 x64 / 0x124 x86
end

#[repr(C)]
pub struct DxgiRational
  numerator: UInt32
  denominator: UInt32
end

#[repr(C)]
pub struct DxgiModeDesc
  width: UInt32
  height: UInt32
  refresh_rate: DxgiRational
  format: UInt32
  scanline_ordering: UInt32
  scaling: UInt32
end

#[repr(C)]
pub struct DxgiSampleDesc
  count: UInt32
  quality: UInt32
end

# DXGI_SWAP_CHAIN_DESC: 72B on x64, 60B on x86
#[repr(C)]
pub struct DxgiSwapChainDesc
  buffer_desc: DxgiModeDesc     # 28B
  sample_desc: DxgiSampleDesc   # 8B (off 28)
  buffer_usage: UInt32          # off 36
  buffer_count: UInt32          # off 40
  output_window: RawPtr         # off 48 x64 / 44 x86
  windowed: Int32               # off 56 x64 / 48 x86
  swap_effect: UInt32           # off 60 x64 / 52 x86
  flags: UInt32                 # off 64 x64 / 56 x86
end

# D3D11_TEXTURE2D_DESC: 44B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11Texture2dDesc
  width: UInt32
  height: UInt32
  mip_levels: UInt32
  array_size: UInt32
  format: UInt32
  sample_desc: DxgiSampleDesc
  usage: UInt32
  bind_flags: UInt32
  cpu_access_flags: UInt32
  misc_flags: UInt32
end

# D3D11_BUFFER_DESC: 24B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11BufferDesc
  byte_width: UInt32
  usage: UInt32
  bind_flags: UInt32
  cpu_access_flags: UInt32
  misc_flags: UInt32
  structure_byte_stride: UInt32
end

# D3D11_MAPPED_SUBRESOURCE: 16B on x64, 12B on x86
#[repr(C)]
pub struct D3d11MappedSubresource
  p_data: RawPtr
  row_pitch: UInt32
  depth_pitch: UInt32
end

# D3D11_INPUT_ELEMENT_DESC: 32B on x64, 28B on x86
#[repr(C)]
pub struct D3d11InputElementDesc
  semantic_name: RawPtr
  semantic_index: UInt32
  format: UInt32
  input_slot: UInt32
  aligned_byte_offset: UInt32
  input_slot_class: UInt32
  instance_data_step_rate: UInt32
end

# D3D11_VIEWPORT: 24B on BOTH x64 & x86 (stored as IEEE754 Float32)
#[repr(C)]
pub struct D3d11Viewport
  top_left_x: Float32
  top_left_y: Float32
  width: Float32
  height: Float32
  min_depth: Float32
  max_depth: Float32
end

# D3D11_SHADER_RESOURCE_VIEW_DESC: 24B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11SrvDesc
  format: UInt32
  view_dimension: UInt32
  u0: UInt32
  u1: UInt32
  u2: UInt32
  u3: UInt32
end

# D3D11_SAMPLER_DESC: 52B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11SamplerDesc
  filter: UInt32
  addr_u: UInt32
  addr_v: UInt32
  addr_w: UInt32
  mip_lod_bias: Float32
  max_anisotropy: UInt32
  comparison_func: UInt32
  border_r: Float32
  border_g: Float32
  border_b: Float32
  border_a: Float32
  min_lod: Float32
  max_lod: Float32
end

# D3D11_DEPTH_STENCILOP_DESC: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11DepthStencilOpDesc
  fail_op: UInt32
  depth_fail_op: UInt32
  pass_op: UInt32
  func: UInt32
end

# D3D11_DEPTH_STENCIL_DESC: 52B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11DepthStencilDesc
  depth_enable: Int32
  depth_write_mask: UInt32
  depth_func: UInt32
  stencil_enable: Int32
  stencil_read_mask: UInt8
  stencil_write_mask: UInt8
  _p0: UInt8
  _p1: UInt8
  front_face: D3d11DepthStencilOpDesc
  back_face: D3d11DepthStencilOpDesc
end

# D3D11_RASTERIZER_DESC: 40B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11RasterizerDesc
  fill_mode: UInt32
  cull_mode: UInt32
  front_ccw: Int32
  depth_bias: Int32
  depth_bias_clamp: Float32
  slope_scaled_depth_bias: Float32
  depth_clip_enable: Int32
  scissor_enable: Int32
  multisample_enable: Int32
  antialiased_line_enable: Int32
end

# D3D11_RECT (RECT): 16B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11Rect
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

# D2D1_GRADIENT_STOP: 20B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1GradientStop
  position: Float32
  r: Float32
  g: Float32
  b: Float32
  a: Float32
end

# D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1LinearGradientBrushProps
  start_x: Float32
  start_y: Float32
  end_x: Float32
  end_y: Float32
end

# D2D1_ROUNDED_RECT: 24B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1RoundedRect
  left: Float32
  top: Float32
  right: Float32
  bottom: Float32
  rx: Float32
  ry: Float32
end

# D3D11_RENDER_TARGET_BLEND_DESC: 32B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11RtBlendDesc
  blend_enable: Int32
  src_blend: UInt32
  dest_blend: UInt32
  blend_op: UInt32
  src_blend_alpha: UInt32
  dest_blend_alpha: UInt32
  blend_op_alpha: UInt32
  render_target_write_mask: UInt8
  _p0: UInt8
  _p1: UInt8
  _p2: UInt8
end

# D3D11_BLEND_DESC: 264B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11BlendDesc
  alpha_to_coverage_enable: Int32
  independent_blend_enable: Int32
  render_target: FixedArray[D3d11RtBlendDesc, 8]
end

# D2D1_RENDER_TARGET_PROPERTIES: 28B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1RenderTargetProps
  rt_type: UInt32
  dxgi_format: UInt32
  alpha_mode: UInt32
  dpi_x: Float32
  dpi_y: Float32
  usage: UInt32
  min_level: UInt32
end

# D2D1_BITMAP_PROPERTIES: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1BitmapProps
  dxgi_format: UInt32
  alpha_mode: UInt32
  dpi_x: Float32
  dpi_y: Float32
end

# D2D1_BITMAP_PROPERTIES1: 32B on x64, 24B on x86
#[repr(C)]
pub struct D2d1BitmapProps1
  dxgi_format: UInt32
  alpha_mode: UInt32
  dpi_x: Float32
  dpi_y: Float32
  bitmap_options: UInt32
  color_context: RawPtr
end

# D3D11_BOX: 24B on BOTH x64 & x86
#[repr(C)]
pub struct D3d11Box
  left: UInt32
  top: UInt32
  front: UInt32
  right: UInt32
  bottom: UInt32
  back: UInt32
end

# D2D1_COLOR_F / D2D1_RECT_F / D2D1_ELLIPSE: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D2d1Vec4F
  a: Float32
  b: Float32
  c: Float32
  d: Float32
end

# ============================================================================
# 4. D3D12 Structs
# ============================================================================

# D3D12_COMMAND_QUEUE_DESC: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D3d12CommandQueueDesc
  cmd_type: UInt32
  priority: Int32
  flags: UInt32
  node_mask: UInt32
end

# D3D12_FEATURE_DATA_D3D12_OPTIONS: 60B on BOTH x64 & x86
# ResourceBindingTier at offset 16 (u32 slot 4), ResourceHeapTier at offset 56 (u32 slot 14)
#[repr(C)]
pub struct D3d12FeatureDataOptions
  words: FixedArray[UInt32, 15]
end

# D3D12_HEAP_PROPERTIES: 20B on BOTH x64 & x86
#[repr(C)]
pub struct D3d12HeapProperties
  heap_type: UInt32
  cpu_page_property: UInt32
  memory_pool_preference: UInt32
  creation_node_mask: UInt32
  visible_node_mask: UInt32
end

# D3D12_RESOURCE_DESC: 56B on BOTH x64 & x86
#[repr(C)]
pub struct D3d12ResourceDesc
  dimension: UInt32           # 0
  alignment: UInt64           # 8
  width: UInt64               # 16
  height: UInt32              # 24
  depth_or_array_size: UInt16 # 28
  mip_levels: UInt16          # 30
  format: UInt32              # 32
  sample_desc: DxgiSampleDesc # 36
  layout: UInt32              # 44
  flags: UInt32               # 48
end

# D3D12_RESOURCE_BARRIER (Transition): 32B on x64, 24B on x86
#[repr(C)]
pub struct D3d12ResourceTransitionBarrier
  barrier_type: UInt32  # 0 (0 = TRANSITION)
  flags: UInt32         # 4
  p_resource: RawPtr    # 8
  subresource: UInt32   # 16 x64 / 12 x86
  state_before: UInt32  # 20 x64 / 16 x86
  state_after: UInt32   # 24 x64 / 20 x86
end

# D3D12_DESCRIPTOR_HEAP_DESC: 16B on BOTH x64 & x86
#[repr(C)]
pub struct D3d12DescriptorHeapDesc
  heap_type: UInt32
  num_descriptors: UInt32
  flags: UInt32
  node_mask: UInt32
end

# D3D12_TEXTURE_COPY_LOCATION (PlacedFootprint): 48B on x64, 40B on x86
#[repr(C)]
pub struct D3d12TextureCopyLocationPlaced
  p_resource: RawPtr    # 0
  loc_type: UInt32      # 8 x64 / 4 x86 (1 = PLACED_FOOTPRINT)
  offset: UInt64        # 16 x64 / 8 x86
  format: UInt32        # 24 x64 / 16 x86
  width: UInt32         # 28 x64 / 20 x86
  height: UInt32        # 32 x64 / 24 x86
  depth: UInt32         # 36 x64 / 28 x86
  row_pitch: UInt32     # 40 x64 / 32 x86
end

# Note: D3D12_TEXTURE_COPY_LOCATION (SubresourceIndex) puts subresource_index at the EXACT same
# offset as `offset` above (16 on x64, 8 on x86), so `D3d12TextureCopyLocationPlaced` with
# `loc_type = 0_u32` and `offset = subresource_index.to_u64` is bit-identical on x64 (48B) & x86 (40B).

# D3D12_RANGE: 16B on x64, 8B on x86
#[repr(C)]
pub struct D3d12Range
  begin_ptr: RawPtr
  end_ptr: RawPtr
end

# RECT / D3D12_RECT: 16B on BOTH x64 & x86
#[repr(C)]
pub struct WinRect
  left: Int32
  top: Int32
  right: Int32
  bottom: Int32
end

# D3D12_ROOT_SIGNATURE_DESC: 40B on x64, 20B on x86
#[repr(C)]
pub struct D3d12RootSignatureDesc
  num_parameters: UInt32
  p_parameters: RawPtr
  num_static_samplers: UInt32
  p_static_samplers: RawPtr
  flags: UInt32
end

# ============================================================================
# 5. WDK D3DKMT & Helios KMD Escape Structs (Matches helios-client-core/wddm_abi.dm)
# ============================================================================

# D3DKMT_OPENADAPTERFROMLUID: 12B on BOTH x64 & x86
#[repr(C)]
pub struct D3dKmtOpenAdapterFromLuid
  adapter_luid: WinLuid
  h_adapter: UInt32
end

# D3DKMT_CLOSEADAPTER: 4B on BOTH x64 & x86
#[repr(C)]
pub struct D3dKmtCloseAdapter
  h_adapter: UInt32
end

# D3DKMT_ESCAPE: 32B on x64, 28B on x86
#[repr(C)]
pub struct D3dKmtEscape
  h_adapter: UInt32
  h_device: UInt32
  esc_type: UInt32
  flags: UInt32
  p_private_driver_data: RawPtr
  private_driver_data_size: UInt32
  h_context: UInt32
end

# HeliosKmdEscapeHeader: 24B on BOTH x64 & x86
#[repr(C)]
pub struct HeliosKmdEscapeHeader
  magic: UInt32
  version: UInt32
  opcode: UInt32
  payload_size: UInt32
  status: Int32
  flags: UInt32
end

# HeliosKmdEscapeQueryShmInfo: 64B on BOTH x64 & x86
#[repr(C)]
pub struct HeliosKmdEscapeQueryShmInfo
  header: HeliosKmdEscapeHeader  # 0x00..0x17 (24B)
  total_shm_size: UInt64         # 0x18
  queue_count: UInt32            # 0x20
  kmd_reserved_queues: UInt32    # 0x24
  coherent_heap_offset: UInt64   # 0x28
  coherent_heap_size: UInt64     # 0x30
  host_features: UInt64          # 0x38
end

# ============================================================================
# 6. Compile-Time Ground-Truth ABI Layout Gate (Folds to `true` on x64 & x86)
# ============================================================================

pub def verify_win_abi_layouts -> Bool
  ps = Mem.size_of[RawPtr]()
  common_ok = Mem.size_of[WinGuid]() == 16_u64 &&
    Mem.size_of[WinPixelFormatDescriptor]() == 40_u64 &&
    Mem.size_of[D3d11Texture2dDesc]() == 44_u64 &&
    Mem.size_of[D3d11BufferDesc]() == 24_u64 &&
    Mem.size_of[D3d11Viewport]() == 24_u64 &&
    Mem.size_of[D3d11SrvDesc]() == 24_u64 &&
    Mem.size_of[D3d11SamplerDesc]() == 52_u64 &&
    Mem.size_of[D3d11RtBlendDesc]() == 32_u64 &&
    Mem.size_of[D3d11BlendDesc]() == 264_u64 &&
    Mem.size_of[D2d1RenderTargetProps]() == 28_u64 &&
    Mem.size_of[D2d1BitmapProps]() == 16_u64 &&
    Mem.size_of[D3d11Box]() == 24_u64 &&
    Mem.size_of[D2d1Vec4F]() == 16_u64 &&
    Mem.size_of[D3d12CommandQueueDesc]() == 16_u64 &&
    Mem.size_of[D3d12FeatureDataOptions]() == 60_u64 &&
    Mem.size_of[D3d12HeapProperties]() == 20_u64 &&
    Mem.size_of[D3d12ResourceDesc]() == 56_u64 &&
    Mem.size_of[D3d12DescriptorHeapDesc]() == 16_u64 &&
    Mem.size_of[WinRect]() == 16_u64 &&
    Mem.size_of[D3dKmtOpenAdapterFromLuid]() == 12_u64 &&
    Mem.size_of[D3dKmtCloseAdapter]() == 4_u64 &&
    Mem.size_of[HeliosKmdEscapeHeader]() == 24_u64 &&
    Mem.size_of[HeliosKmdEscapeQueryShmInfo]() == 64_u64
  if ps == 8_u64
    common_ok &&
      Mem.size_of[WinWndClassExA]() == 80_u64 &&
      Mem.size_of[WinStartupInfoA]() == 104_u64 &&
      Mem.size_of[WinProcessInformation]() == 24_u64 &&
      Mem.size_of[DxgiAdapterDesc]() == 304_u64 &&
      Mem.size_of[DxgiAdapterDesc1]() == 312_u64 &&
      Mem.size_of[DxgiSwapChainDesc]() == 72_u64 &&
      Mem.size_of[D3d11MappedSubresource]() == 16_u64 &&
      Mem.size_of[D2d1BitmapProps1]() == 32_u64 &&
      Mem.size_of[D3d11InputElementDesc]() == 32_u64 &&
      Mem.size_of[D3d12ResourceTransitionBarrier]() == 32_u64 &&
      Mem.size_of[D3d12TextureCopyLocationPlaced]() == 48_u64 &&
      Mem.size_of[D3d12Range]() == 16_u64 &&
      Mem.size_of[D3d12RootSignatureDesc]() == 40_u64 &&
      Mem.size_of[D3dKmtEscape]() == 32_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("vendor_id") == 256_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("adapter_luid") == 296_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("flags") == 304_u64 &&
      Mem.offset_of[DxgiSwapChainDesc]("output_window") == 48_u64 &&
      Mem.offset_of[D3d12TextureCopyLocationPlaced]("offset") == 16_u64 &&
      Mem.offset_of[D3d12TextureCopyLocationPlaced]("row_pitch") == 40_u64 &&
      Mem.offset_of[D3d12RootSignatureDesc]("flags") == 32_u64
  else
    common_ok &&
      Mem.size_of[WinWndClassExA]() == 48_u64 &&
      Mem.size_of[WinStartupInfoA]() == 68_u64 &&
      Mem.size_of[WinProcessInformation]() == 16_u64 &&
      Mem.size_of[DxgiAdapterDesc]() == 292_u64 &&
      Mem.size_of[DxgiAdapterDesc1]() == 296_u64 &&
      Mem.size_of[DxgiSwapChainDesc]() == 60_u64 &&
      Mem.size_of[D3d11MappedSubresource]() == 12_u64 &&
      Mem.size_of[D2d1BitmapProps1]() == 24_u64 &&
      Mem.size_of[D3d11InputElementDesc]() == 28_u64 &&
      Mem.size_of[D3d12ResourceTransitionBarrier]() == 24_u64 &&
      Mem.size_of[D3d12TextureCopyLocationPlaced]() == 40_u64 &&
      Mem.size_of[D3d12Range]() == 8_u64 &&
      Mem.size_of[D3d12RootSignatureDesc]() == 20_u64 &&
      Mem.size_of[D3dKmtEscape]() == 28_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("vendor_id") == 256_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("adapter_luid") == 284_u64 &&
      Mem.offset_of[DxgiAdapterDesc1]("flags") == 292_u64 &&
      Mem.offset_of[DxgiSwapChainDesc]("output_window") == 44_u64 &&
      Mem.offset_of[D3d12TextureCopyLocationPlaced]("offset") == 8_u64 &&
      Mem.offset_of[D3d12TextureCopyLocationPlaced]("row_pitch") == 32_u64 &&
      Mem.offset_of[D3d12RootSignatureDesc]("flags") == 16_u64
  end
end
