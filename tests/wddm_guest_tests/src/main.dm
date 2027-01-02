# WDDM Guest Tests — Host Verification & ABI Entrypoint (`no_alloc`)
# Owns:    Cross-module composition proofs & ABI layout invariant check for `dm check`/`dm verify`.
# Flow:    Verified on Linux host via `dm verify --all-modules --audit-specs --check-lock specs.lock`.
# Failure: Returns non-zero exit code if any validation contract or ABI invariant fails.

module WddmGuestTestsMain
no_alloc

import validation as val
import win_dxgi_d3d_abi as wabi

# Cross-module proof: every chaos resize iteration produces valid non-zero surface dimensions.
pub verified total def chaos_resize_dimensions_valid?(iter: UInt32) -> res: Bool
  ensures res

  w = val.chaos_resize_dim_w(iter)
  h = val.chaos_resize_dim_h(iter)
  w >= 640_u32 && w <= 2560_u32 && h >= 480_u32 && h <= 1440_u32
end

# Cross-module proof: Helios hardware adapter passes D3D11 + D3D12 + Escape contracts while WARP fails.
pub verified total def helios_vs_warp_separation_holds? -> res: Bool
  ensures res

  val.is_helios_hardware_adapter?(val.HELIOS_VENDOR_ID) &&
    !val.is_helios_hardware_adapter?(val.MS_BASIC_RENDER_VENDOR_ID) &&
    val.d3d11_feature_level_ok?(val.D3D_FEATURE_LEVEL_11_0) &&
    val.d3d12_caps_ok?(val.D3D_FEATURE_LEVEL_12_0, 2_u32, 2_u32) &&
    val.pfd_hardware_accelerated?(0x0000_0025_u32) &&
    !val.pfd_hardware_accelerated?(val.PFD_GENERIC_FORMAT) &&
    val.rgba_pixel_matches?(val.D3D11_CLEAR_RGBA, val.D3D11_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    val.rgba_pixel_matches?(val.OGL_CLEAR_RGBA, val.OGL_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    val.rgba_pixel_matches?(val.D3D12_CLEAR_RGBA, val.D3D12_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    val.gradient_samples_valid?(0xFF0E_0EE2_u32, 0xFF19_CD19_u32, 0xFFCC_1A19_u32, 0xFF55_5554_u32) &&
    !val.gradient_samples_valid?(0xFF00_FF00_u32, 0xFF00_FF00_u32, 0xFF00_FF00_u32, 0xFF00_FF00_u32) &&
    val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, 0_i32, 67108864_u64, 4_u32)
end

def main -> Int32
  ok = wabi.verify_win_abi_layouts() &&
    helios_vs_warp_separation_holds?() &&
    chaos_resize_dimensions_valid?(0_u32) &&
    chaos_resize_dimensions_valid?(1_u32) &&
    val.gl_renderer_is_hardware?(72_u8, 101_u8, 108_u8, 105_u8, 6_u32) &&
    val.json_buf_remaining(10_u64, val.JSON_BUF_CAP) == 502_u64
  # Touch GUID builders so zero pub defs are dead
  _g0 = wabi.iid_idxgi_factory1()
  _g1 = wabi.iid_idxgi_device()
  _g2 = wabi.iid_id3d11_texture2d()
  _g3 = wabi.iid_id3d12_device()
  _g4 = wabi.iid_id3d12_command_queue()
  _g5 = wabi.iid_id3d12_command_allocator()
  _g6 = wabi.iid_id3d12_graphics_command_list()
  _g7 = wabi.iid_id3d12_descriptor_heap()
  _g8 = wabi.iid_id3d12_fence()
  _g9 = wabi.iid_id3d12_resource()
  _g10 = wabi.iid_id3d12_root_signature()
  _g11 = wabi.iid_id3d12_pipeline_state()
  _g12 = wabi.iid_idxgi_surface()
  _g13 = wabi.iid_id2d1_factory()
  _g14 = wabi.iid_idwrite_factory()
  ok2 = ok &&
    val.conformance_surface_matches?(250_u32, 250_u32, 50_u32, 0_u32, 8_u32) &&
    !val.conformance_surface_matches?(0_u32, 250_u32, 50_u32, 0_u32, 8_u32)
  if ok2 then 0_i32 else 1_i32 end
end
