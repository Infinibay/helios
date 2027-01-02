# WDDM Guest Tests — Host Unit Tests for Validation Predicates, JSON Writer & ABI Layouts
# Owns:    Unit coverage for all pure validation predicates, edge cases, pixel tolerance math,
#          chaos resize schedule (100 iterations), escape validation, JSON escaping, and ABI sizes.
# Flow:    Executed via `DM_ALLOC_DEBUG=1 dm test` in `helios/tests/wddm_guest_tests/`.
# Failure: Any failed assertion returns non-zero from `main` and halts `dm test`.

module WddmGuestTestsSuite

import validation as val
import win_dxgi_d3d_abi as wabi

def test_vendor_and_feature_levels -> Bool
  ok1 = val.is_helios_hardware_adapter?(val.HELIOS_VENDOR_ID) &&
    !val.is_helios_hardware_adapter?(val.MS_BASIC_RENDER_VENDOR_ID) &&
    !val.is_helios_hardware_adapter?(0_u32) &&
    !val.is_helios_hardware_adapter?(0x10DE_u32)
  ok2 = val.d3d11_feature_level_ok?(val.D3D_FEATURE_LEVEL_11_0) &&
    val.d3d11_feature_level_ok?(val.D3D_FEATURE_LEVEL_11_1) &&
    val.d3d11_feature_level_ok?(val.D3D_FEATURE_LEVEL_12_0) &&
    !val.d3d11_feature_level_ok?(0xA100_u32)
  ok3 = val.d3d12_caps_ok?(val.D3D_FEATURE_LEVEL_12_0, 2_u32, 2_u32) &&
    val.d3d12_caps_ok?(0xC100_u32, 3_u32, 2_u32) &&
    !val.d3d12_caps_ok?(val.D3D_FEATURE_LEVEL_11_1, 2_u32, 2_u32) &&
    !val.d3d12_caps_ok?(val.D3D_FEATURE_LEVEL_12_0, 1_u32, 2_u32) &&
    !val.d3d12_caps_ok?(val.D3D_FEATURE_LEVEL_12_0, 2_u32, 1_u32)
  ok1 && ok2 && ok3
end

def test_opengl_pfd_and_renderer -> Bool
  ok_pfd = val.pfd_hardware_accelerated?(0x0000_0025_u32) &&
    !val.pfd_hardware_accelerated?(0x0000_0025_u32 | val.PFD_GENERIC_FORMAT) &&
    !val.pfd_hardware_accelerated?(val.PFD_GENERIC_FORMAT)
  # "Helios" -> H(72) e(101) l(108) i(105); "GDI Generic" -> G(71) D(68) I(73) ' '(32)
  ok_ren = val.gl_renderer_is_hardware?(72_u8, 101_u8, 108_u8, 105_u8, 6_u32) &&
    !val.gl_renderer_is_hardware?(71_u8, 68_u8, 73_u8, 32_u8, 11_u32) &&
    !val.gl_renderer_is_hardware?(0_u8, 0_u8, 0_u8, 0_u8, 0_u32)
  ok_pfd && ok_ren
end

def test_rgba_pixel_tolerance -> Bool
  val.rgba_pixel_matches?(val.D3D11_CLEAR_RGBA, val.D3D11_CLEAR_RGBA, 0_u32) &&
    val.rgba_pixel_matches?(0xFF81_3F21_u32, val.D3D11_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    !val.rgba_pixel_matches?(0xFF84_4020_u32, val.D3D11_CLEAR_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    val.rgba_pixel_matches?(val.D3D11_TRI_RGBA, 0xFF00_FE01_u32, val.RGBA_CHANNEL_TOLERANCE) &&
    !val.rgba_pixel_matches?(val.D3D11_CLEAR_RGBA, val.D3D11_TRI_RGBA, val.RGBA_CHANNEL_TOLERANCE) &&
    val.channel_abs_diff(0_u32, 255_u32) == 255_u32 &&
    val.channel_abs_diff(255_u32, 0_u32) == 255_u32
end

def test_gradient_shader_predicates -> Bool
  # Genuine interpolated RGB triangle (R=226,G=14,B=14; R=25,G=205,B=25; R=25,G=26,B=204; R=84,G=85,B=85)
  ok_tri = val.gradient_samples_valid?(0xFF0E_0EE2_u32, 0xFF19_CD19_u32, 0xFFCC_1A19_u32, 0xFF55_5554_u32)
  # Genuine interpolated GLSL 4.6 quad (R=238,G=19,B=17; R=17,G=236,B=19; R=18,G=18,B=219; R=128,G=128,B=128)
  ok_quad = val.gradient_samples_valid?(0xFF11_13EE_u32, 0xFF13_EC11_u32, 0xFFDB_1212_u32, 0xFF80_8080_u32)
  # Constant-color CPU shortcuts MUST fail
  rej_const = !val.gradient_samples_valid?(0xFF00_FF00_u32, 0xFF00_FF00_u32, 0xFF00_FF00_u32, 0xFF00_FF00_u32) &&
    !val.gradient_samples_valid?(0xFF80_8080_u32, 0xFF80_8080_u32, 0xFF80_8080_u32, 0xFF80_8080_u32) &&
    !val.gradient_samples_valid?(0_u32, 0_u32, 0_u32, 0_u32)
  # Out-of-range / wrong-channel / zero-alpha pixels MUST fail
  rej_bad = !val.rgba_red_dominant?(0x0000_00FF_u32) &&
    !val.rgba_red_dominant?(0xFFFF_FFFF_u32) &&
    !val.rgba_green_dominant?(0xFF00_00FF_u32) &&
    !val.rgba_blue_dominant?(0xFF00_FF00_u32) &&
    !val.rgba_mixed_center_ok?(0xFF00_FF00_u32) &&
    !val.rgba_mixed_center_ok?(0xFFFF_FFFF_u32)
  ok_tri && ok_quad && rej_const && rej_bad
end

def test_chaos_resize_schedule -> Bool
  mut saw_odd_pitch = false
  mut all_valid = true
  mut i: UInt32 = 0_u32
  while i < val.CHAOS_RESIZE_ITERATIONS
    w = val.chaos_resize_dim_w(i)
    h = val.chaos_resize_dim_h(i)
    if w < 640_u32 || w > 2560_u32 || h < 480_u32 || h > 1440_u32
      all_valid = false
    end
    if w == 1366_u32 && h == 768_u32
      saw_odd_pitch = true
    end
    i += 1_u32
  end
  all_valid && saw_odd_pitch
end

def test_kmd_escape_validation -> Bool
  val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, 0_i32, 67108864_u64, 4_u32) &&
    !val.escape_query_shm_valid?(-1073741811_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, 0_i32, 67108864_u64, 4_u32) &&
    !val.escape_query_shm_valid?(0_i32, 0x1234_5678_u32, 1_u32, 64_u32, 0_i32, 67108864_u64, 4_u32) &&
    !val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 24_u32, 0_i32, 67108864_u64, 4_u32) &&
    !val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, -1_i32, 67108864_u64, 4_u32) &&
    !val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, 0_i32, 0_u64, 4_u32) &&
    !val.escape_query_shm_valid?(0_i32, val.HELIOS_KMD_ESCAPE_MAGIC, 1_u32, 64_u32, 0_i32, 67108864_u64, 0_u32)
end

def test_json_buf_and_abi -> Bool
  mut jb = val.JsonBuf.create()
  jb.push_str!("{\"test\":")
  jb.push_json_quoted!("d3d11")
  jb.push_str!(",\"pass\":")
  jb.push_bool!(true)
  jb.push_str!(",\"vid\":")
  jb.push_hex32_quoted!(0x4859_u32)
  jb.push_str!(",\"n\":")
  jb.push_u64!(100_u64)
  jb.push_byte!(125_u8)
  # Expected: {"test":"d3d11","pass":true,"vid":"0x4859","n":100} (51 bytes)
  wabi.verify_win_abi_layouts() &&
    jb.len == 51_u64 &&
    jb.data[0] == 123_u8 &&
    jb.data[50] == 125_u8 &&
    val.json_buf_remaining(jb.len, val.JSON_BUF_CAP) == 461_u64 &&
    val.hex_nibble_ascii(0_u8) == 48_u8 &&
    val.hex_nibble_ascii(15_u8) == 102_u8
end

def test_conformance_surface_predicate -> Bool
  val.conformance_surface_matches?(200_u32, 200_u32, 50_u32, 0_u32, 16_u32) &&
    val.conformance_surface_matches?(180_u32, 200_u32, 50_u32, 12_u32, 16_u32) &&
    !val.conformance_surface_matches?(0_u32, 200_u32, 50_u32, 0_u32, 16_u32) &&
    !val.conformance_surface_matches?(200_u32, 0_u32, 50_u32, 0_u32, 16_u32) &&
    !val.conformance_surface_matches?(200_u32, 200_u32, 50_u32, 17_u32, 16_u32)
end

def main -> Int32
  ok = test_vendor_and_feature_levels() &&
    test_opengl_pfd_and_renderer() &&
    test_rgba_pixel_tolerance() &&
    test_gradient_shader_predicates() &&
    test_chaos_resize_schedule() &&
    test_kmd_escape_validation() &&
    test_json_buf_and_abi() &&
    test_conformance_surface_predicate()
  if ok then 0_i32 else 1_i32 end
end
