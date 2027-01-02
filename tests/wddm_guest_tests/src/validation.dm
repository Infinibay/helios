# WDDM Guest Tests — Formally Verified Validation Predicates & JSON Buffer Formatter (`no_alloc`)
# Owns:    Vendor/FL/tier assertions, RGBA pixel readback tolerance math, chaos resize schedule,
#          KMD escape response validation, GL renderer guard, and zero-CRT JSON buffer formatting.
# Flow:    Shared by host unit tests (`src/main.dm`) and all 4 Windows guest `.exe` binaries.
# Failure: Pure total functions return `false` or clamp buffer writes safely without ever panicking.

module WddmGuestValidation
no_alloc

# ============================================================================
# 1. Canonical WDDM 2.x / Helios Validation Constants (RFC-0003)
# ============================================================================

pub const HELIOS_VENDOR_ID: UInt32 = 0x4859_u32
pub const MS_BASIC_RENDER_VENDOR_ID: UInt32 = 0x1414_u32

pub const D3D_FEATURE_LEVEL_11_0: UInt32 = 0xB000_u32
pub const D3D_FEATURE_LEVEL_11_1: UInt32 = 0xB100_u32
pub const D3D_FEATURE_LEVEL_12_0: UInt32 = 0xC000_u32

pub const D3D12_MIN_BINDING_TIER: UInt32 = 2_u32
pub const D3D12_MIN_HEAP_TIER: UInt32 = 2_u32

pub const PFD_GENERIC_FORMAT: UInt32 = 0x0000_0040_u32
pub const PFD_GENERIC_ACCELERATED: UInt32 = 0x0000_1000_u32

pub const HELIOS_KMD_ESCAPE_MAGIC: UInt32 = 0x5345_4C48_u32  # 'HLES'
pub const HELIOS_KMD_ESCAPE_VERSION: UInt32 = 1_u32
pub const ESC_QUERY_SHM_INFO: UInt32 = 1_u32
pub const ESC_QUERY_SHM_INFO_SIZE: UInt32 = 64_u32

pub const CHAOS_RESIZE_ITERATIONS: UInt32 = 100_u32
pub const CHAOS_CHILD_KILL_ITERATIONS: UInt32 = 3_u32

# Expected RGBA8 packed little-endian pixel colors (0xAABBGGRR)
# D3D11 Clear: (32, 64, 128, 255) = 0xFF804020; Triangle: (0, 255, 0, 255) = 0xFF00FF00
pub const D3D11_CLEAR_RGBA: UInt32 = 0xFF80_4020_u32
pub const D3D11_TRI_RGBA: UInt32 = 0xFF00_FF00_u32
# OpenGL Clear: (32, 128, 192, 255) = 0xFFC08020; Triangle: (255, 64, 0, 255) = 0xFF0040FF
pub const OGL_CLEAR_RGBA: UInt32 = 0xFFC0_8020_u32
pub const OGL_TRI_RGBA: UInt32 = 0xFF00_40FF_u32
# D3D12 Clear: (64, 128, 192, 255) = 0xFFC08040
pub const D3D12_CLEAR_RGBA: UInt32 = 0xFFC0_8040_u32

pub const RGBA_CHANNEL_TOLERANCE: UInt32 = 2_u32

# ============================================================================
# 2. Formally Verified Adapter, Capability, Pixel & Escape Predicates
# ============================================================================

# Proves an adapter is genuine Helios hardware (`0x4859`) and never MS Basic Render (`0x1414`).
pub verified total def is_helios_hardware_adapter?(vendor_id: UInt32) -> res: Bool
  ensures res ==> vendor_id == 0x4859_u32
  ensures vendor_id == 0x1414_u32 ==> !res
  ensures vendor_id == 0_u32 ==> !res

  vendor_id == HELIOS_VENDOR_ID
end

# Proves D3D11 hardware feature level meets minimum FL 11_0 requirement.
pub verified total def d3d11_feature_level_ok?(fl: UInt32) -> res: Bool
  ensures res ==> fl >= 0xB000_u32
  ensures fl < 0xB000_u32 ==> !res

  fl >= D3D_FEATURE_LEVEL_11_0
end

# Proves D3D12 device meets FL 12_0 + ResourceBindingTier >= 2 + ResourceHeapTier >= 2.
pub verified total def d3d12_caps_ok?(fl: UInt32, binding_tier: UInt32, heap_tier: UInt32) -> res: Bool
  ensures res ==> (fl >= 0xC000_u32 && binding_tier >= 2_u32 && heap_tier >= 2_u32)
  ensures (binding_tier < 2_u32 || heap_tier < 2_u32) ==> !res

  fl >= D3D_FEATURE_LEVEL_12_0 &&
    binding_tier >= D3D12_MIN_BINDING_TIER &&
    heap_tier >= D3D12_MIN_HEAP_TIER
end

# Proves a chosen Win32 PIXELFORMATDESCRIPTOR is ICD-accelerated (NOT Microsoft GDI Generic).
pub verified total def pfd_hardware_accelerated?(dw_flags: UInt32) -> res: Bool
  ensures res ==> ((dw_flags & 0x0000_0040_u32) == 0_u32)
  ensures ((dw_flags & 0x0000_0040_u32) != 0_u32) ==> !res

  (dw_flags & PFD_GENERIC_FORMAT) == 0_u32
end

# Rejects empty strings or "GDI Generic" software renderer prefix ("GDI ").
pub verified total def gl_renderer_is_hardware?(
  b0: UInt8,
  b1: UInt8,
  b2: UInt8,
  b3: UInt8,
  len: UInt32
) -> res: Bool
  ensures len == 0_u32 ==> !res
  ensures (b0 == 71_u8 && b1 == 68_u8 && b2 == 73_u8 && b3 == 32_u8) ==> !res

  if len == 0_u32
    false
  elsif b0 == 71_u8 && b1 == 68_u8 && b2 == 73_u8 && b3 == 32_u8
    false
  else
    true
  end
end

# Overflow-safe absolute difference between two 8-bit color channels.
pub verified total def channel_abs_diff(a: UInt32, b: UInt32) -> res: UInt32
  requires a <= 255_u32 && b <= 255_u32
  ensures  res <= 255_u32
  ensures  a == b ==> res == 0_u32

  if a >= b then a - b else b - a end
end

# Proves every RGBA8 channel of `actual` is within `tol` of `expected` (packed 0xAABBGGRR).
pub verified total def rgba_pixel_matches?(actual: UInt32, expected: UInt32, tol: UInt32) -> res: Bool
  requires tol <= 255_u32
  ensures  actual == expected ==> res

  r_ok = channel_abs_diff(actual & 0xFF_u32, expected & 0xFF_u32) <= tol
  g_ok = channel_abs_diff((actual >> 8_u32) & 0xFF_u32, (expected >> 8_u32) & 0xFF_u32) <= tol
  b_ok = channel_abs_diff((actual >> 16_u32) & 0xFF_u32, (expected >> 16_u32) & 0xFF_u32) <= tol
  a_ok = channel_abs_diff((actual >> 24_u32) & 0xFF_u32, (expected >> 24_u32) & 0xFF_u32) <= tol
  r_ok && g_ok && b_ok && a_ok
end

# Proves an RGBA8 pixel (0xAABBGGRR) is strongly red-dominant with opaque alpha.
pub verified total def rgba_red_dominant?(px: UInt32) -> res: Bool
  ensures res ==> ((px & 0xFF_u32) >= 180_u32 && ((px >> 8_u32) & 0xFF_u32) <= 65_u32 && ((px >> 16_u32) & 0xFF_u32) <= 65_u32)
  ensures px == 0_u32 ==> !res

  r = px & 0xFF_u32
  g = (px >> 8_u32) & 0xFF_u32
  b = (px >> 16_u32) & 0xFF_u32
  a = (px >> 24_u32) & 0xFF_u32
  r >= 180_u32 && g <= 65_u32 && b <= 65_u32 && a >= 245_u32
end

# Proves an RGBA8 pixel (0xAABBGGRR) is strongly green-dominant with opaque alpha.
pub verified total def rgba_green_dominant?(px: UInt32) -> res: Bool
  ensures res ==> (((px >> 8_u32) & 0xFF_u32) >= 175_u32 && (px & 0xFF_u32) <= 65_u32 && ((px >> 16_u32) & 0xFF_u32) <= 65_u32)
  ensures px == 0_u32 ==> !res

  r = px & 0xFF_u32
  g = (px >> 8_u32) & 0xFF_u32
  b = (px >> 16_u32) & 0xFF_u32
  a = (px >> 24_u32) & 0xFF_u32
  g >= 175_u32 && r <= 65_u32 && b <= 65_u32 && a >= 245_u32
end

# Proves an RGBA8 pixel (0xAABBGGRR) is strongly blue-dominant with opaque alpha.
pub verified total def rgba_blue_dominant?(px: UInt32) -> res: Bool
  ensures res ==> (((px >> 16_u32) & 0xFF_u32) >= 175_u32 && (px & 0xFF_u32) <= 65_u32 && ((px >> 8_u32) & 0xFF_u32) <= 65_u32)
  ensures px == 0_u32 ==> !res

  r = px & 0xFF_u32
  g = (px >> 8_u32) & 0xFF_u32
  b = (px >> 16_u32) & 0xFF_u32
  a = (px >> 24_u32) & 0xFF_u32
  b >= 175_u32 && r <= 65_u32 && g <= 65_u32 && a >= 245_u32
end

# Proves an interpolated gradient center pixel has non-trivial mixed RGB channels (cannot be pure R/G/B/black/white).
pub verified total def rgba_mixed_center_ok?(px: UInt32) -> res: Bool
  ensures res ==> ((px & 0xFF_u32) >= 55_u32 && (px & 0xFF_u32) <= 170_u32 && ((px >> 8_u32) & 0xFF_u32) >= 55_u32 && ((px >> 16_u32) & 0xFF_u32) >= 35_u32)
  ensures px == 0_u32 ==> !res

  r = px & 0xFF_u32
  g = (px >> 8_u32) & 0xFF_u32
  b = (px >> 16_u32) & 0xFF_u32
  a = (px >> 24_u32) & 0xFF_u32
  r >= 55_u32 && r <= 170_u32 && g >= 55_u32 && g <= 170_u32 && b >= 35_u32 && b <= 150_u32 && a >= 245_u32
end

# Proves 4 sampled pixels come from a genuine interpolated RGB shader gradient (rejects any constant-color fill).
pub verified total def gradient_samples_valid?(
  red_px: UInt32,
  green_px: UInt32,
  blue_px: UInt32,
  center_px: UInt32
) -> res: Bool
  ensures (red_px == green_px || green_px == blue_px || red_px == blue_px) ==> !res
  ensures (red_px == center_px || green_px == center_px || blue_px == center_px) ==> !res
  ensures res ==> (rgba_red_dominant?(red_px) && rgba_green_dominant?(green_px) && rgba_blue_dominant?(blue_px) && rgba_mixed_center_ok?(center_px))

  distinct = red_px != green_px &&
    green_px != blue_px &&
    red_px != blue_px &&
    red_px != center_px &&
    green_px != center_px &&
    blue_px != center_px
  distinct &&
    rgba_red_dominant?(red_px) &&
    rgba_green_dominant?(green_px) &&
    rgba_blue_dominant?(blue_px) &&
    rgba_mixed_center_ok?(center_px)
end

# Deterministic chaos swapchain width cycle (includes odd-pitch 1366x768 per TST-07).
pub verified total def chaos_resize_dim_w(iter: UInt32) -> res: UInt32
  ensures res >= 640_u32 && res <= 2560_u32

  slot = iter % 5_u32
  if slot == 0_u32
    1280_u32
  elsif slot == 1_u32
    1366_u32
  elsif slot == 2_u32
    1920_u32
  elsif slot == 3_u32
    2560_u32
  else
    640_u32
  end
end

# Deterministic chaos swapchain height cycle paired with `chaos_resize_dim_w`.
pub verified total def chaos_resize_dim_h(iter: UInt32) -> res: UInt32
  ensures res >= 480_u32 && res <= 1440_u32

  slot = iter % 5_u32
  if slot == 0_u32
    720_u32
  elsif slot == 1_u32
    768_u32
  elsif slot == 2_u32
    1080_u32
  elsif slot == 3_u32
    1440_u32
  else
    480_u32
  end
end

# Proves a KMD `ESC_QUERY_SHM_INFO` ('HLES') escape response is structurally valid.
pub verified total def escape_query_shm_valid?(
  ntstatus: Int32,
  magic: UInt32,
  version: UInt32,
  payload_size: UInt32,
  hdr_status: Int32,
  total_shm_size: UInt64,
  queue_count: UInt32
) -> res: Bool
  ensures ntstatus < 0_i32 ==> !res
  ensures magic != 0x5345_4C48_u32 ==> !res
  ensures total_shm_size == 0_u64 ==> !res
  ensures res ==> (ntstatus >= 0_i32 && hdr_status >= 0_i32 && payload_size >= 64_u32 && queue_count >= 1_u32)

  ntstatus >= 0_i32 &&
    magic == HELIOS_KMD_ESCAPE_MAGIC &&
    version == HELIOS_KMD_ESCAPE_VERSION &&
    payload_size >= ESC_QUERY_SHM_INFO_SIZE &&
    hdr_status >= 0_i32 &&
    total_shm_size > 0_u64 &&
    queue_count >= 1_u32
end

# Proves a rendered Helios surface matches WARP reference output with non-trivial rendered coverage.
# Rejects silent all-black/empty renders (lit_helios < min_lit) and mismatched pixel channels.
pub verified total def conformance_surface_matches?(
  lit_helios: UInt32,
  lit_warp: UInt32,
  min_lit: UInt32,
  mismatched_px: UInt32,
  max_mismatched: UInt32
) -> res: Bool
  ensures lit_helios < min_lit ==> !res
  ensures lit_warp < min_lit ==> !res
  ensures mismatched_px > max_mismatched ==> !res
  ensures res ==> (lit_helios >= min_lit && lit_warp >= min_lit && mismatched_px <= max_mismatched)

  lit_helios >= min_lit && lit_warp >= min_lit && mismatched_px <= max_mismatched
end

# ============================================================================
# 3. Verified ASCII Hex Digit & Zero-Alloc JSON Buffer Writer (`JsonBuf`)
# ============================================================================

pub const JSON_BUF_CAP: UInt64 = 512_u64

# Maps a 4-bit nibble [0..15] to lowercase ASCII hex ('0'..'9', 'a'..'f').
pub verified total def hex_nibble_ascii(n: UInt8) -> res: UInt8
  requires n <= 15_u8
  ensures  (res >= 48_u8 && res <= 57_u8) || (res >= 97_u8 && res <= 102_u8)

  if n < 10_u8
    48_u8 + n
  else
    87_u8 + n
  end
end

# Computes bounded remaining capacity in a fixed JSON output buffer.
pub verified total def json_buf_remaining(len: UInt64, cap: UInt64) -> res: UInt64
  ensures len >= cap ==> res == 0_u64
  ensures len < cap ==> res == cap - len
  ensures res <= cap

  if len >= cap then 0_u64 else cap - len end
end

pub struct JsonBuf
  data: FixedArray[UInt8, 512]
  len: UInt64
end

impl JsonBuf
  pub def create -> JsonBuf
    JsonBuf.new(data: FixedArray.filled(0_u8), len: 0_u64)
  end

  pub def push_byte!(b: UInt8)
    if @len < JSON_BUF_CAP
      @data[@len.to_i64] = b
      @len += 1_u64
    end
  end

  pub def push_str!(s: StrView)
    mut i: Int64 = 0
    while i < s.len && @len < JSON_BUF_CAP
      @data[@len.to_i64] = s.byte_at(i)
      @len += 1_u64
      i += 1
    end
  end

  # Appends a JSON-escaped ASCII string inside double quotes (escapes `"`, `\`, and control chars).
  pub def push_json_quoted!(s: StrView)
    push_byte!(34_u8)
    mut i: Int64 = 0
    while i < s.len && @len + 2_u64 < JSON_BUF_CAP
      b = s.byte_at(i)
      if b == 34_u8 || b == 92_u8
        push_byte!(92_u8)
        push_byte!(b)
      elsif b >= 32_u8 && b < 127_u8
        push_byte!(b)
      end
      i += 1
    end
    push_byte!(34_u8)
  end

  pub def push_bool!(v: Bool)
    if v
      push_str!("true")
    else
      push_str!("false")
    end
  end

  pub def push_u64!(val: UInt64)
    if val == 0_u64
      push_byte!(48_u8)
      return
    end
    mut tmp: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    mut n: Int64 = 0
    mut v: UInt64 = val
    while v > 0_u64 && n < 24
      d = (v % 10_u64).to_u8
      tmp[n] = 48_u8 + d
      v = v / 10_u64
      n += 1
    end
    while n > 0
      n -= 1
      push_byte!(tmp[n])
    end
  end

  pub def push_hex32_quoted!(val: UInt32)
    push_str!("\"0x")
    mut shift: UInt32 = 28_u32
    mut started = false
    mut step: UInt32 = 0_u32
    while step < 8_u32
      nib = (val >> shift) & 0xF_u32
      if nib != 0_u32 || started || step == 7_u32
        started = true
        push_byte!(hex_nibble_ascii(nib.to_u8))
      end
      if shift >= 4_u32
        shift -= 4_u32
      end
      step += 1_u32
    end
    push_byte!(34_u8)
  end
end
