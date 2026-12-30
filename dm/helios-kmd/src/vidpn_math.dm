# Helios KMD — 60 Hz CVT-RB VidPN Timing, EDID 1.3 Parser & Display Geometry (`no_alloc`)
# Owns:    Ported helios_vidpn.c standard mode list, exact 60 Hz CVT-RB signal timing
#          (PixelRate == HTotal * VTotal * 60), EDID 1.3 DTD preferred mode extraction,
#          overflow-free stride / dirty-rect / BSOD SystemDisplayWrite clipping, and scanline math.
# Flow:    ddi_vidpn, ddi_pnp (QueryDeviceDescriptor, SystemDisplayEnable/Write) -> vidpn_math
# Failure: out-of-range dimensions clamped or rejected; zero integer overflow or division by zero

module HeliosKmdVidPnMath
no_alloc

# ============================================================================
# 1. Display Geometry Bounds & Standard 60 Hz Mode Table (Ported from helios_vidpn.c)
# ============================================================================

pub const MIN_DISPLAY_WIDTH: UInt32  = 64_u32
pub const MIN_DISPLAY_HEIGHT: UInt32 = 64_u32
pub const MAX_DISPLAY_WIDTH: UInt32  = 7680_u32 # 8K max (RFC-0003 TST-01)
pub const MAX_DISPLAY_HEIGHT: UInt32 = 4320_u32
pub const DEFAULT_WIDTH: UInt32      = 1920_u32
pub const DEFAULT_HEIGHT: UInt32     = 1080_u32
pub const DEFAULT_REFRESH_HZ: UInt32 = 60_u32

# CVT-RB blanking margins matching helios_vidpn.c (HTotal = W + 160, VTotal = H + 30)
pub const CVT_RB_HBLANK: UInt32 = 160_u32
pub const CVT_RB_VBLANK: UInt32 = 30_u32

pub const STANDARD_MODE_COUNT: UInt32 = 13_u32

pub struct ModeEntry
  width: UInt32
  height: UInt32
end

pub struct VideoTiming60Hz
  active_w: UInt32
  active_h: UInt32
  total_w: UInt32
  total_h: UInt32
  vsync_num: UInt32
  vsync_den: UInt32
  hsync_num: UInt32
  hsync_den: UInt32
  pixel_rate: UInt64
end

pub struct ClippedBlitRect
  valid: Bool
  x: UInt32
  y: UInt32
  w: UInt32
  h: UInt32
end

pub struct ScanLineInfo
  in_vblank: Bool
  scan_line: UInt32
end

# ============================================================================
# 2. Formally Verified 60 Hz Timing, Stride, Clipping & Scanline Kernels (TST-01)
# ============================================================================

pub verified total def display_dims_valid?(width: UInt32, height: UInt32) -> res: Bool
  ensures res == (width >= 64_u32 && width <= 7680_u32 && height >= 64_u32 && height <= 4320_u32)

  width >= MIN_DISPLAY_WIDTH && width <= MAX_DISPLAY_WIDTH &&
  height >= MIN_DISPLAY_HEIGHT && height <= MAX_DISPLAY_HEIGHT
end

# Computes mathematically consistent 60 Hz CVT-RB signal timings (NEVER D3DKMDT_FREQUENCY_NOTSPECIFIED).
# Proves PixelRate == HTotal * VTotal * 60 with zero overflow for all [64..7680] x [64..4320].
pub verified total def compute_cvt_rb_60hz(width: UInt32, height: UInt32) -> t: VideoTiming60Hz
  requires width >= 64_u32 && width <= 7680_u32
  requires height >= 64_u32 && height <= 4320_u32
  ensures  t.active_w == width && t.active_h == height
  ensures  t.total_w == width + 160_u32 && t.total_h == height + 30_u32
  ensures  t.vsync_num == 60000_u32 && t.vsync_den == 1000_u32
  ensures  t.hsync_num == (height + 30_u32) * 60_u32 && t.hsync_den == 1_u32
  ensures  t.pixel_rate == (t.total_w * t.total_h * 60_u32).to_u64

  htotal = width + CVT_RB_HBLANK
  vtotal = height + CVT_RB_VBLANK
  # Max: 7840 * 4350 * 60 = 2_046_240_000 < 2^31 (strictly overflow-free in UInt32!)
  pclk32 = htotal * vtotal * 60_u32
  VideoTiming60Hz.new(
    active_w: width,
    active_h: height,
    total_w: htotal,
    total_h: vtotal,
    vsync_num: 60000_u32,
    vsync_den: 1000_u32,
    hsync_num: vtotal * 60_u32,
    hsync_den: 1_u32,
    pixel_rate: pclk32.to_u64
  )
end

# Overflow-free 32-bpp primary surface stride (`width * 4`) and total byte size (`stride * height`).
pub verified total def primary_stride_bytes(width: UInt32) -> res: UInt32
  requires width >= 64_u32 && width <= 7680_u32
  ensures  res == width * 4_u32
  ensures  res >= 256_u32 && res <= 30720_u32

  width * 4_u32
end

pub verified total def primary_fb_bytes(width: UInt32, height: UInt32) -> res: UInt32
  requires width >= 64_u32 && width <= 7680_u32
  requires height >= 64_u32 && height <= 4320_u32
  ensures  res == width * 4_u32 * height
  ensures  res >= 16384_u32 && res <= 132710400_u32

  primary_stride_bytes(width) * height
end

# Clamps a SystemDisplayWrite / dirty-rect blit strictly inside `[0, fb_w) x [0, fb_h)` with zero overflow.
pub verified total def clip_blit_rect(
  pos_x: UInt32,
  pos_y: UInt32,
  src_w: UInt32,
  src_h: UInt32,
  fb_w: UInt32,
  fb_h: UInt32
) -> r: ClippedBlitRect
  requires fb_w >= 64_u32 && fb_w <= 7680_u32
  requires fb_h >= 64_u32 && fb_h <= 4320_u32
  ensures  r.valid ==> (r.w > 0_u32 && r.h > 0_u32 && r.x < fb_w && r.y < fb_h)
  ensures  r.valid ==> (r.w <= fb_w - r.x && r.h <= fb_h - r.y)
  ensures  (pos_x >= fb_w || pos_y >= fb_h || src_w == 0_u32 || src_h == 0_u32) ==> !r.valid

  if pos_x >= fb_w || pos_y >= fb_h || src_w == 0_u32 || src_h == 0_u32
    return ClippedBlitRect.new(valid: false, x: 0_u32, y: 0_u32, w: 0_u32, h: 0_u32)
  end
  rem_w = fb_w - pos_x
  rem_h = fb_h - pos_y
  cw = if src_w < rem_w then src_w else rem_w end
  ch = if src_h < rem_h then src_h else rem_h end
  ClippedBlitRect.new(valid: true, x: pos_x, y: pos_y, w: cw, h: ch)
end

# Computes raster scanline & VBlank flag from hardware/monotonic frame progress in [0, vtotal).
pub verified total def classify_scanline(raw_line: UInt32, active_h: UInt32) -> info: ScanLineInfo
  requires active_h >= 64_u32 && active_h <= 4320_u32
  ensures  info.in_vblank ==> info.scan_line == 0_u32
  ensures  !info.in_vblank ==> info.scan_line < active_h

  vtotal = active_h + CVT_RB_VBLANK
  line = raw_line % vtotal
  if line >= active_h
    ScanLineInfo.new(in_vblank: true, scan_line: 0_u32)
  else
    ScanLineInfo.new(in_vblank: false, scan_line: line)
  end
end

# Computes row byte offset for BAR0 SystemDisplayWrite (strictly overflow-free in UInt32).
pub verified total def fb_row_offset(y: UInt32, x: UInt32, fb_stride: UInt32) -> res: UInt32
  requires y < 4320_u32 && x < 7680_u32 && fb_stride <= 30720_u32
  ensures  res == y * fb_stride + x * 4_u32
  ensures  res <= 132741120_u32

  y * fb_stride + x * 4_u32
end

# ============================================================================
# 3. Standard Mode Table & EDID 1.3 DTD Extraction (Zero-Alloc)
# ============================================================================

pub def standard_mode_at(idx: UInt32) -> ModeEntry
  case idx
  when 0_u32  then ModeEntry.new(width: 3840_u32, height: 2160_u32)
  when 1_u32  then ModeEntry.new(width: 2560_u32, height: 1440_u32)
  when 2_u32  then ModeEntry.new(width: 1920_u32, height: 1200_u32)
  when 3_u32  then ModeEntry.new(width: 1920_u32, height: 1080_u32)
  when 4_u32  then ModeEntry.new(width: 1680_u32, height: 1050_u32)
  when 5_u32  then ModeEntry.new(width: 1600_u32, height: 900_u32)
  when 6_u32  then ModeEntry.new(width: 1440_u32, height: 900_u32)
  when 7_u32  then ModeEntry.new(width: 1366_u32, height: 768_u32)
  when 8_u32  then ModeEntry.new(width: 1280_u32, height: 1024_u32)
  when 9_u32  then ModeEntry.new(width: 1280_u32, height: 800_u32)
  when 10_u32 then ModeEntry.new(width: 1280_u32, height: 720_u32)
  when 11_u32 then ModeEntry.new(width: 1024_u32, height: 768_u32)
  when _      then ModeEntry.new(width: 800_u32, height: 600_u32)
  end
end

# Deduplicated mode list matching helios_vidpn.c BuildModeList() (preferred mode first).
pub def build_mode_list(pref_w: UInt32, pref_h: UInt32, mut out: FixedArray[ModeEntry, 16]) -> UInt32
  mut count: UInt32 = 0_u32
  if pref_w >= 640_u32 && pref_h >= 480_u32 && pref_w <= MAX_DISPLAY_WIDTH && pref_h <= MAX_DISPLAY_HEIGHT
    out[0] = ModeEntry.new(width: pref_w, height: pref_h)
    count = 1_u32
  end
  mut i: UInt32 = 0_u32
  while i < STANDARD_MODE_COUNT && count < 16_u32
    cand = standard_mode_at(i)
    mut dup = false
    mut j: UInt32 = 0_u32
    while j < count
      if out[j.to_size].width == cand.width && out[j.to_size].height == cand.height
        dup = true
      end
      j += 1_u32
    end
    if !dup
      out[count.to_size] = cand
      count += 1_u32
    end
    i += 1_u32
  end
  count
end

# Verifies 128-byte EDID 1.3 header magic (00 FF FF FF FF FF FF 00) & checksum == 0 mod 256,
# then extracts Detailed Timing Descriptor #0 preferred (width, height).
pub def parse_edid_preferred_mode(edid: FixedArray[UInt8, 128]) -> Option[ModeEntry]
  return None if edid[0] != 0x00_u8 || edid[7] != 0x00_u8
  mut k: Size = 1
  while k <= 6
    return None if edid[k] != 0xFF_u8
    k += 1
  end
  mut sum: UInt32 = 0_u32
  mut i: Size = 0
  while i < 128
    sum = (sum + edid[i].to_u32) & 0xFF_u32
    i += 1
  end
  return None if sum != 0_u32

  # DTD #0 starts at byte 54: pixel clock != 0
  pclk = edid[54].to_u32 | (edid[55].to_u32 << 8_u32)
  return None if pclk == 0_u32
  h_active = edid[56].to_u32 | ((edid[58].to_u32 & 0xF0_u32) << 4_u32)
  v_active = edid[59].to_u32 | ((edid[61].to_u32 & 0xF0_u32) << 4_u32)
  return None if !display_dims_valid?(h_active, v_active)
  Some(ModeEntry.new(width: h_active, height: v_active))
end

# Synthesizes a valid checksummed 128-byte EDID 1.3 block ("HLY" Infinibay Helios) for BAR2 fallback.
pub def build_fallback_edid_128(width: UInt32, height: UInt32) -> FixedArray[UInt8, 128]
  w = if display_dims_valid?(width, height) then width else DEFAULT_WIDTH end
  h = if display_dims_valid?(width, height) then height else DEFAULT_HEIGHT end
  mut edid: FixedArray[UInt8, 128] = FixedArray.filled(0_u8)
  # Header: 00 FF FF FF FF FF FF 00
  edid[1] = 0xFF_u8; edid[2] = 0xFF_u8; edid[3] = 0xFF_u8
  edid[4] = 0xFF_u8; edid[5] = 0xFF_u8; edid[6] = 0xFF_u8
  # Manufacturer ID "HLY" + Product Code 0x0201
  edid[8] = 0x21_u8; edid[9] = 0x99_u8
  edid[10] = 0x01_u8; edid[11] = 0x02_u8
  # EDID 1.3
  edid[18] = 1_u8; edid[19] = 3_u8
  # Digital input, 60x34 cm, gamma 2.2, sRGB
  edid[20] = 0x80_u8; edid[21] = 60_u8; edid[22] = 34_u8; edid[23] = 120_u8; edid[24] = 0x0A_u8
  # DTD #0 at offset 54: pixel clock in 10 kHz units
  timing = compute_cvt_rb_60hz(w, h)
  pclk_10k = (timing.pixel_rate / 10000_u64).to_u32
  pclk_clamped = if pclk_10k > 65535_u32 then 65535_u32 elsif pclk_10k == 0_u32 then 14850_u32 else pclk_10k end
  edid[54] = (pclk_clamped & 0xFF_u32).to_u8
  edid[55] = ((pclk_clamped >> 8_u32) & 0xFF_u32).to_u8
  edid[56] = (w & 0xFF_u32).to_u8
  edid[57] = (CVT_RB_HBLANK & 0xFF_u32).to_u8
  edid[58] = (((w >> 8_u32) & 0x0F_u32) << 4_u32).to_u8
  edid[59] = (h & 0xFF_u32).to_u8
  edid[60] = (CVT_RB_VBLANK & 0xFF_u32).to_u8
  edid[61] = (((h >> 8_u32) & 0x0F_u32) << 4_u32).to_u8
  edid[71] = 0x1E_u8 # Digital separate sync

  # Checksum byte 127 so sum(edid[0..128]) mod 256 == 0
  mut sum: UInt32 = 0_u32
  mut i: Size = 0
  while i < 127
    sum = (sum + edid[i].to_u32) & 0xFF_u32
    i += 1
  end
  edid[127] = ((256_u32 - sum) & 0xFF_u32).to_u8
  edid
end
