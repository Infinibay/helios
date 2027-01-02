# Helios Shader Compiler — Formally Verified GLSL std140 / std430 / Default-UBO Layout Calculator
# Owns:    Exact Vulkan/OpenGL std140 & std430 alignment/offset proofs + Default Uniform Block reflection
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs); alignment monotonicity proved via dm verify

module HeliosShaderGlslLayout

pub const LAYOUT_STD140: UInt32 = 0_u32
pub const LAYOUT_STD430: UInt32 = 1_u32
pub const LAYOUT_SHARED: UInt32 = 2_u32
pub const LAYOUT_PACKED: UInt32 = 3_u32

# GLSL canonical type codes
pub const GTY_VOID: UInt32 = 0_u32
pub const GTY_BOOL: UInt32 = 1_u32
pub const GTY_INT: UInt32 = 2_u32
pub const GTY_UINT: UInt32 = 3_u32
pub const GTY_FLOAT: UInt32 = 4_u32
pub const GTY_VEC2: UInt32 = 5_u32
pub const GTY_VEC3: UInt32 = 6_u32
pub const GTY_VEC4: UInt32 = 7_u32
pub const GTY_IVEC2: UInt32 = 8_u32
pub const GTY_IVEC3: UInt32 = 9_u32
pub const GTY_IVEC4: UInt32 = 10_u32
pub const GTY_UVEC2: UInt32 = 11_u32
pub const GTY_UVEC3: UInt32 = 12_u32
pub const GTY_UVEC4: UInt32 = 13_u32
pub const GTY_MAT2: UInt32 = 14_u32
pub const GTY_MAT3: UInt32 = 15_u32
pub const GTY_MAT4: UInt32 = 16_u32
pub const GTY_SAMPLER2D: UInt32 = 20_u32
pub const GTY_SAMPLER3D: UInt32 = 21_u32
pub const GTY_SAMPLERCUBE: UInt32 = 22_u32
pub const GTY_SAMPLER2DARRAY: UInt32 = 23_u32
pub const GTY_SAMPLER2DSHADOW: UInt32 = 24_u32
pub const GTY_IMAGE2D: UInt32 = 25_u32

# ============================================================================
# 1. Formally Verified std140 / std430 Alignment & Monotonic Offset Kernels
# ============================================================================

# Rounds `offset` up to the next multiple of `align` (power-of-two 4/8/16), proving monotonicity & alignment.
pub verified total def glsl_align_up(offset: UInt64, align: UInt64) -> res: UInt64
  requires offset <= 16777216_u64
  requires align == 4_u64 || align == 8_u64 || align == 16_u64
  ensures  res >= offset
  ensures  res < offset + align
  ensures  (res % align) == 0_u64

  rem = offset % align
  if rem == 0_u64
    offset
  else
    offset + (align - rem)
  end
end

# Base alignment in bytes for a GLSL type under std140 (0) or std430 (1).
pub verified total def glsl_base_align(gty: UInt32, layout_mode: UInt32) -> res: UInt64
  ensures res == 4_u64 || res == 8_u64 || res == 16_u64

  if gty >= 1_u32 && gty <= 4_u32
    4_u64
  elsif gty == GTY_VEC2 || gty == GTY_IVEC2 || gty == GTY_UVEC2 || (gty == GTY_MAT2 && layout_mode == LAYOUT_STD430)
    8_u64
  else
    16_u64
  end
end

# Byte size of a GLSL scalar/vector/matrix under std140 or std430.
pub verified total def glsl_type_size(gty: UInt32, layout_mode: UInt32) -> res: UInt64
  ensures res >= 4_u64 && res <= 64_u64

  if gty >= 1_u32 && gty <= 4_u32
    4_u64
  elsif gty == GTY_VEC2 || gty == GTY_IVEC2 || gty == GTY_UVEC2
    8_u64
  elsif gty == GTY_VEC3 || gty == GTY_IVEC3 || gty == GTY_UVEC3
    12_u64
  elsif gty == GTY_VEC4 || gty == GTY_IVEC4 || gty == GTY_UVEC4
    16_u64
  elsif gty == GTY_MAT2
    if layout_mode == LAYOUT_STD430 then 16_u64 else 32_u64 end
  elsif gty == GTY_MAT3
    48_u64
  else
    64_u64
  end
end

# Array element stride: under std140, rounded up to multiple of 16 bytes; under std430, base_align.
pub verified total def glsl_array_stride_from(sz: UInt64, al: UInt64, layout_mode: UInt32) -> res: UInt64
  requires sz >= 4_u64 && sz <= 64_u64
  requires al == 4_u64 || al == 8_u64 || al == 16_u64
  ensures  res >= sz && res <= 80_u64
  ensures  (layout_mode == LAYOUT_STD140 ==> (res % 16_u64) == 0_u64)
  ensures  (layout_mode != LAYOUT_STD140 ==> (res % al) == 0_u64)

  if layout_mode == LAYOUT_STD140
    glsl_align_up(sz, 16_u64)
  else
    glsl_align_up(sz, al)
  end
end

pub def glsl_array_stride(gty: UInt32, layout_mode: UInt32) -> UInt64
  glsl_array_stride_from(glsl_type_size(gty, layout_mode), glsl_base_align(gty, layout_mode), layout_mode)
end

# Places a member with alignment `al` and size `sz` at `cursor`, proving monotonic progress & alignment!
pub verified total def glsl_place_member_offset(cursor: UInt64, al: UInt64) -> res: UInt64
  requires cursor <= 8388608_u64
  requires al == 4_u64 || al == 8_u64 || al == 16_u64
  ensures  res >= cursor && res < cursor + al
  ensures  (res % al) == 0_u64

  glsl_align_up(cursor, al)
end

pub verified total def glsl_place_member_next(cursor: UInt64, al: UInt64, sz: UInt64) -> res: UInt64
  requires cursor <= 8388608_u64
  requires al == 4_u64 || al == 8_u64 || al == 16_u64
  requires sz >= 4_u64 && sz <= 64_u64
  ensures  res > cursor
  ensures  res <= cursor + 80_u64

  off = glsl_place_member_offset(cursor, al)
  off + sz
end

# ============================================================================
# 2. Default Uniform Block Reflection (`GlslReflection`)
# ============================================================================

pub struct GlslUniformField
  name: String
  gty: UInt32
  array_len: UInt32
  byte_offset: UInt32
  byte_size: UInt32
  member_idx: UInt32
end

pub struct GlslReflection
  uniforms: Array[GlslUniformField]
  push_ubo_size: UInt32
  version: UInt32
  profile: UInt32
end

impl GlslReflection
  pub def create(version: UInt32, profile: UInt32) -> GlslReflection
    GlslReflection.new(
      uniforms: Array[GlslUniformField].new,
      push_ubo_size: 0_u32,
      version: version,
      profile: profile
    )
  end

  pub def add_default_uniform!(name: StrView, gty: UInt32, array_len: UInt32 = 0_u32) -> UInt32
    cur = @push_ubo_size.to_u64
    al = if array_len > 0_u32 then 16_u64 else glsl_base_align(gty, LAYOUT_STD140) end
    off: UInt64 = if cur <= 16777216_u64
      glsl_align_up(cur, al)
    else
      rem = cur % al
      if rem == 0_u64 then cur else cur + (al - rem) end
    end
    sz: UInt64 = if array_len > 0_u32
      glsl_array_stride(gty, LAYOUT_STD140) * array_len.to_u64
    else
      glsl_type_size(gty, LAYOUT_STD140)
    end
    idx = @uniforms.size.to_u32
    @uniforms.push!(GlslUniformField.new(
      name: name.to_string,
      gty: gty,
      array_len: array_len,
      byte_offset: off.to_u32,
      byte_size: sz.to_u32,
      member_idx: idx
    ))
    @push_ubo_size = (off + sz).to_u32
    idx
  end
end
