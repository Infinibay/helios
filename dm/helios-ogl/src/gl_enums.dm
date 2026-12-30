# Helios OpenGL 4.6 WGL ICD — GL/WGL Constants & Verified Translation Kernels (`no_alloc`)
# Owns:    GL 1.1-4.6 + WGL extension enums, total GL internal format -> VkFormat mapping,
#          overflow-free pixel unpack stride, buffer range bounds, default-FBO Y-flip,
#          ARB_clip_control, and non-drop glMemoryBarrier -> VkAccessFlags2/VkPipelineStageFlags2.
# Safety:  100% pure no_alloc Demantoid; all arithmetic/mapping kernels formally proved.

module HeliosGlEnums
no_alloc

# ============================================================================
# 1. OpenGL Error, Version, Profile & Basic Constants
# ============================================================================

pub const GL_NO_ERROR: UInt32 = 0x0000_u32
pub const GL_INVALID_ENUM: UInt32 = 0x0500_u32
pub const GL_INVALID_VALUE: UInt32 = 0x0501_u32
pub const GL_INVALID_OPERATION: UInt32 = 0x0502_u32
pub const GL_STACK_OVERFLOW: UInt32 = 0x0503_u32
pub const GL_STACK_UNDERFLOW: UInt32 = 0x0504_u32
pub const GL_OUT_OF_MEMORY: UInt32 = 0x0505_u32
pub const GL_INVALID_FRAMEBUFFER_OPERATION: UInt32 = 0x0506_u32

pub const GL_FALSE: UInt8 = 0_u8
pub const GL_TRUE: UInt8 = 1_u8

# String query enums
pub const GL_VENDOR: UInt32 = 0x1F00_u32
pub const GL_RENDERER: UInt32 = 0x1F01_u32
pub const GL_VERSION: UInt32 = 0x1F02_u32
pub const GL_EXTENSIONS: UInt32 = 0x1F03_u32
pub const GL_SHADING_LANGUAGE_VERSION: UInt32 = 0x8B8C_u32

# Primitive draw modes
pub const GL_POINTS: UInt32 = 0x0000_u32
pub const GL_LINES: UInt32 = 0x0001_u32
pub const GL_LINE_LOOP: UInt32 = 0x0002_u32
pub const GL_LINE_STRIP: UInt32 = 0x0003_u32
pub const GL_TRIANGLES: UInt32 = 0x0004_u32
pub const GL_TRIANGLE_STRIP: UInt32 = 0x0005_u32
pub const GL_TRIANGLE_FAN: UInt32 = 0x0006_u32
pub const GL_QUADS: UInt32 = 0x0007_u32
pub const GL_QUAD_STRIP: UInt32 = 0x0008_u32
pub const GL_POLYGON: UInt32 = 0x0009_u32
pub const GL_LINES_ADJACENCY: UInt32 = 0x000A_u32
pub const GL_LINE_STRIP_ADJACENCY: UInt32 = 0x000B_u32
pub const GL_TRIANGLES_ADJACENCY: UInt32 = 0x000C_u32
pub const GL_TRIANGLE_STRIP_ADJACENCY: UInt32 = 0x000D_u32
pub const GL_PATCHES: UInt32 = 0x000E_u32

# Clear bits
pub const GL_DEPTH_BUFFER_BIT: UInt32 = 0x00000100_u32
pub const GL_STENCIL_BUFFER_BIT: UInt32 = 0x00000400_u32
pub const GL_COLOR_BUFFER_BIT: UInt32 = 0x00004000_u32

# Buffer targets
pub const GL_ARRAY_BUFFER: UInt32 = 0x8892_u32
pub const GL_ELEMENT_ARRAY_BUFFER: UInt32 = 0x8893_u32
pub const GL_PIXEL_PACK_BUFFER: UInt32 = 0x88EB_u32
pub const GL_PIXEL_UNPACK_BUFFER: UInt32 = 0x88EC_u32
pub const GL_UNIFORM_BUFFER: UInt32 = 0x8A11_u32
pub const GL_TEXTURE_BUFFER: UInt32 = 0x8C2A_u32
pub const GL_TRANSFORM_FEEDBACK_BUFFER: UInt32 = 0x8C8E_u32
pub const GL_COPY_READ_BUFFER: UInt32 = 0x8F36_u32
pub const GL_COPY_WRITE_BUFFER: UInt32 = 0x8F37_u32
pub const GL_DRAW_INDIRECT_BUFFER: UInt32 = 0x8F3F_u32
pub const GL_SHADER_STORAGE_BUFFER: UInt32 = 0x90D2_u32
pub const GL_DISPATCH_INDIRECT_BUFFER: UInt32 = 0x90EE_u32
pub const GL_ATOMIC_COUNTER_BUFFER: UInt32 = 0x92C0_u32
pub const GL_PARAMETER_BUFFER: UInt32 = 0x80EE_u32

# Buffer storage flags (ARB_buffer_storage / GL 4.4)
pub const GL_MAP_READ_BIT: UInt32 = 0x0001_u32
pub const GL_MAP_WRITE_BIT: UInt32 = 0x0002_u32
pub const GL_MAP_PERSISTENT_BIT: UInt32 = 0x0040_u32
pub const GL_MAP_COHERENT_BIT: UInt32 = 0x0080_u32
pub const GL_DYNAMIC_STORAGE_BIT: UInt32 = 0x0100_u32

# Texture targets
pub const GL_TEXTURE_1D: UInt32 = 0x0DE0_u32
pub const GL_TEXTURE_2D: UInt32 = 0x0DE1_u32
pub const GL_TEXTURE_3D: UInt32 = 0x806F_u32
pub const GL_TEXTURE_RECTANGLE: UInt32 = 0x84F5_u32
pub const GL_TEXTURE_CUBE_MAP: UInt32 = 0x8513_u32
pub const GL_TEXTURE_1D_ARRAY: UInt32 = 0x8C18_u32
pub const GL_TEXTURE_2D_ARRAY: UInt32 = 0x8C1A_u32
pub const GL_TEXTURE_CUBE_MAP_ARRAY: UInt32 = 0x9009_u32
pub const GL_TEXTURE_2D_MULTISAMPLE: UInt32 = 0x9100_u32
pub const GL_TEXTURE_2D_MULTISAMPLE_ARRAY: UInt32 = 0x9102_u32

# Internal formats
pub const GL_R8: UInt32 = 0x8229_u32
pub const GL_RG8: UInt32 = 0x822B_u32
pub const GL_RGB8: UInt32 = 0x8051_u32
pub const GL_RGBA8: UInt32 = 0x8058_u32
pub const GL_SRGB8_ALPHA8: UInt32 = 0x8C43_u32
pub const GL_R16F: UInt32 = 0x822D_u32
pub const GL_RG16F: UInt32 = 0x822F_u32
pub const GL_RGBA16F: UInt32 = 0x881A_u32
pub const GL_R32F: UInt32 = 0x822E_u32
pub const GL_RG32F: UInt32 = 0x8230_u32
pub const GL_RGBA32F: UInt32 = 0x8814_u32
pub const GL_R11F_G11F_B10F: UInt32 = 0x8C3A_u32
pub const GL_RGB10_A2: UInt32 = 0x8059_u32
pub const GL_R32UI: UInt32 = 0x8236_u32
pub const GL_RGBA32UI: UInt32 = 0x8D70_u32
pub const GL_DEPTH_COMPONENT16: UInt32 = 0x81A5_u32
pub const GL_DEPTH_COMPONENT24: UInt32 = 0x81A6_u32
pub const GL_DEPTH_COMPONENT32F: UInt32 = 0x8CAC_u32
pub const GL_DEPTH24_STENCIL8: UInt32 = 0x88F0_u32
pub const GL_DEPTH32F_STENCIL8: UInt32 = 0x8CAD_u32
pub const GL_COMPRESSED_RGBA_S3TC_DXT1_EXT: UInt32 = 0x83F1_u32
pub const GL_COMPRESSED_RGBA_S3TC_DXT3_EXT: UInt32 = 0x83F2_u32
pub const GL_COMPRESSED_RGBA_S3TC_DXT5_EXT: UInt32 = 0x83F3_u32
pub const GL_COMPRESSED_RGBA_BPTC_UNORM: UInt32 = 0x8E8C_u32
pub const GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM: UInt32 = 0x8E8D_u32

# Shader stages
pub const GL_FRAGMENT_SHADER: UInt32 = 0x8B30_u32
pub const GL_VERTEX_SHADER: UInt32 = 0x8B31_u32
pub const GL_GEOMETRY_SHADER: UInt32 = 0x8DD9_u32
pub const GL_TESS_EVALUATION_SHADER: UInt32 = 0x8E87_u32
pub const GL_TESS_CONTROL_SHADER: UInt32 = 0x8E88_u32
pub const GL_COMPUTE_SHADER: UInt32 = 0x91B9_u32
pub const GL_SHADER_BINARY_FORMAT_SPIR_V: UInt32 = 0x9551_u32

# Framebuffer targets & attachments
pub const GL_FRAMEBUFFER: UInt32 = 0x8D40_u32
pub const GL_READ_FRAMEBUFFER: UInt32 = 0x8CA8_u32
pub const GL_DRAW_FRAMEBUFFER: UInt32 = 0x8CA9_u32
pub const GL_COLOR_ATTACHMENT0: UInt32 = 0x8CE0_u32
pub const GL_DEPTH_ATTACHMENT: UInt32 = 0x8D00_u32
pub const GL_STENCIL_ATTACHMENT: UInt32 = 0x8D20_u32
pub const GL_DEPTH_STENCIL_ATTACHMENT: UInt32 = 0x821A_u32
pub const GL_FRAMEBUFFER_COMPLETE: UInt32 = 0x8CD5_u32

# Capabilities & Dynamic State
pub const GL_CULL_FACE: UInt32 = 0x0B44_u32
pub const GL_DEPTH_TEST: UInt32 = 0x0B71_u32
pub const GL_STENCIL_TEST: UInt32 = 0x0B90_u32
pub const GL_BLEND: UInt32 = 0x0BE2_u32
pub const GL_SCISSOR_TEST: UInt32 = 0x0C11_u32
pub const GL_LINE_STIPPLE: UInt32 = 0x0B24_u32
pub const GL_DEPTH_CLAMP: UInt32 = 0x864F_u32
pub const GL_FRAMEBUFFER_SRGB: UInt32 = 0x8DB9_u32
pub const GL_RASTERIZER_DISCARD: UInt32 = 0x8C89_u32
pub const GL_PRIMITIVE_RESTART: UInt32 = 0x8F9D_u32
pub const GL_LIGHTING: UInt32 = 0x0B50_u32
pub const GL_FOG: UInt32 = 0x0B60_u32
pub const GL_ALPHA_TEST: UInt32 = 0x0BC0_u32
pub const GL_COLOR_MATERIAL: UInt32 = 0x0B57_u32
pub const GL_CLIP_PLANE0: UInt32 = 0x3000_u32

# ARB_clip_control (GL 4.5)
pub const GL_LOWER_LEFT: UInt32 = 0x8CA1_u32
pub const GL_UPPER_LEFT: UInt32 = 0x8CA2_u32
pub const GL_NEGATIVE_ONE_TO_ONE: UInt32 = 0x935E_u32
pub const GL_ZERO_TO_ONE: UInt32 = 0x935F_u32

# ARB_sync (GL 3.2)
pub const GL_SYNC_GPU_COMMANDS_COMPLETE: UInt32 = 0x9117_u32
pub const GL_ALREADY_SIGNALED: UInt32 = 0x911A_u32
pub const GL_TIMEOUT_EXPIRED: UInt32 = 0x911B_u32
pub const GL_CONDITION_SATISFIED: UInt32 = 0x911C_u32
pub const GL_WAIT_FAILED: UInt32 = 0x911D_u32
pub const GL_SYNC_FLUSH_COMMANDS_BIT: UInt32 = 0x00000001_u32

# glMemoryBarrier bits (GL 4.2)
pub const GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT: UInt32 = 0x00000001_u32
pub const GL_ELEMENT_ARRAY_BARRIER_BIT: UInt32 = 0x00000002_u32
pub const GL_UNIFORM_BARRIER_BIT: UInt32 = 0x00000004_u32
pub const GL_TEXTURE_FETCH_BARRIER_BIT: UInt32 = 0x00000008_u32
pub const GL_SHADER_IMAGE_ACCESS_BARRIER_BIT: UInt32 = 0x00000020_u32
pub const GL_COMMAND_BARRIER_BIT: UInt32 = 0x00000040_u32
pub const GL_PIXEL_BUFFER_BARRIER_BIT: UInt32 = 0x00000080_u32
pub const GL_TEXTURE_UPDATE_BARRIER_BIT: UInt32 = 0x00000100_u32
pub const GL_BUFFER_UPDATE_BARRIER_BIT: UInt32 = 0x00000200_u32
pub const GL_FRAMEBUFFER_BARRIER_BIT: UInt32 = 0x00000400_u32
pub const GL_TRANSFORM_FEEDBACK_BARRIER_BIT: UInt32 = 0x00000800_u32
pub const GL_ATOMIC_COUNTER_BARRIER_BIT: UInt32 = 0x00001000_u32
pub const GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT: UInt32 = 0x00004000_u32
pub const GL_SHADER_STORAGE_BARRIER_BIT: UInt32 = 0x00002000_u32
pub const GL_ALL_BARRIER_BITS: UInt32 = 0xFFFFFFFF_u32

# FFP Matrix Modes & Shading
pub const GL_MODELVIEW: UInt32 = 0x1700_u32
pub const GL_PROJECTION: UInt32 = 0x1701_u32
pub const GL_TEXTURE: UInt32 = 0x1702_u32
pub const GL_FLAT: UInt32 = 0x1D00_u32
pub const GL_SMOOTH: UInt32 = 0x1D01_u32
pub const GL_COMPILE: UInt32 = 0x1300_u32
pub const GL_COMPILE_AND_EXECUTE: UInt32 = 0x1301_u32

# WGL ARB / EXT / NV_DX_interop2 attributes
pub const WGL_CONTEXT_MAJOR_VERSION_ARB: Int32 = 0x2091_i32
pub const WGL_CONTEXT_MINOR_VERSION_ARB: Int32 = 0x2092_i32
pub const WGL_CONTEXT_FLAGS_ARB: Int32 = 0x2094_i32
pub const WGL_CONTEXT_PROFILE_MASK_ARB: Int32 = 0x9126_i32
pub const WGL_CONTEXT_CORE_PROFILE_BIT_ARB: Int32 = 0x00000001_i32
pub const WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB: Int32 = 0x00000002_i32
pub const WGL_CONTEXT_DEBUG_BIT_ARB: Int32 = 0x00000001_i32
pub const WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB: Int32 = 0x00000002_i32
pub const WGL_CONTEXT_ROBUST_ACCESS_BIT_ARB: Int32 = 0x00000004_i32
pub const WGL_CONTEXT_OPENGL_NO_ERROR_ARB: Int32 = 0x31B3_i32

pub const WGL_NUMBER_PIXEL_FORMATS_ARB: Int32 = 0x2000_i32
pub const WGL_DRAW_TO_WINDOW_ARB: Int32 = 0x2001_i32
pub const WGL_ACCELERATION_ARB: Int32 = 0x2003_i32
pub const WGL_SUPPORT_OPENGL_ARB: Int32 = 0x2010_i32
pub const WGL_DOUBLE_BUFFER_ARB: Int32 = 0x2011_i32
pub const WGL_PIXEL_TYPE_ARB: Int32 = 0x2013_i32
pub const WGL_COLOR_BITS_ARB: Int32 = 0x2014_i32
pub const WGL_RED_BITS_ARB: Int32 = 0x2015_i32
pub const WGL_GREEN_BITS_ARB: Int32 = 0x2017_i32
pub const WGL_BLUE_BITS_ARB: Int32 = 0x2019_i32
pub const WGL_ALPHA_BITS_ARB: Int32 = 0x201B_i32
pub const WGL_DEPTH_BITS_ARB: Int32 = 0x2022_i32
pub const WGL_STENCIL_BITS_ARB: Int32 = 0x2023_i32
pub const WGL_FULL_ACCELERATION_ARB: Int32 = 0x2027_i32
pub const WGL_TYPE_RGBA_ARB: Int32 = 0x202B_i32
pub const WGL_TYPE_RGBA_FLOAT_ARB: Int32 = 0x21A0_i32
pub const WGL_SAMPLE_BUFFERS_ARB: Int32 = 0x2041_i32
pub const WGL_SAMPLES_ARB: Int32 = 0x2042_i32
pub const WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB: Int32 = 0x20A9_i32
pub const WGL_DRAW_TO_PBUFFER_ARB: Int32 = 0x202D_i32
pub const WGL_PBUFFER_WIDTH_ARB: Int32 = 0x2034_i32
pub const WGL_PBUFFER_HEIGHT_ARB: Int32 = 0x2035_i32

pub const WGL_ACCESS_READ_ONLY_NV: UInt32 = 0x0000_u32
pub const WGL_ACCESS_READ_WRITE_NV: UInt32 = 0x0001_u32
pub const WGL_ACCESS_WRITE_DISCARD_NV: UInt32 = 0x0002_u32

# Canonical VkFormat values
pub const VK_FORMAT_UNDEFINED: UInt32 = 0_u32
pub const VK_FORMAT_R8_UNORM: UInt32 = 9_u32
pub const VK_FORMAT_R8G8_UNORM: UInt32 = 16_u32
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = 37_u32
pub const VK_FORMAT_R8G8B8A8_SRGB: UInt32 = 43_u32
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = 44_u32
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: UInt32 = 64_u32
pub const VK_FORMAT_R16_SFLOAT: UInt32 = 76_u32
pub const VK_FORMAT_R16G16_SFLOAT: UInt32 = 83_u32
pub const VK_FORMAT_R16G16B16A16_SFLOAT: UInt32 = 97_u32
pub const VK_FORMAT_R32_UINT: UInt32 = 98_u32
pub const VK_FORMAT_R32_SFLOAT: UInt32 = 100_u32
pub const VK_FORMAT_R32G32_SFLOAT: UInt32 = 103_u32
pub const VK_FORMAT_R32G32B32A32_UINT: UInt32 = 107_u32
pub const VK_FORMAT_R32G32B32A32_SFLOAT: UInt32 = 109_u32
pub const VK_FORMAT_B10G11R11_UFLOAT_PACK32: UInt32 = 122_u32
pub const VK_FORMAT_D16_UNORM: UInt32 = 124_u32
pub const VK_FORMAT_D32_SFLOAT: UInt32 = 126_u32
pub const VK_FORMAT_D24_UNORM_S8_UINT: UInt32 = 129_u32
pub const VK_FORMAT_D32_SFLOAT_S8_UINT: UInt32 = 130_u32
pub const VK_FORMAT_BC1_RGBA_UNORM_BLOCK: UInt32 = 133_u32
pub const VK_FORMAT_BC2_UNORM_BLOCK: UInt32 = 135_u32
pub const VK_FORMAT_BC3_UNORM_BLOCK: UInt32 = 137_u32
pub const VK_FORMAT_BC7_UNORM_BLOCK: UInt32 = 145_u32
pub const VK_FORMAT_BC7_SRGB_BLOCK: UInt32 = 146_u32

# ============================================================================
# 2. Formally Verified GL -> Vulkan Translation & Geometry Arithmetic Kernels
# ============================================================================

# Total OpenGL internal format -> Vulkan VkFormat mapping (RGB8 promotes to RGBA8_UNORM).
pub verified total def gl_internal_format_to_vk(gl_fmt: UInt32) -> res: UInt32
  ensures (gl_fmt == 0x8058_u32 ==> res == 37_u32)
  ensures (gl_fmt == 0x8C43_u32 ==> res == 43_u32)
  ensures (gl_fmt == 0x88F0_u32 ==> res == 129_u32)
  ensures (gl_fmt == 0x8CAD_u32 ==> res == 130_u32)

  if gl_fmt == GL_R8
    VK_FORMAT_R8_UNORM
  elsif gl_fmt == GL_RG8
    VK_FORMAT_R8G8_UNORM
  elsif gl_fmt == GL_RGB8 || gl_fmt == GL_RGBA8
    VK_FORMAT_R8G8B8A8_UNORM
  elsif gl_fmt == GL_SRGB8_ALPHA8
    VK_FORMAT_R8G8B8A8_SRGB
  elsif gl_fmt == GL_R16F
    VK_FORMAT_R16_SFLOAT
  elsif gl_fmt == GL_RG16F
    VK_FORMAT_R16G16_SFLOAT
  elsif gl_fmt == GL_RGBA16F
    VK_FORMAT_R16G16B16A16_SFLOAT
  elsif gl_fmt == GL_R32F
    VK_FORMAT_R32_SFLOAT
  elsif gl_fmt == GL_RG32F
    VK_FORMAT_R32G32_SFLOAT
  elsif gl_fmt == GL_RGBA32F
    VK_FORMAT_R32G32B32A32_SFLOAT
  elsif gl_fmt == GL_R11F_G11F_B10F
    VK_FORMAT_B10G11R11_UFLOAT_PACK32
  elsif gl_fmt == GL_RGB10_A2
    VK_FORMAT_A2B10G10R10_UNORM_PACK32
  elsif gl_fmt == GL_R32UI
    VK_FORMAT_R32_UINT
  elsif gl_fmt == GL_RGBA32UI
    VK_FORMAT_R32G32B32A32_UINT
  elsif gl_fmt == GL_DEPTH_COMPONENT16
    VK_FORMAT_D16_UNORM
  elsif gl_fmt == GL_DEPTH_COMPONENT24 || gl_fmt == GL_DEPTH24_STENCIL8
    VK_FORMAT_D24_UNORM_S8_UINT
  elsif gl_fmt == GL_DEPTH_COMPONENT32F
    VK_FORMAT_D32_SFLOAT
  elsif gl_fmt == GL_DEPTH32F_STENCIL8
    VK_FORMAT_D32_SFLOAT_S8_UINT
  elsif gl_fmt == GL_COMPRESSED_RGBA_S3TC_DXT1_EXT
    VK_FORMAT_BC1_RGBA_UNORM_BLOCK
  elsif gl_fmt == GL_COMPRESSED_RGBA_S3TC_DXT3_EXT
    VK_FORMAT_BC2_UNORM_BLOCK
  elsif gl_fmt == GL_COMPRESSED_RGBA_S3TC_DXT5_EXT
    VK_FORMAT_BC3_UNORM_BLOCK
  elsif gl_fmt == GL_COMPRESSED_RGBA_BPTC_UNORM
    VK_FORMAT_BC7_UNORM_BLOCK
  elsif gl_fmt == GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM
    VK_FORMAT_BC7_SRGB_BLOCK
  else
    VK_FORMAT_UNDEFINED
  end
end

# Overflow-free GL pixel unpack/pack row stride calculation honoring GL_UNPACK_ALIGNMENT (1|2|4|8).
pub verified total def gl_pixel_row_stride(
  width: UInt64,
  row_length: UInt64,
  bytes_per_pixel: UInt64,
  alignment: UInt64
) -> res: UInt64
  requires width <= 16384_u64 && row_length <= 16384_u64
  requires bytes_per_pixel >= 1_u64 && bytes_per_pixel <= 16_u64
  requires alignment == 1_u64 || alignment == 2_u64 || alignment == 4_u64 || alignment == 8_u64
  ensures  (res % alignment) == 0_u64
  ensures  res >= (if row_length > 0_u64 then row_length else width end) * bytes_per_pixel
  ensures  res <= 262152_u64

  eff_w = if row_length > 0_u64 then row_length else width end
  raw = eff_w * bytes_per_pixel
  if alignment == 1_u64
    raw
  elsif alignment == 2_u64
    ((raw + 1_u64) / 2_u64) * 2_u64
  elsif alignment == 4_u64
    ((raw + 3_u64) / 4_u64) * 4_u64
  else
    ((raw + 7_u64) / 8_u64) * 8_u64
  end
end

# Overflow-free VBO/EBO/UBO/SSBO/PBO sub-range validation.
pub verified total def gl_buffer_range_valid?(
  buf_size: UInt64,
  offset: UInt64,
  length: UInt64
) -> res: Bool
  ensures res == (offset <= buf_size && length <= buf_size - offset)

  offset <= buf_size && length <= buf_size - offset
end

# Default-FBO Vulkan negative-viewport Y-flip origin proof:
# Vulkan viewport y_vk = fbo_height - vp_y when using negative height (-vp_h),
# or standard non-flipped y_vk = vp_y for user FBOs.
pub verified total def gl_yflip_viewport_y(
  is_default_fbo: Bool,
  fbo_height: Int64,
  vp_y: Int64
) -> res: Int64
  requires fbo_height >= 0 && fbo_height <= 16384
  requires vp_y >= -16384 && vp_y <= 16384
  ensures  (is_default_fbo ==> res == fbo_height - vp_y)
  ensures  (!is_default_fbo ==> res == vp_y)

  if is_default_fbo
    fbo_height - vp_y
  else
    vp_y
  end
end

# Proves default-FBO negative viewport height negates positive GL height cleanly.
pub verified total def gl_yflip_viewport_h(
  is_default_fbo: Bool,
  vp_h: Int64
) -> res: Int64
  requires vp_h >= 0 && vp_h <= 16384
  ensures  (is_default_fbo ==> res == 0 - vp_h)
  ensures  (!is_default_fbo ==> res == vp_h)

  if is_default_fbo
    0 - vp_h
  else
    vp_h
  end
end

# Non-drop glMemoryBarrier -> Vulkan VkAccessFlags2 translation proof:
# ANY non-zero OpenGL barrier bitmask strictly produces a non-zero Vulkan access mask!
pub verified total def gl_barrier_to_vk_access(gl_barriers: UInt32) -> res: UInt64
  ensures (gl_barriers == 0_u32 ==> res == 0_u64)
  ensures (gl_barriers != 0_u32 ==> res != 0_u64)

  return 0_u64 if gl_barriers == 0_u32
  acc: UInt64 = 0_u64
  if (gl_barriers & GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000004_u64 # VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT
  end
  if (gl_barriers & GL_ELEMENT_ARRAY_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000002_u64 # VK_ACCESS_2_INDEX_READ_BIT
  end
  if (gl_barriers & GL_UNIFORM_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000008_u64 # VK_ACCESS_2_UNIFORM_READ_BIT
  end
  if (gl_barriers & GL_TEXTURE_FETCH_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000020_u64 # VK_ACCESS_2_SHADER_READ_BIT
  end
  if (gl_barriers & (GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT | GL_ATOMIC_COUNTER_BARRIER_BIT)) != 0_u32
    acc = acc | 0x00000060_u64 # VK_ACCESS_2_SHADER_READ_BIT | SHADER_WRITE_BIT
  end
  if (gl_barriers & GL_COMMAND_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000001_u64 # VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
  end
  if (gl_barriers & (GL_PIXEL_BUFFER_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT)) != 0_u32
    acc = acc | 0x00001800_u64 # VK_ACCESS_2_TRANSFER_READ_BIT | TRANSFER_WRITE_BIT
  end
  if (gl_barriers & GL_FRAMEBUFFER_BARRIER_BIT) != 0_u32
    acc = acc | 0x00000780_u64 # COLOR + DEPTH_STENCIL READ/WRITE
  end
  if (gl_barriers & GL_TRANSFORM_FEEDBACK_BARRIER_BIT) != 0_u32
    acc = acc | 0x02000000_u64 # VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT
  end
  if (gl_barriers & GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT) != 0_u32
    acc = acc | 0x00006000_u64 # HOST_READ | HOST_WRITE
  end
  if acc == 0_u64
    # Fallback for any unknown future barrier bits: full memory read/write barrier (never drop!)
    0x00018000_u64 # VK_ACCESS_2_MEMORY_READ_BIT | MEMORY_WRITE_BIT
  else
    acc
  end
end

# Translates ARB_clip_control depth mode into VK_EXT_depth_clip_control boolean.
pub verified total def gl_clip_control_neg_one?(depth_mode: UInt32) -> res: Bool
  ensures (depth_mode == 0x935F_u32 ==> res == false)
  ensures (depth_mode != 0x935F_u32 ==> res == true)

  depth_mode != GL_ZERO_TO_ONE
end

# Maps GL primitive mode to Vulkan VkPrimitiveTopology (QUADS/POLYGON return TRIANGLE_LIST for CPU triangulation).
pub verified total def gl_mode_to_vk_topology(gl_mode: UInt32) -> res: UInt32
  ensures res <= 10_u32

  if gl_mode == GL_POINTS
    0_u32 # VK_PRIMITIVE_TOPOLOGY_POINT_LIST
  elsif gl_mode == GL_LINES
    1_u32 # VK_PRIMITIVE_TOPOLOGY_LINE_LIST
  elsif gl_mode == GL_LINE_STRIP || gl_mode == GL_LINE_LOOP
    2_u32 # VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
  elsif gl_mode == GL_TRIANGLES || gl_mode == GL_QUADS || gl_mode == GL_QUAD_STRIP || gl_mode == GL_POLYGON
    3_u32 # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
  elsif gl_mode == GL_TRIANGLE_STRIP
    4_u32 # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
  elsif gl_mode == GL_TRIANGLE_FAN
    5_u32 # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN
  elsif gl_mode == GL_LINES_ADJACENCY
    6_u32 # VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
  elsif gl_mode == GL_LINE_STRIP_ADJACENCY
    7_u32 # VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
  elsif gl_mode == GL_TRIANGLES_ADJACENCY
    8_u32 # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY
  elsif gl_mode == GL_TRIANGLE_STRIP_ADJACENCY
    9_u32 # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY
  elsif gl_mode == GL_PATCHES
    10_u32 # VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
  else
    3_u32
  end
end
