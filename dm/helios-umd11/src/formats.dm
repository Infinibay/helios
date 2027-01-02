# Helios UMD11 — Exhaustive DXGI_FORMAT <-> VkFormat Matrix & Subresource Arithmetic (`no_alloc`)
# Owns:    Tier 0 (DWM) + Tier 1 (ANGLE/WebGL2/Skia/BC1-BC7/NV12/P010) format translation,
#          0-RTT CheckFormatSupport, MSAA quality levels, and verified subresource/pitch proofs
# Flow:    ddi_device_t0 / ddi_device_t1_t2 / state_machine -> formats
# Safety:  100% no_alloc; total format map and overflow-free BC1-BC7 block pitch proofs

module HeliosUmd11Formats
no_alloc

# ============================================================================
# 1. DXGI_FORMAT Constants (Tier 0 DWM + Tier 1 ANGLE/WebGL2/BC1-7/NV12/P010)
# ============================================================================

pub const DXGI_FORMAT_UNKNOWN: UInt32 = 0_u32
pub const DXGI_FORMAT_R32G32B32A32_TYPELESS: UInt32 = 1_u32
pub const DXGI_FORMAT_R32G32B32A32_FLOAT: UInt32 = 2_u32
pub const DXGI_FORMAT_R32G32B32A32_UINT: UInt32 = 3_u32
pub const DXGI_FORMAT_R32G32B32A32_SINT: UInt32 = 4_u32
pub const DXGI_FORMAT_R32G32B32_TYPELESS: UInt32 = 5_u32
pub const DXGI_FORMAT_R32G32B32_FLOAT: UInt32 = 6_u32
pub const DXGI_FORMAT_R32G32B32_UINT: UInt32 = 7_u32
pub const DXGI_FORMAT_R32G32B32_SINT: UInt32 = 8_u32
pub const DXGI_FORMAT_R16G16B16A16_TYPELESS: UInt32 = 9_u32
pub const DXGI_FORMAT_R16G16B16A16_FLOAT: UInt32 = 10_u32
pub const DXGI_FORMAT_R16G16B16A16_UNORM: UInt32 = 11_u32
pub const DXGI_FORMAT_R16G16B16A16_UINT: UInt32 = 12_u32
pub const DXGI_FORMAT_R16G16B16A16_SNORM: UInt32 = 13_u32
pub const DXGI_FORMAT_R16G16B16A16_SINT: UInt32 = 14_u32
pub const DXGI_FORMAT_R32G32_TYPELESS: UInt32 = 15_u32
pub const DXGI_FORMAT_R32G32_FLOAT: UInt32 = 16_u32
pub const DXGI_FORMAT_R32G32_UINT: UInt32 = 17_u32
pub const DXGI_FORMAT_R32G32_SINT: UInt32 = 18_u32
pub const DXGI_FORMAT_R32G8X24_TYPELESS: UInt32 = 19_u32
pub const DXGI_FORMAT_D32_FLOAT_S8X24_UINT: UInt32 = 20_u32
pub const DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: UInt32 = 21_u32
pub const DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: UInt32 = 22_u32
pub const DXGI_FORMAT_R10G10B10A2_TYPELESS: UInt32 = 23_u32
pub const DXGI_FORMAT_R10G10B10A2_UNORM: UInt32 = 24_u32
pub const DXGI_FORMAT_R10G10B10A2_UINT: UInt32 = 25_u32
pub const DXGI_FORMAT_R11G11B10_FLOAT: UInt32 = 26_u32
pub const DXGI_FORMAT_R8G8B8A8_TYPELESS: UInt32 = 27_u32
pub const DXGI_FORMAT_R8G8B8A8_UNORM: UInt32 = 28_u32
pub const DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: UInt32 = 29_u32
pub const DXGI_FORMAT_R8G8B8A8_UINT: UInt32 = 30_u32
pub const DXGI_FORMAT_R8G8B8A8_SNORM: UInt32 = 31_u32
pub const DXGI_FORMAT_R8G8B8A8_SINT: UInt32 = 32_u32
pub const DXGI_FORMAT_R16G16_TYPELESS: UInt32 = 33_u32
pub const DXGI_FORMAT_R16G16_FLOAT: UInt32 = 34_u32
pub const DXGI_FORMAT_R16G16_UNORM: UInt32 = 35_u32
pub const DXGI_FORMAT_R16G16_UINT: UInt32 = 36_u32
pub const DXGI_FORMAT_R16G16_SNORM: UInt32 = 37_u32
pub const DXGI_FORMAT_R16G16_SINT: UInt32 = 38_u32
pub const DXGI_FORMAT_R32_TYPELESS: UInt32 = 39_u32
pub const DXGI_FORMAT_D32_FLOAT: UInt32 = 40_u32
pub const DXGI_FORMAT_R32_FLOAT: UInt32 = 41_u32
pub const DXGI_FORMAT_R32_UINT: UInt32 = 42_u32
pub const DXGI_FORMAT_R32_SINT: UInt32 = 43_u32
pub const DXGI_FORMAT_R24G8_TYPELESS: UInt32 = 44_u32
pub const DXGI_FORMAT_D24_UNORM_S8_UINT: UInt32 = 45_u32
pub const DXGI_FORMAT_R24_UNORM_X8_TYPELESS: UInt32 = 46_u32
pub const DXGI_FORMAT_X24_TYPELESS_G8_UINT: UInt32 = 47_u32
pub const DXGI_FORMAT_R8G8_TYPELESS: UInt32 = 48_u32
pub const DXGI_FORMAT_R8G8_UNORM: UInt32 = 49_u32
pub const DXGI_FORMAT_R8G8_UINT: UInt32 = 50_u32
pub const DXGI_FORMAT_R8G8_SNORM: UInt32 = 51_u32
pub const DXGI_FORMAT_R8G8_SINT: UInt32 = 52_u32
pub const DXGI_FORMAT_R16_TYPELESS: UInt32 = 53_u32
pub const DXGI_FORMAT_R16_FLOAT: UInt32 = 54_u32
pub const DXGI_FORMAT_D16_UNORM: UInt32 = 55_u32
pub const DXGI_FORMAT_R16_UNORM: UInt32 = 56_u32
pub const DXGI_FORMAT_R16_UINT: UInt32 = 57_u32
pub const DXGI_FORMAT_R16_SNORM: UInt32 = 58_u32
pub const DXGI_FORMAT_R16_SINT: UInt32 = 59_u32
pub const DXGI_FORMAT_R8_TYPELESS: UInt32 = 60_u32
pub const DXGI_FORMAT_R8_UNORM: UInt32 = 61_u32
pub const DXGI_FORMAT_R8_UINT: UInt32 = 62_u32
pub const DXGI_FORMAT_R8_SNORM: UInt32 = 63_u32
pub const DXGI_FORMAT_R8_SINT: UInt32 = 64_u32
pub const DXGI_FORMAT_A8_UNORM: UInt32 = 65_u32
pub const DXGI_FORMAT_R9G9B9E5_SHAREDEXP: UInt32 = 67_u32
pub const DXGI_FORMAT_BC1_TYPELESS: UInt32 = 70_u32
pub const DXGI_FORMAT_BC1_UNORM: UInt32 = 71_u32
pub const DXGI_FORMAT_BC1_UNORM_SRGB: UInt32 = 72_u32
pub const DXGI_FORMAT_BC2_TYPELESS: UInt32 = 73_u32
pub const DXGI_FORMAT_BC2_UNORM: UInt32 = 74_u32
pub const DXGI_FORMAT_BC2_UNORM_SRGB: UInt32 = 75_u32
pub const DXGI_FORMAT_BC3_TYPELESS: UInt32 = 76_u32
pub const DXGI_FORMAT_BC3_UNORM: UInt32 = 77_u32
pub const DXGI_FORMAT_BC3_UNORM_SRGB: UInt32 = 78_u32
pub const DXGI_FORMAT_BC4_TYPELESS: UInt32 = 79_u32
pub const DXGI_FORMAT_BC4_UNORM: UInt32 = 80_u32
pub const DXGI_FORMAT_BC4_SNORM: UInt32 = 81_u32
pub const DXGI_FORMAT_BC5_TYPELESS: UInt32 = 82_u32
pub const DXGI_FORMAT_BC5_UNORM: UInt32 = 83_u32
pub const DXGI_FORMAT_BC5_SNORM: UInt32 = 84_u32
pub const DXGI_FORMAT_B5G6R5_UNORM: UInt32 = 85_u32
pub const DXGI_FORMAT_B5G5R5A1_UNORM: UInt32 = 86_u32
pub const DXGI_FORMAT_B8G8R8A8_UNORM: UInt32 = 87_u32
pub const DXGI_FORMAT_B8G8R8X8_UNORM: UInt32 = 88_u32
pub const DXGI_FORMAT_B8G8R8A8_TYPELESS: UInt32 = 90_u32
pub const DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: UInt32 = 91_u32
pub const DXGI_FORMAT_B8G8R8X8_TYPELESS: UInt32 = 92_u32
pub const DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: UInt32 = 93_u32
pub const DXGI_FORMAT_BC6H_TYPELESS: UInt32 = 94_u32
pub const DXGI_FORMAT_BC6H_UF16: UInt32 = 95_u32
pub const DXGI_FORMAT_BC6H_SF16: UInt32 = 96_u32
pub const DXGI_FORMAT_BC7_TYPELESS: UInt32 = 97_u32
pub const DXGI_FORMAT_BC7_UNORM: UInt32 = 98_u32
pub const DXGI_FORMAT_BC7_UNORM_SRGB: UInt32 = 99_u32
pub const DXGI_FORMAT_NV12: UInt32 = 103_u32
pub const DXGI_FORMAT_P010: UInt32 = 104_u32
pub const DXGI_FORMAT_B4G4R4A4_UNORM: UInt32 = 115_u32

# ============================================================================
# 2. Vulkan VkFormat Constants (exact Vulkan 1.3 specification values)
# ============================================================================

pub const VK_FORMAT_UNDEFINED: UInt32 = 0_u32
pub const VK_FORMAT_R4G4B4A4_UNORM_PACK16: UInt32 = 2_u32
pub const VK_FORMAT_B4G4R4A4_UNORM_PACK16: UInt32 = 3_u32
pub const VK_FORMAT_R5G6B5_UNORM_PACK16: UInt32 = 4_u32
pub const VK_FORMAT_B5G6R5_UNORM_PACK16: UInt32 = 5_u32
pub const VK_FORMAT_A1R5G5B5_UNORM_PACK16: UInt32 = 8_u32
pub const VK_FORMAT_R8_UNORM: UInt32 = 9_u32
pub const VK_FORMAT_R8_SNORM: UInt32 = 10_u32
pub const VK_FORMAT_R8_UINT: UInt32 = 13_u32
pub const VK_FORMAT_R8_SINT: UInt32 = 14_u32
pub const VK_FORMAT_R8G8_UNORM: UInt32 = 16_u32
pub const VK_FORMAT_R8G8_SNORM: UInt32 = 17_u32
pub const VK_FORMAT_R8G8_UINT: UInt32 = 20_u32
pub const VK_FORMAT_R8G8_SINT: UInt32 = 21_u32
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = 37_u32
pub const VK_FORMAT_R8G8B8A8_SNORM: UInt32 = 38_u32
pub const VK_FORMAT_R8G8B8A8_UINT: UInt32 = 41_u32
pub const VK_FORMAT_R8G8B8A8_SINT: UInt32 = 42_u32
pub const VK_FORMAT_R8G8B8A8_SRGB: UInt32 = 43_u32
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = 44_u32
pub const VK_FORMAT_B8G8R8A8_SRGB: UInt32 = 50_u32
pub const VK_FORMAT_A2B10G10R10_UNORM_PACK32: UInt32 = 64_u32
pub const VK_FORMAT_A2B10G10R10_UINT_PACK32: UInt32 = 68_u32
pub const VK_FORMAT_R16_UNORM: UInt32 = 70_u32
pub const VK_FORMAT_R16_SNORM: UInt32 = 71_u32
pub const VK_FORMAT_R16_UINT: UInt32 = 74_u32
pub const VK_FORMAT_R16_SINT: UInt32 = 75_u32
pub const VK_FORMAT_R16_SFLOAT: UInt32 = 76_u32
pub const VK_FORMAT_R16G16_UNORM: UInt32 = 77_u32
pub const VK_FORMAT_R16G16_SNORM: UInt32 = 78_u32
pub const VK_FORMAT_R16G16_UINT: UInt32 = 81_u32
pub const VK_FORMAT_R16G16_SINT: UInt32 = 82_u32
pub const VK_FORMAT_R16G16_SFLOAT: UInt32 = 83_u32
pub const VK_FORMAT_R16G16B16A16_UNORM: UInt32 = 91_u32
pub const VK_FORMAT_R16G16B16A16_SNORM: UInt32 = 92_u32
pub const VK_FORMAT_R16G16B16A16_UINT: UInt32 = 95_u32
pub const VK_FORMAT_R16G16B16A16_SINT: UInt32 = 96_u32
pub const VK_FORMAT_R16G16B16A16_SFLOAT: UInt32 = 97_u32
pub const VK_FORMAT_R32_UINT: UInt32 = 98_u32
pub const VK_FORMAT_R32_SINT: UInt32 = 99_u32
pub const VK_FORMAT_R32_SFLOAT: UInt32 = 100_u32
pub const VK_FORMAT_R32G32_UINT: UInt32 = 101_u32
pub const VK_FORMAT_R32G32_SINT: UInt32 = 102_u32
pub const VK_FORMAT_R32G32_SFLOAT: UInt32 = 103_u32
pub const VK_FORMAT_R32G32B32_UINT: UInt32 = 104_u32
pub const VK_FORMAT_R32G32B32_SINT: UInt32 = 105_u32
pub const VK_FORMAT_R32G32B32_SFLOAT: UInt32 = 106_u32
pub const VK_FORMAT_R32G32B32A32_UINT: UInt32 = 107_u32
pub const VK_FORMAT_R32G32B32A32_SINT: UInt32 = 108_u32
pub const VK_FORMAT_R32G32B32A32_SFLOAT: UInt32 = 109_u32
pub const VK_FORMAT_B10G11R11_UFLOAT_PACK32: UInt32 = 122_u32
pub const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: UInt32 = 123_u32
pub const VK_FORMAT_D16_UNORM: UInt32 = 124_u32
pub const VK_FORMAT_D32_SFLOAT: UInt32 = 126_u32
pub const VK_FORMAT_D24_UNORM_S8_UINT: UInt32 = 129_u32
pub const VK_FORMAT_D32_SFLOAT_S8_UINT: UInt32 = 130_u32
pub const VK_FORMAT_BC1_RGBA_UNORM_BLOCK: UInt32 = 133_u32
pub const VK_FORMAT_BC1_RGBA_SRGB_BLOCK: UInt32 = 134_u32
pub const VK_FORMAT_BC2_UNORM_BLOCK: UInt32 = 135_u32
pub const VK_FORMAT_BC2_SRGB_BLOCK: UInt32 = 136_u32
pub const VK_FORMAT_BC3_UNORM_BLOCK: UInt32 = 137_u32
pub const VK_FORMAT_BC3_SRGB_BLOCK: UInt32 = 138_u32
pub const VK_FORMAT_BC4_UNORM_BLOCK: UInt32 = 139_u32
pub const VK_FORMAT_BC4_SNORM_BLOCK: UInt32 = 140_u32
pub const VK_FORMAT_BC5_UNORM_BLOCK: UInt32 = 141_u32
pub const VK_FORMAT_BC5_SNORM_BLOCK: UInt32 = 142_u32
pub const VK_FORMAT_BC6H_UFLOAT_BLOCK: UInt32 = 143_u32
pub const VK_FORMAT_BC6H_SFLOAT_BLOCK: UInt32 = 144_u32
pub const VK_FORMAT_BC7_UNORM_BLOCK: UInt32 = 145_u32
pub const VK_FORMAT_BC7_SRGB_BLOCK: UInt32 = 146_u32
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: UInt32 = 1000156003_u32
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: UInt32 = 1000156013_u32

# Exact WDK D3D10/D3D11.1/WDDM2.0 FORMAT_SUPPORT flags (d3d10umddi.h)
pub const D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE: UInt32 = 0x0000_0001_u32
pub const D3D10_DDI_FORMAT_SUPPORT_RENDERTARGET: UInt32 = 0x0000_0002_u32
pub const D3D10_DDI_FORMAT_SUPPORT_BLENDABLE: UInt32 = 0x0000_0004_u32
pub const D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET: UInt32 = 0x0000_0008_u32
pub const D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD: UInt32 = 0x0000_0010_u32
pub const D3D11_1DDI_FORMAT_SUPPORT_VERTEX_BUFFER: UInt32 = 0x0000_0100_u32
pub const D3D11_1DDI_FORMAT_SUPPORT_UAV_WRITES: UInt32 = 0x0000_0200_u32
pub const D3D11_1DDI_FORMAT_SUPPORT_BUFFER: UInt32 = 0x0000_0400_u32
pub const D3D11_1DDI_FORMAT_SUPPORT_OUTPUT_MERGER_LOGIC_OP: UInt32 = 0x0000_2000_u32
pub const D3D11_DDI_FORMAT_SUPPORT_SHADER_GATHER: UInt32 = 0x0000_4000_u32
pub const D3D11_DDI_FORMAT_SUPPORT_TYPED_UAV: UInt32 = 0x0002_0200_u32  # UAV_WRITES | WDDM2_0 UAV_READS
pub const D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED: UInt32 = 0x8000_0000_u32

# ============================================================================
# 3. Formally Verified Total Format Translation & Properties (dm verify)
# ============================================================================

# Vulkan VkComponentSwizzle enum values
pub const VK_COMPONENT_SWIZZLE_IDENTITY: Int32 = 0_i32
pub const VK_COMPONENT_SWIZZLE_ZERO: Int32 = 1_i32
pub const VK_COMPONENT_SWIZZLE_ONE: Int32 = 2_i32
pub const VK_COMPONENT_SWIZZLE_R: Int32 = 3_i32

pub verified total def dxgi_format_a8_swizzle_needed?(fmt: UInt32) -> res: Bool
  ensures res == (fmt == 65_u32)

  fmt == DXGI_FORMAT_A8_UNORM
end

# DXGI_FORMAT_A8_UNORM RTV emulation on VK_FORMAT_R8_UNORM:
# Remaps destination-alpha blend factors (DST_ALPHA=8 -> DST_COLOR=4, ONE_MINUS_DST_ALPHA=9 -> ONE_MINUS_DST_COLOR=5)
# and SRC_ALPHA_SATURATE (14 -> ONE=1 for alpha channel) so R8_UNORM stores exact D3D11 alpha-channel blending!
pub verified total def a8_rt_blend_factor_to_r8(vk_factor: UInt32) -> res: UInt32
  ensures (vk_factor == 8_u32 ==> res == 4_u32)
  ensures (vk_factor == 9_u32 ==> res == 5_u32)
  ensures (vk_factor == 14_u32 ==> res == 1_u32)

  if vk_factor == 8_u32
    4_u32
  else
    if vk_factor == 9_u32
      5_u32
    else
      if vk_factor == 14_u32
        1_u32
      else
        vk_factor
      end
    end
  end
end

# Maps D3D11 RenderTargetWriteMask ALPHA bit (bit 3, value 8) to Vulkan R8_UNORM colorWriteMask (0xF or 0).
pub verified total def a8_rt_write_mask_to_r8(d3d_write_mask: UInt32) -> res: UInt32
  ensures res == 0_u32 || res == 15_u32
  ensures (d3d_write_mask == 8_u32 || d3d_write_mask == 15_u32 ==> res == 15_u32)
  ensures (d3d_write_mask == 0_u32 || d3d_write_mask == 7_u32 ==> res == 0_u32)

  if ((d3d_write_mask / 8_u32) % 2_u32) != 0_u32
    15_u32
  else
    0_u32
  end
end

# Exact DXBC ISGN D3D_REGISTER_COMPONENT_TYPE for a Vulkan vertex attribute format:
#   1 = COMP_UINT32 (VK_FORMAT_*_UINT)
#   2 = COMP_SINT32 (VK_FORMAT_*_SINT — critical for Direct2D/DirectWrite glyph VS R16G16_SINT/R32G32_SINT!)
#   3 = COMP_FLOAT32 (all FLOAT/UNORM/SNORM formats)
pub verified total def vk_format_vertex_comp_type(vk_fmt: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 3_u32
  ensures (vk_fmt == 82_u32 || vk_fmt == 102_u32 ==> res == 2_u32)
  ensures (vk_fmt == 81_u32 || vk_fmt == 101_u32 ==> res == 1_u32)
  ensures (vk_fmt == 103_u32 || vk_fmt == 109_u32 ==> res == 3_u32)

  if vk_fmt == 13_u32 || vk_fmt == 20_u32 || vk_fmt == 41_u32 || vk_fmt == 68_u32 ||
     vk_fmt == 74_u32 || vk_fmt == 81_u32 || vk_fmt == 95_u32 || vk_fmt == 98_u32 ||
     vk_fmt == 101_u32 || vk_fmt == 104_u32 || vk_fmt == 107_u32
    1_u32
  else
    if vk_fmt == 14_u32 || vk_fmt == 21_u32 || vk_fmt == 42_u32 || vk_fmt == 75_u32 ||
       vk_fmt == 82_u32 || vk_fmt == 96_u32 || vk_fmt == 99_u32 || vk_fmt == 102_u32 ||
       vk_fmt == 105_u32 || vk_fmt == 108_u32
      2_u32
    else
      3_u32
    end
  end
end

pub verified total def dxgi_format_xrgb_alpha_one_needed?(fmt: UInt32) -> res: Bool
  ensures res == (fmt == 88_u32 || fmt == 93_u32)

  fmt == DXGI_FORMAT_B8G8R8X8_UNORM || fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
end

# SRV (view_kind == 2) RGB component swizzle: A8_UNORM -> ZERO (1), all other formats/views -> IDENTITY (0).
# Guarantees RTV (kind == 1) and DSV (kind == 3) always keep identity swizzle (Vulkan VUID-06129).
pub verified total def dxgi_view_swizzle_rgb(view_kind: UInt32, fmt: UInt32) -> res: Int32
  ensures (view_kind != 2_u32 ==> res == 0_i32)
  ensures (view_kind == 2_u32 && fmt == 65_u32 ==> res == 1_i32)
  ensures (view_kind == 2_u32 && fmt != 65_u32 ==> res == 0_i32)

  if view_kind == 2_u32 && fmt == 65_u32
    VK_COMPONENT_SWIZZLE_ZERO
  else
    VK_COMPONENT_SWIZZLE_IDENTITY
  end
end

# SRV (view_kind == 2) Alpha component swizzle:
#   - A8_UNORM (65) mapped to VK_FORMAT_R8_UNORM -> R (3) so DirectWrite glyph masks sample coverage in .a
#   - B8G8R8X8_UNORM (88) / SRGB (93) -> ONE (2) so XRGB surfaces with X=0x00 sample opaque alpha=1.0
#   - RTV (kind == 1) / DSV (kind == 3) / all other formats -> IDENTITY (0) (Vulkan VUID-06129).
pub verified total def dxgi_view_swizzle_a(view_kind: UInt32, fmt: UInt32) -> res: Int32
  ensures (view_kind != 2_u32 ==> res == 0_i32)
  ensures (view_kind == 2_u32 && fmt == 65_u32 ==> res == 3_i32)
  ensures (view_kind == 2_u32 && (fmt == 88_u32 || fmt == 93_u32) ==> res == 2_i32)

  if view_kind == 2_u32
    if fmt == 65_u32
      VK_COMPONENT_SWIZZLE_R
    else
      if fmt == 88_u32 || fmt == 93_u32
        VK_COMPONENT_SWIZZLE_ONE
      else
        VK_COMPONENT_SWIZZLE_IDENTITY
      end
    end
  else
    VK_COMPONENT_SWIZZLE_IDENTITY
  end
end

pub verified total def dxgi_format_is_planar_yuv?(fmt: UInt32) -> res: Bool
  ensures res == (fmt == 103_u32 || fmt == 104_u32)

  fmt == DXGI_FORMAT_NV12 || fmt == DXGI_FORMAT_P010
end

pub verified total def dxgi_format_is_bc?(fmt: UInt32) -> res: Bool
  ensures ((fmt >= 70_u32 && fmt <= 84_u32) || (fmt >= 94_u32 && fmt <= 99_u32)) ==> res == true

  (fmt >= DXGI_FORMAT_BC1_TYPELESS && fmt <= DXGI_FORMAT_BC5_SNORM) ||
  (fmt >= DXGI_FORMAT_BC6H_TYPELESS && fmt <= DXGI_FORMAT_BC7_UNORM_SRGB)
end

pub verified total def dxgi_format_is_depth_stencil?(fmt: UInt32) -> res: Bool
  ensures (fmt == 20_u32 || fmt == 40_u32 || fmt == 45_u32 || fmt == 55_u32) ==> res == true

  fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
  fmt == DXGI_FORMAT_D32_FLOAT ||
  fmt == DXGI_FORMAT_D24_UNORM_S8_UINT ||
  fmt == DXGI_FORMAT_D16_UNORM
end

pub verified total def dxgi_format_is_typeless_non_bc?(fmt: UInt32) -> res: Bool
  ensures (fmt == 1_u32 || fmt == 27_u32 || fmt == 90_u32 || fmt == 92_u32) ==> res == true
  ensures (fmt == 28_u32 || fmt == 87_u32) ==> res == false

  fmt == 1_u32 || fmt == 5_u32 || fmt == 9_u32 || fmt == 15_u32 || fmt == 19_u32 ||
  fmt == 23_u32 || fmt == 27_u32 || fmt == 33_u32 || fmt == 39_u32 || fmt == 44_u32 ||
  fmt == 48_u32 || fmt == 53_u32 || fmt == 60_u32 || fmt == 90_u32 || fmt == 92_u32
end

pub verified total def dxgi_format_is_ds_srv_view?(fmt: UInt32) -> res: Bool
  ensures res == (fmt == 21_u32 || fmt == 22_u32 || fmt == 46_u32 || fmt == 47_u32)

  fmt == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS ||
  fmt == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT ||
  fmt == DXGI_FORMAT_R24_UNORM_X8_TYPELESS ||
  fmt == DXGI_FORMAT_X24_TYPELESS_G8_UINT
end

# Planar YUV view mapping: NV12 plane 0 = R8_UNORM, plane 1 = R8G8_UNORM; P010 plane 0 = R16_UNORM, plane 1 = R16G16_UNORM.
pub verified total def dxgi_planar_plane_vk_format(fmt: UInt32, plane: UInt32) -> res: UInt32
  requires fmt == 103_u32 || fmt == 104_u32
  requires plane <= 1_u32
  ensures  res > 0_u32
  ensures  (fmt == 103_u32 && plane == 0_u32 ==> res == 9_u32)
  ensures  (fmt == 103_u32 && plane == 1_u32 ==> res == 16_u32)
  ensures  (fmt == 104_u32 && plane == 0_u32 ==> res == 70_u32)
  ensures  (fmt == 104_u32 && plane == 1_u32 ==> res == 77_u32)

  if fmt == DXGI_FORMAT_NV12
    if plane == 0_u32 then VK_FORMAT_R8_UNORM else VK_FORMAT_R8G8_UNORM end
  else
    if plane == 0_u32 then VK_FORMAT_R16_UNORM else VK_FORMAT_R16G16_UNORM end
  end
end

# Total DXGI_FORMAT -> VkFormat translation (returns VK_FORMAT_UNDEFINED == 0 only for unknown/unsupported)
pub def dxgi_format_to_vk(fmt: UInt32) -> UInt32
  case fmt
    when 1_u32, 2_u32 then VK_FORMAT_R32G32B32A32_SFLOAT
    when 3_u32 then VK_FORMAT_R32G32B32A32_UINT
    when 4_u32 then VK_FORMAT_R32G32B32A32_SINT
    when 5_u32, 6_u32 then VK_FORMAT_R32G32B32_SFLOAT
    when 7_u32 then VK_FORMAT_R32G32B32_UINT
    when 8_u32 then VK_FORMAT_R32G32B32_SINT
    when 9_u32, 10_u32 then VK_FORMAT_R16G16B16A16_SFLOAT
    when 11_u32 then VK_FORMAT_R16G16B16A16_UNORM
    when 12_u32 then VK_FORMAT_R16G16B16A16_UINT
    when 13_u32 then VK_FORMAT_R16G16B16A16_SNORM
    when 14_u32 then VK_FORMAT_R16G16B16A16_SINT
    when 15_u32, 16_u32 then VK_FORMAT_R32G32_SFLOAT
    when 17_u32 then VK_FORMAT_R32G32_UINT
    when 18_u32 then VK_FORMAT_R32G32_SINT
    when 19_u32, 20_u32, 21_u32, 22_u32 then VK_FORMAT_D32_SFLOAT_S8_UINT
    when 23_u32, 24_u32 then VK_FORMAT_A2B10G10R10_UNORM_PACK32
    when 25_u32 then VK_FORMAT_A2B10G10R10_UINT_PACK32
    when 26_u32 then VK_FORMAT_B10G11R11_UFLOAT_PACK32
    when 27_u32, 28_u32 then VK_FORMAT_R8G8B8A8_UNORM
    when 29_u32 then VK_FORMAT_R8G8B8A8_SRGB
    when 30_u32 then VK_FORMAT_R8G8B8A8_UINT
    when 31_u32 then VK_FORMAT_R8G8B8A8_SNORM
    when 32_u32 then VK_FORMAT_R8G8B8A8_SINT
    when 33_u32, 34_u32 then VK_FORMAT_R16G16_SFLOAT
    when 35_u32 then VK_FORMAT_R16G16_UNORM
    when 36_u32 then VK_FORMAT_R16G16_UINT
    when 37_u32 then VK_FORMAT_R16G16_SNORM
    when 38_u32 then VK_FORMAT_R16G16_SINT
    when 39_u32, 41_u32 then VK_FORMAT_R32_SFLOAT
    when 40_u32 then VK_FORMAT_D32_SFLOAT
    when 42_u32 then VK_FORMAT_R32_UINT
    when 43_u32 then VK_FORMAT_R32_SINT
    when 44_u32, 45_u32, 46_u32, 47_u32 then VK_FORMAT_D24_UNORM_S8_UINT
    when 48_u32, 49_u32 then VK_FORMAT_R8G8_UNORM
    when 50_u32 then VK_FORMAT_R8G8_UINT
    when 51_u32 then VK_FORMAT_R8G8_SNORM
    when 52_u32 then VK_FORMAT_R8G8_SINT
    when 53_u32, 54_u32 then VK_FORMAT_R16_SFLOAT
    when 55_u32 then VK_FORMAT_D16_UNORM
    when 56_u32 then VK_FORMAT_R16_UNORM
    when 57_u32 then VK_FORMAT_R16_UINT
    when 58_u32 then VK_FORMAT_R16_SNORM
    when 59_u32 then VK_FORMAT_R16_SINT
    when 60_u32, 61_u32, 65_u32 then VK_FORMAT_R8_UNORM
    when 62_u32 then VK_FORMAT_R8_UINT
    when 63_u32 then VK_FORMAT_R8_SNORM
    when 64_u32 then VK_FORMAT_R8_SINT
    when 67_u32 then VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
    when 70_u32, 71_u32 then VK_FORMAT_BC1_RGBA_UNORM_BLOCK
    when 72_u32 then VK_FORMAT_BC1_RGBA_SRGB_BLOCK
    when 73_u32, 74_u32 then VK_FORMAT_BC2_UNORM_BLOCK
    when 75_u32 then VK_FORMAT_BC2_SRGB_BLOCK
    when 76_u32, 77_u32 then VK_FORMAT_BC3_UNORM_BLOCK
    when 78_u32 then VK_FORMAT_BC3_SRGB_BLOCK
    when 79_u32, 80_u32 then VK_FORMAT_BC4_UNORM_BLOCK
    when 81_u32 then VK_FORMAT_BC4_SNORM_BLOCK
    when 82_u32, 83_u32 then VK_FORMAT_BC5_UNORM_BLOCK
    when 84_u32 then VK_FORMAT_BC5_SNORM_BLOCK
    when 85_u32 then VK_FORMAT_R5G6B5_UNORM_PACK16
    when 86_u32 then VK_FORMAT_A1R5G5B5_UNORM_PACK16
    when 87_u32, 88_u32, 90_u32, 92_u32 then VK_FORMAT_B8G8R8A8_UNORM
    when 91_u32, 93_u32 then VK_FORMAT_B8G8R8A8_SRGB
    when 94_u32, 95_u32 then VK_FORMAT_BC6H_UFLOAT_BLOCK
    when 96_u32 then VK_FORMAT_BC6H_SFLOAT_BLOCK
    when 97_u32, 98_u32 then VK_FORMAT_BC7_UNORM_BLOCK
    when 99_u32 then VK_FORMAT_BC7_SRGB_BLOCK
    when 103_u32 then VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
    when 104_u32 then VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
    when 115_u32 then VK_FORMAT_B4G4R4A4_UNORM_PACK16
    when _ then VK_FORMAT_UNDEFINED
  end
end

# Block width in texels (4 for BC1-BC7, 1 for uncompressed/planar)
pub def dxgi_format_block_dim(fmt: UInt32) -> UInt32
  if dxgi_format_is_bc?(fmt) then 4_u32 else 1_u32 end
end

# Bytes per texel or per 4x4 block (0 if unknown)
pub def dxgi_format_bytes_per_block(fmt: UInt32) -> UInt32
  case fmt
    when 1_u32, 2_u32, 3_u32, 4_u32 then 16_u32
    when 5_u32, 6_u32, 7_u32, 8_u32 then 12_u32
    when 9_u32, 10_u32, 11_u32, 12_u32, 13_u32, 14_u32 then 8_u32
    when 15_u32, 16_u32, 17_u32, 18_u32, 19_u32, 20_u32, 21_u32, 22_u32 then 8_u32
    when 23_u32, 24_u32, 25_u32, 26_u32 then 4_u32
    when 27_u32, 28_u32, 29_u32, 30_u32, 31_u32, 32_u32 then 4_u32
    when 33_u32, 34_u32, 35_u32, 36_u32, 37_u32, 38_u32 then 4_u32
    when 39_u32, 40_u32, 41_u32, 42_u32, 43_u32 then 4_u32
    when 44_u32, 45_u32, 46_u32, 47_u32 then 4_u32
    when 48_u32, 49_u32, 50_u32, 51_u32, 52_u32 then 2_u32
    when 53_u32, 54_u32, 55_u32, 56_u32, 57_u32, 58_u32, 59_u32 then 2_u32
    when 60_u32, 61_u32, 62_u32, 63_u32, 64_u32, 65_u32 then 1_u32
    when 67_u32 then 4_u32
    when 70_u32, 71_u32, 72_u32, 79_u32, 80_u32, 81_u32 then 8_u32
    when 73_u32, 74_u32, 75_u32, 76_u32, 77_u32, 78_u32, 82_u32, 83_u32, 84_u32 then 16_u32
    when 85_u32, 86_u32, 115_u32 then 2_u32
    when 87_u32, 88_u32, 90_u32, 91_u32, 92_u32, 93_u32 then 4_u32
    when 94_u32, 95_u32, 96_u32, 97_u32, 98_u32, 99_u32 then 16_u32
    when 103_u32 then 1_u32
    when 104_u32 then 2_u32
    when _ then 0_u32
  end
end

# 0-RTT CheckFormatSupport flags (matches Win11 d3d11.dll FL 11_1/11_0 validation table)
pub def check_format_support_flags(fmt: UInt32) -> UInt32
  vk = dxgi_format_to_vk(fmt)
  return D3D10_DDI_FORMAT_SUPPORT_NOT_SUPPORTED if vk == VK_FORMAT_UNDEFINED
  if dxgi_format_is_typeless_non_bc?(fmt)
    return 0_u32
  end
  if dxgi_format_is_bc?(fmt) || fmt == DXGI_FORMAT_R9G9B9E5_SHAREDEXP
    return D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE | D3D11_DDI_FORMAT_SUPPORT_SHADER_GATHER
  end
  if dxgi_format_is_planar_yuv?(fmt)
    return D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE | D3D10_DDI_FORMAT_SUPPORT_RENDERTARGET
  end
  if dxgi_format_is_ds_srv_view?(fmt)
    return D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
           D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD |
           D3D11_DDI_FORMAT_SUPPORT_SHADER_GATHER
  end
  if dxgi_format_is_depth_stencil?(fmt)
    return D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
           D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
           D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD
  end
  # Standard color formats (DWM + ANGLE + WebGL2 + Skia + IA vertex buffers)
  base = D3D10_DDI_FORMAT_SUPPORT_SHADER_SAMPLE |
         D3D10_DDI_FORMAT_SUPPORT_RENDERTARGET |
         D3D10_DDI_FORMAT_SUPPORT_BLENDABLE |
         D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET |
         D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_LOAD |
         D3D11_1DDI_FORMAT_SUPPORT_VERTEX_BUFFER |
         D3D11_1DDI_FORMAT_SUPPORT_BUFFER |
         D3D11_DDI_FORMAT_SUPPORT_SHADER_GATHER
  if fmt == DXGI_FORMAT_R8G8B8A8_UNORM || fmt == DXGI_FORMAT_R32_FLOAT ||
     fmt == DXGI_FORMAT_R32_UINT || fmt == DXGI_FORMAT_R32_SINT ||
     fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || fmt == DXGI_FORMAT_R32G32B32A32_FLOAT ||
     fmt == DXGI_FORMAT_B8G8R8A8_UNORM || fmt == DXGI_FORMAT_R8_UNORM
    base | D3D11_DDI_FORMAT_SUPPORT_TYPED_UAV
  else
    base
  end
end

# Matches d3d11.dll+0x9cd8f/0x9cda4 invariants:
# - Non-typeless formats support MSAA iff CheckFormatSupport sets MULTISAMPLE_RENDERTARGET (0x8).
# - Pure non-BC _TYPELESS parents match their MSAA-capable concrete children.
pub def dxgi_format_supports_msaa?(fmt: UInt32) -> Bool
  return false if dxgi_format_to_vk(fmt) == VK_FORMAT_UNDEFINED
  return true if dxgi_format_is_typeless_non_bc?(fmt)
  (check_format_support_flags(fmt) & D3D10_DDI_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET) != 0_u32
end

pub verified total def multisample_quality_levels(sample_count: UInt32, format_supported: Bool) -> res: UInt32
  ensures (!format_supported ==> res == 0_u32)
  ensures (sample_count == 1_u32 && format_supported ==> res == 1_u32)
  ensures ((sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32) && format_supported ==> res == 1_u32)

  return 0_u32 if !format_supported
  if sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32
    1_u32
  else
    0_u32
  end
end

# ============================================================================
# 4. Formally Verified Subresource Bijectivity & BC1-BC7 Pitch Arithmetic
# ============================================================================

pub verified total def calc_subresource_index(mip: UInt32, array_slice: UInt32, mip_levels: UInt32) -> res: UInt32
  requires mip_levels >= 1_u32 && mip_levels <= 16_u32
  requires mip < mip_levels
  requires array_slice <= 2048_u32
  ensures  res == mip + array_slice * mip_levels
  ensures  res >= array_slice * mip_levels
  ensures  res < array_slice * mip_levels + mip_levels

  mip + array_slice * mip_levels
end

pub verified total def subresource_to_mip(subres: UInt32, mip_levels: UInt32) -> res: UInt32
  requires mip_levels >= 1_u32 && mip_levels <= 16_u32
  ensures  res < mip_levels

  subres % mip_levels
end

pub verified total def subresource_to_slice(subres: UInt32, mip_levels: UInt32) -> res: UInt32
  requires mip_levels >= 1_u32 && mip_levels <= 16_u32
  ensures  res == subres / mip_levels

  subres / mip_levels
end

# Proves strict bijectivity of (mip, slice) <-> subresource_index for 8-mip textures (constant divisor in LIA).
pub verified total def verify_subresource_bijection?(mip: UInt32, slice: UInt32) -> res: Bool
  requires mip < 8_u32
  requires slice <= 2048_u32
  ensures  res == true

  idx = calc_subresource_index(mip, slice, 8_u32)
  (idx % 8_u32) == mip && (idx / 8_u32) == slice
end

# Overflow-free BC1-BC7 / uncompressed block-aligned row pitch calculation
pub verified total def block_aligned_pitch(
  width: UInt64,
  block_w: UInt64,
  bytes_per_block: UInt64,
  row_align: UInt64
) -> res: UInt64
  requires width >= 1_u64 && width <= 16384_u64
  requires block_w == 1_u64 || block_w == 4_u64
  requires bytes_per_block >= 1_u64 && bytes_per_block <= 16_u64
  requires row_align == 1_u64 || row_align == 4_u64 || row_align == 16_u64 || row_align == 64_u64 || row_align == 256_u64
  ensures  res >= bytes_per_block
  ensures  (res % row_align) == 0_u64
  ensures  res <= 262400_u64

  blocks = if block_w == 1_u64 then width else (width + 3_u64) / 4_u64 end
  raw_bytes = bytes_per_block + (blocks - 1_u64) * bytes_per_block
  if row_align == 1_u64
    raw_bytes
  elsif row_align == 4_u64
    ((raw_bytes + 3_u64) / 4_u64) * 4_u64
  elsif row_align == 16_u64
    ((raw_bytes + 15_u64) / 16_u64) * 16_u64
  elsif row_align == 64_u64
    ((raw_bytes + 63_u64) / 64_u64) * 64_u64
  else
    ((raw_bytes + 255_u64) / 256_u64) * 256_u64
  end
end

# Overflow-free 2D slice byte size (handles NV12/P010 1.5x height separately)
pub verified total def subresource_slice_bytes(pitch: UInt64, height: UInt64, block_h: UInt64) -> res: UInt64
  requires pitch >= 1_u64 && pitch <= 262400_u64
  requires height >= 1_u64 && height <= 16384_u64
  requires block_h == 1_u64 || block_h == 4_u64
  ensures  res >= pitch
  ensures  res <= 4299161600_u64

  rows = if block_h == 1_u64 then height else (height + 3_u64) / 4_u64 end
  pitch + pitch * (rows - 1_u64)
end

# NV12/P010 total planar surface size = Y_slice + UV_slice (exact 1.5x Y bytes for even heights)
pub verified total def planar_yuv_total_bytes(y_pitch: UInt64, height: UInt64) -> res: UInt64
  requires y_pitch >= 2_u64 && y_pitch <= 65536_u64
  requires height >= 2_u64 && height <= 8192_u64
  ensures  res >= y_pitch * height

  uv_rows = (height + 1_u64) / 2_u64
  (y_pitch * height) + (y_pitch * uv_rows)
end
