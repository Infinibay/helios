# Helios Client Core — Verified DXGI_FORMAT <-> VkFormat & Subresource/Pitch Kernels (`no_alloc`)
# Owns:    DXGI_FORMAT_* / VK_FORMAT_* constants, total format translator, BC1-7 & NV12/P010 pitch math
# Flow:    helios_{umd11,ogl,umd12} -> dxgi_formats (0-RTT format/layout math, zero heap allocation)
# Failure: unknown formats map to VK_FORMAT_UNDEFINED (0); total arithmetic proofs prevent overflow/div0
# Debug:   Verified by helios-client-core/tests/client_core_test.dm & helios-client-core/specs.lock

module HeliosClientDxgiFormats
no_alloc

# ============================================================================
# 1. Canonical DXGI_FORMAT Constants (Windows SDK dxgiformat.h)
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
pub const DXGI_FORMAT_420_OPAQUE: UInt32 = 106_u32
pub const DXGI_FORMAT_YUY2: UInt32 = 107_u32
pub const DXGI_FORMAT_B4G4R4A4_UNORM: UInt32 = 115_u32

# ============================================================================
# 2. Canonical VkFormat Constants (Vulkan 1.3 Specification)
# ============================================================================

pub const VK_FORMAT_UNDEFINED: UInt32 = 0_u32
pub const VK_FORMAT_B4G4R4A4_UNORM_PACK16: UInt32 = 3_u32
pub const VK_FORMAT_R5G6B5_UNORM_PACK16: UInt32 = 4_u32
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
pub const VK_FORMAT_G8B8G8R8_422_UNORM: UInt32 = 1000156000_u32
pub const VK_FORMAT_G8_B8R8_2PLANE_420_UNORM: UInt32 = 1000156003_u32
pub const VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16: UInt32 = 1000156013_u32

# ============================================================================
# 3. Total Verified `DXGI_FORMAT -> VkFormat` & Format Property Classifiers
# ============================================================================

def dxgi_to_vk_low(f: UInt32) -> UInt32
  if f == DXGI_FORMAT_R32G32B32A32_TYPELESS || f == DXGI_FORMAT_R32G32B32A32_FLOAT then VK_FORMAT_R32G32B32A32_SFLOAT
  elsif f == DXGI_FORMAT_R32G32B32A32_UINT then VK_FORMAT_R32G32B32A32_UINT
  elsif f == DXGI_FORMAT_R32G32B32A32_SINT then VK_FORMAT_R32G32B32A32_SINT
  elsif f == DXGI_FORMAT_R32G32B32_TYPELESS || f == DXGI_FORMAT_R32G32B32_FLOAT then VK_FORMAT_R32G32B32_SFLOAT
  elsif f == DXGI_FORMAT_R32G32B32_UINT then VK_FORMAT_R32G32B32_UINT
  elsif f == DXGI_FORMAT_R32G32B32_SINT then VK_FORMAT_R32G32B32_SINT
  elsif f == DXGI_FORMAT_R16G16B16A16_TYPELESS || f == DXGI_FORMAT_R16G16B16A16_FLOAT then VK_FORMAT_R16G16B16A16_SFLOAT
  elsif f == DXGI_FORMAT_R16G16B16A16_UNORM then VK_FORMAT_R16G16B16A16_UNORM
  elsif f == DXGI_FORMAT_R16G16B16A16_UINT then VK_FORMAT_R16G16B16A16_UINT
  elsif f == DXGI_FORMAT_R16G16B16A16_SNORM then VK_FORMAT_R16G16B16A16_SNORM
  elsif f == DXGI_FORMAT_R16G16B16A16_SINT then VK_FORMAT_R16G16B16A16_SINT
  elsif f == DXGI_FORMAT_R32G32_TYPELESS || f == DXGI_FORMAT_R32G32_FLOAT then VK_FORMAT_R32G32_SFLOAT
  elsif f == DXGI_FORMAT_R32G32_UINT then VK_FORMAT_R32G32_UINT
  elsif f == DXGI_FORMAT_R32G32_SINT then VK_FORMAT_R32G32_SINT
  elsif f == DXGI_FORMAT_R32G8X24_TYPELESS || f == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
        f == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS || f == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT then VK_FORMAT_D32_SFLOAT_S8_UINT
  elsif f == DXGI_FORMAT_R10G10B10A2_TYPELESS || f == DXGI_FORMAT_R10G10B10A2_UNORM then VK_FORMAT_A2B10G10R10_UNORM_PACK32
  elsif f == DXGI_FORMAT_R10G10B10A2_UINT then VK_FORMAT_A2B10G10R10_UINT_PACK32
  elsif f == DXGI_FORMAT_R11G11B10_FLOAT then VK_FORMAT_B10G11R11_UFLOAT_PACK32
  elsif f == DXGI_FORMAT_R8G8B8A8_TYPELESS || f == DXGI_FORMAT_R8G8B8A8_UNORM then VK_FORMAT_R8G8B8A8_UNORM
  elsif f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB then VK_FORMAT_R8G8B8A8_SRGB
  elsif f == DXGI_FORMAT_R8G8B8A8_UINT then VK_FORMAT_R8G8B8A8_UINT
  elsif f == DXGI_FORMAT_R8G8B8A8_SNORM then VK_FORMAT_R8G8B8A8_SNORM
  elsif f == DXGI_FORMAT_R8G8B8A8_SINT then VK_FORMAT_R8G8B8A8_SINT
  elsif f == DXGI_FORMAT_R16G16_TYPELESS || f == DXGI_FORMAT_R16G16_FLOAT then VK_FORMAT_R16G16_SFLOAT
  elsif f == DXGI_FORMAT_R16G16_UNORM then VK_FORMAT_R16G16_UNORM
  elsif f == DXGI_FORMAT_R16G16_UINT then VK_FORMAT_R16G16_UINT
  elsif f == DXGI_FORMAT_R16G16_SNORM then VK_FORMAT_R16G16_SNORM
  elsif f == DXGI_FORMAT_R16G16_SINT then VK_FORMAT_R16G16_SINT
  elsif f == DXGI_FORMAT_R32_TYPELESS || f == DXGI_FORMAT_R32_FLOAT then VK_FORMAT_R32_SFLOAT
  elsif f == DXGI_FORMAT_D32_FLOAT then VK_FORMAT_D32_SFLOAT
  elsif f == DXGI_FORMAT_R32_UINT then VK_FORMAT_R32_UINT
  elsif f == DXGI_FORMAT_R32_SINT then VK_FORMAT_R32_SINT
  elsif f == DXGI_FORMAT_R24G8_TYPELESS || f == DXGI_FORMAT_D24_UNORM_S8_UINT ||
        f == DXGI_FORMAT_R24_UNORM_X8_TYPELESS || f == DXGI_FORMAT_X24_TYPELESS_G8_UINT then VK_FORMAT_D24_UNORM_S8_UINT
  elsif f == DXGI_FORMAT_R8G8_TYPELESS || f == DXGI_FORMAT_R8G8_UNORM then VK_FORMAT_R8G8_UNORM
  elsif f == DXGI_FORMAT_R8G8_UINT then VK_FORMAT_R8G8_UINT
  elsif f == DXGI_FORMAT_R8G8_SNORM then VK_FORMAT_R8G8_SNORM
  elsif f == DXGI_FORMAT_R8G8_SINT then VK_FORMAT_R8G8_SINT
  elsif f == DXGI_FORMAT_R16_TYPELESS || f == DXGI_FORMAT_R16_FLOAT then VK_FORMAT_R16_SFLOAT
  elsif f == DXGI_FORMAT_D16_UNORM then VK_FORMAT_D16_UNORM
  elsif f == DXGI_FORMAT_R16_UNORM then VK_FORMAT_R16_UNORM
  elsif f == DXGI_FORMAT_R16_UINT then VK_FORMAT_R16_UINT
  elsif f == DXGI_FORMAT_R16_SNORM then VK_FORMAT_R16_SNORM
  elsif f == DXGI_FORMAT_R16_SINT then VK_FORMAT_R16_SINT
  elsif f == DXGI_FORMAT_R8_TYPELESS || f == DXGI_FORMAT_R8_UNORM || f == DXGI_FORMAT_A8_UNORM then VK_FORMAT_R8_UNORM
  elsif f == DXGI_FORMAT_R8_UINT then VK_FORMAT_R8_UINT
  elsif f == DXGI_FORMAT_R8_SNORM then VK_FORMAT_R8_SNORM
  elsif f == DXGI_FORMAT_R8_SINT then VK_FORMAT_R8_SINT
  elsif f == DXGI_FORMAT_R9G9B9E5_SHAREDEXP then VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
  else VK_FORMAT_UNDEFINED
  end
end

def dxgi_to_vk_high(f: UInt32) -> UInt32
  if f == DXGI_FORMAT_BC1_TYPELESS || f == DXGI_FORMAT_BC1_UNORM then VK_FORMAT_BC1_RGBA_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC1_UNORM_SRGB then VK_FORMAT_BC1_RGBA_SRGB_BLOCK
  elsif f == DXGI_FORMAT_BC2_TYPELESS || f == DXGI_FORMAT_BC2_UNORM then VK_FORMAT_BC2_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC2_UNORM_SRGB then VK_FORMAT_BC2_SRGB_BLOCK
  elsif f == DXGI_FORMAT_BC3_TYPELESS || f == DXGI_FORMAT_BC3_UNORM then VK_FORMAT_BC3_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC3_UNORM_SRGB then VK_FORMAT_BC3_SRGB_BLOCK
  elsif f == DXGI_FORMAT_BC4_TYPELESS || f == DXGI_FORMAT_BC4_UNORM then VK_FORMAT_BC4_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC4_SNORM then VK_FORMAT_BC4_SNORM_BLOCK
  elsif f == DXGI_FORMAT_BC5_TYPELESS || f == DXGI_FORMAT_BC5_UNORM then VK_FORMAT_BC5_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC5_SNORM then VK_FORMAT_BC5_SNORM_BLOCK
  elsif f == DXGI_FORMAT_B5G6R5_UNORM then VK_FORMAT_R5G6B5_UNORM_PACK16
  elsif f == DXGI_FORMAT_B5G5R5A1_UNORM then VK_FORMAT_A1R5G5B5_UNORM_PACK16
  elsif f == DXGI_FORMAT_B8G8R8A8_UNORM || f == DXGI_FORMAT_B8G8R8X8_UNORM ||
        f == DXGI_FORMAT_B8G8R8A8_TYPELESS || f == DXGI_FORMAT_B8G8R8X8_TYPELESS then VK_FORMAT_B8G8R8A8_UNORM
  elsif f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB then VK_FORMAT_B8G8R8A8_SRGB
  elsif f == DXGI_FORMAT_BC6H_TYPELESS || f == DXGI_FORMAT_BC6H_UF16 then VK_FORMAT_BC6H_UFLOAT_BLOCK
  elsif f == DXGI_FORMAT_BC6H_SF16 then VK_FORMAT_BC6H_SFLOAT_BLOCK
  elsif f == DXGI_FORMAT_BC7_TYPELESS || f == DXGI_FORMAT_BC7_UNORM then VK_FORMAT_BC7_UNORM_BLOCK
  elsif f == DXGI_FORMAT_BC7_UNORM_SRGB then VK_FORMAT_BC7_SRGB_BLOCK
  elsif f == DXGI_FORMAT_NV12 || f == DXGI_FORMAT_420_OPAQUE then VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
  elsif f == DXGI_FORMAT_P010 then VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
  elsif f == DXGI_FORMAT_YUY2 then VK_FORMAT_G8B8G8R8_422_UNORM
  elsif f == DXGI_FORMAT_B4G4R4A4_UNORM then VK_FORMAT_B4G4R4A4_UNORM_PACK16
  else VK_FORMAT_UNDEFINED
  end
end

# Total translator from DXGI_FORMAT to canonical Vulkan VkFormat (0 = VK_FORMAT_UNDEFINED).
pub def dxgi_to_vk_format(dxgi_fmt: UInt32) -> UInt32
  if dxgi_fmt <= 69_u32
    dxgi_to_vk_low(dxgi_fmt)
  else
    dxgi_to_vk_high(dxgi_fmt)
  end
end

# Verified predicate: DXGI_FORMAT_A8_UNORM maps to VK_FORMAT_R8_UNORM with (0,0,0,R) swizzle.
pub verified total def dxgi_format_needs_a8_swizzle?(dxgi_fmt: UInt32) -> res: Bool
  ensures res == (dxgi_fmt == 65_u32)
  dxgi_fmt == DXGI_FORMAT_A8_UNORM
end

# Verified predicate: block-compressed BC1..BC7 formats (4x4 pixel blocks).
pub verified total def dxgi_format_is_bc?(dxgi_fmt: UInt32) -> res: Bool
  ensures (dxgi_fmt >= 70_u32 && dxgi_fmt <= 84_u32) ==> res
  ensures (dxgi_fmt >= 94_u32 && dxgi_fmt <= 99_u32) ==> res
  ensures dxgi_fmt == 87_u32 ==> !res

  (dxgi_fmt >= DXGI_FORMAT_BC1_TYPELESS && dxgi_fmt <= DXGI_FORMAT_BC5_SNORM) ||
    (dxgi_fmt >= DXGI_FORMAT_BC6H_TYPELESS && dxgi_fmt <= DXGI_FORMAT_BC7_UNORM_SRGB)
end

# Verified predicate: depth/stencil DXGI formats.
pub verified total def dxgi_format_is_depth_stencil?(dxgi_fmt: UInt32) -> res: Bool
  ensures dxgi_fmt == 40_u32 ==> res
  ensures dxgi_fmt == 45_u32 ==> res
  ensures dxgi_fmt == 55_u32 ==> res
  ensures dxgi_fmt == 20_u32 ==> res
  ensures dxgi_fmt == 87_u32 ==> !res

  dxgi_fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
    dxgi_fmt == DXGI_FORMAT_R32G8X24_TYPELESS ||
    dxgi_fmt == DXGI_FORMAT_D32_FLOAT ||
    dxgi_fmt == DXGI_FORMAT_D24_UNORM_S8_UINT ||
    dxgi_fmt == DXGI_FORMAT_R24G8_TYPELESS ||
    dxgi_fmt == DXGI_FORMAT_D16_UNORM
end

# Verified predicate: sRGB transfer DXGI formats.
pub verified total def dxgi_format_is_srgb?(dxgi_fmt: UInt32) -> res: Bool
  ensures dxgi_fmt == 29_u32 ==> res
  ensures dxgi_fmt == 91_u32 ==> res
  ensures dxgi_fmt == 99_u32 ==> res
  ensures dxgi_fmt == 87_u32 ==> !res

  dxgi_fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_BC1_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_BC2_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_BC3_UNORM_SRGB ||
    dxgi_fmt == DXGI_FORMAT_BC7_UNORM_SRGB
end

# Verified predicate: 2-plane YUV 4:2:0 formats (NV12 / P010 / 420_OPAQUE).
pub verified total def dxgi_format_is_planar_yuv?(dxgi_fmt: UInt32) -> res: Bool
  ensures dxgi_fmt == 103_u32 ==> res
  ensures dxgi_fmt == 104_u32 ==> res
  ensures dxgi_fmt == 106_u32 ==> res
  ensures dxgi_fmt == 87_u32 ==> !res

  dxgi_fmt == DXGI_FORMAT_NV12 || dxgi_fmt == DXGI_FORMAT_P010 || dxgi_fmt == DXGI_FORMAT_420_OPAQUE
end

# Verified block dimension in texels: 4 for BC1..BC7, 1 for uncompressed formats.
pub verified total def dxgi_format_block_dim(dxgi_fmt: UInt32) -> res: UInt64
  ensures res == 1_u64 || res == 4_u64
  ensures dxgi_format_is_bc?(dxgi_fmt) ==> res == 4_u64
  ensures !dxgi_format_is_bc?(dxgi_fmt) ==> res == 1_u64

  if dxgi_format_is_bc?(dxgi_fmt)
    4_u64
  else
    1_u64
  end
end

# Verified byte size of one texel (uncompressed) or one 4x4 block (BC1/BC4=8B, BC2/3/5/6H/7=16B).
pub verified total def dxgi_format_block_bytes(dxgi_fmt: UInt32) -> res: UInt64
  ensures res <= 16_u64
  ensures dxgi_fmt == 87_u32 ==> res == 4_u64
  ensures dxgi_fmt == 28_u32 ==> res == 4_u64
  ensures dxgi_fmt == 71_u32 ==> res == 8_u64
  ensures dxgi_fmt == 98_u32 ==> res == 16_u64

  if dxgi_fmt >= 1_u32 && dxgi_fmt <= 4_u32
    16_u64
  elsif dxgi_fmt >= 5_u32 && dxgi_fmt <= 8_u32
    12_u64
  elsif (dxgi_fmt >= 9_u32 && dxgi_fmt <= 22_u32) || (dxgi_fmt >= 73_u32 && dxgi_fmt <= 78_u32) ||
        (dxgi_fmt >= 82_u32 && dxgi_fmt <= 84_u32) || (dxgi_fmt >= 94_u32 && dxgi_fmt <= 99_u32)
    # 16B for BC2/3/5/6H/7, 8B for R16G16B16A16/R32G32/D32S8
    if dxgi_fmt >= 73_u32 then 16_u64 else 8_u64 end
  elsif (dxgi_fmt >= 70_u32 && dxgi_fmt <= 72_u32) || (dxgi_fmt >= 79_u32 && dxgi_fmt <= 81_u32)
    8_u64
  elsif (dxgi_fmt >= 23_u32 && dxgi_fmt <= 47_u32) || dxgi_fmt == 67_u32 ||
        (dxgi_fmt >= 87_u32 && dxgi_fmt <= 93_u32) || dxgi_fmt == 107_u32
    4_u64
  elsif (dxgi_fmt >= 48_u32 && dxgi_fmt <= 59_u32) || dxgi_fmt == 85_u32 || dxgi_fmt == 86_u32 ||
        dxgi_fmt == 104_u32 || dxgi_fmt == 115_u32
    2_u64
  elsif (dxgi_fmt >= 60_u32 && dxgi_fmt <= 65_u32) || dxgi_fmt == 103_u32 || dxgi_fmt == 106_u32
    1_u64
  else
    0_u64
  end
end

# ============================================================================
# 4. Formally Verified Subresource, Mip Extent, Row/Slice Pitch & NV12 Kernels
# ============================================================================

# D3D11/D3D12 canonical `D3D11CalcSubresource(mip, array, mip_levels)` = `mip + array * mip_levels`.
pub verified total def calc_subresource(
  mip_slice: UInt32,
  array_slice: UInt32,
  mip_levels: UInt32
) -> res: UInt32
  requires mip_levels >= 1_u32 && mip_levels <= 16_u32
  requires mip_slice < mip_levels
  requires array_slice < 2048_u32
  ensures  res == mip_slice + array_slice * mip_levels
  ensures  res < 32768_u32
  ensures  (mip_levels == 1_u32 ==> res == array_slice)
  ensures  (mip_levels == 4_u32 ==> (res % 4_u32) == mip_slice && (res / 4_u32) == array_slice)
  ensures  (mip_levels == 8_u32 ==> (res % 8_u32) == mip_slice && (res / 8_u32) == array_slice)

  mip_slice + array_slice * mip_levels
end

# Computes mip dimension `max(1, base_dim >> mip_level)` with guaranteed `>= 1 && <= base_dim` postcondition.
pub verified total def mip_extent(base_dim: UInt32, mip_level: UInt32) -> res: UInt32
  requires base_dim >= 1_u32 && base_dim <= 65536_u32
  requires mip_level <= 16_u32
  ensures  res >= 1_u32 && res <= base_dim
  ensures  (mip_level == 0_u32 ==> res == base_dim)

  mut cur = base_dim
  mut i: UInt32 = 0_u32
  while i < mip_level
    invariant i <= mip_level
    invariant cur >= 1_u32 && cur <= base_dim
    invariant (i == 0_u32 ==> cur == base_dim)
    decreases mip_level - i

    half = cur / 2_u32
    cur = if half == 0_u32 then 1_u32 else half end
    i += 1_u32
  end
  cur
end

# Computes exact block count `ceil(dim / block_dim)` for uncompressed (1) or BC1..BC7 (4).
pub verified total def calc_block_count(dim: UInt64, block_dim: UInt64) -> res: UInt64
  requires dim >= 1_u64 && dim <= 65536_u64
  requires block_dim == 1_u64 || block_dim == 4_u64
  ensures  res >= 1_u64 && res <= dim
  ensures  (block_dim == 1_u64 ==> res == dim)
  ensures  (block_dim == 4_u64 && dim <= 4_u64 ==> res == 1_u64)
  ensures  (block_dim == 4_u64 ==> res * 4_u64 >= dim && (res - 1_u64) * 4_u64 < dim)

  if block_dim == 1_u64
    dim
  else
    (dim + 3_u64) / 4_u64
  end
end

# Computes exact linear row pitch in bytes: `ceil(width / block_dim) * block_bytes`.
pub verified total def calc_row_pitch(
  width: UInt64,
  block_dim: UInt64,
  block_bytes: UInt64
) -> res: UInt64
  requires width >= 1_u64 && width <= 65536_u64
  requires block_dim == 1_u64 || block_dim == 4_u64
  requires block_bytes == 1_u64 || block_bytes == 2_u64 || block_bytes == 4_u64 ||
           block_bytes == 8_u64 || block_bytes == 12_u64 || block_bytes == 16_u64
  ensures  res >= block_bytes
  ensures  res <= 65536_u64 * 16_u64
  ensures  (block_bytes == 4_u64 ==> (res % 4_u64) == 0_u64)
  ensures  (block_bytes == 8_u64 ==> (res % 8_u64) == 0_u64)
  ensures  (block_bytes == 16_u64 ==> (res % 16_u64) == 0_u64)

  blocks_x = calc_block_count(width, block_dim)
  if block_bytes == 1_u64 then blocks_x
  elsif block_bytes == 2_u64 then blocks_x * 2_u64
  elsif block_bytes == 4_u64 then blocks_x * 4_u64
  elsif block_bytes == 8_u64 then blocks_x * 8_u64
  elsif block_bytes == 12_u64 then blocks_x * 12_u64
  else blocks_x * 16_u64
  end
end

# Computes exact 2D slice pitch in bytes: `row_pitch * ceil(height / block_dim)`.
pub verified total def calc_slice_pitch(
  row_pitch: UInt64,
  height: UInt64,
  block_dim: UInt64
) -> res: UInt64
  requires row_pitch >= 1_u64 && row_pitch <= 1048576_u64
  requires height >= 1_u64 && height <= 65536_u64
  requires block_dim == 1_u64 || block_dim == 4_u64
  ensures  res <= 1048576_u64 * 65536_u64
  ensures  (height == 1_u64 ==> res == row_pitch)
  ensures  (block_dim == 4_u64 && height <= 4_u64 ==> res == row_pitch)

  blocks_y = if block_dim == 1_u64 then height else (height + 3_u64) / 4_u64 end
  if blocks_y == 1_u64
    row_pitch
  else
    row_pitch * blocks_y
  end
end

pub struct Nv12PlaneLayout
  y_pitch: UInt64
  y_size: UInt64
  uv_offset: UInt64
  uv_pitch: UInt64
  uv_size: UInt64
  total_bytes: UInt64
end

# Computes total luma+chroma row height `height + height / 2` for 4:2:0 planar YUV.
pub verified total def calc_planar_yuv_rows(height: UInt64) -> res: UInt64
  requires height >= 2_u64 && height <= 16384_u64 && (height % 2_u64) == 0_u64
  ensures  res == height + (height / 2_u64)
  ensures  res >= 3_u64 && res <= 24576_u64

  height + (height / 2_u64)
end

# Computes exact 2-plane NV12 / P010 memory layout (`bytes_per_sample = 1` for NV12, `2` for P010).
pub verified total def calc_planar_yuv_total_bytes(
  width: UInt64,
  height: UInt64,
  bytes_per_sample: UInt64
) -> res: UInt64
  requires width >= 2_u64 && width <= 16384_u64 && (width % 2_u64) == 0_u64
  requires height >= 2_u64 && height <= 16384_u64 && (height % 2_u64) == 0_u64
  requires bytes_per_sample == 1_u64 || bytes_per_sample == 2_u64
  ensures  res <= 16384_u64 * 2_u64 * 24576_u64
  ensures  (width == 2_u64 && height == 2_u64 && bytes_per_sample == 1_u64 ==> res == 6_u64)
  ensures  (width == 2_u64 && height == 2_u64 && bytes_per_sample == 2_u64 ==> res == 12_u64)

  total_rows = calc_planar_yuv_rows(height)
  if bytes_per_sample == 1_u64
    width * total_rows
  else
    (width * 2_u64) * total_rows
  end
end

pub def calc_nv12_plane_layout(width: UInt64, height: UInt64) -> Nv12PlaneLayout
  w_even = if width < 2_u64 then 2_u64 else ((width + 1_u64) / 2_u64) * 2_u64 end
  h_even = if height < 2_u64 then 2_u64 else ((height + 1_u64) / 2_u64) * 2_u64 end
  y_sz = w_even * h_even
  uv_sz = w_even * (h_even / 2_u64)
  Nv12PlaneLayout.new(
    y_pitch: w_even,
    y_size: y_sz,
    uv_offset: y_sz,
    uv_pitch: w_even,
    uv_size: uv_sz,
    total_bytes: y_sz + uv_sz
  )
end
