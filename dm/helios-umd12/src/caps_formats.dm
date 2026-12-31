# Helios D3D12 UMD — Feature Level 12_0 Caps, WebGPU/DXGI Formats & Copyable Footprints (`no_alloc`)
# Owns:    UMD12-02 D3D12 caps (Dawn/WebGPU FL 12_0, SM 5.1/6.0, DEFER-* NOT_SUPPORTED),
#          total DXGI_FORMAT <-> VkFormat mapping, CheckFormatSupport, verified 256B/512B footprints,
#          and WebGPU zero-init flag enforcement on new resources.

module HeliosUmd12CapsFormats
no_alloc

import abi_types as uabi

# ============================================================================
# 1. D3D12 Feature Level, Shader Model & Caps Constants
# ============================================================================

pub const D3D_FEATURE_LEVEL_11_0: UInt32 = 0xB000_u32
pub const D3D_FEATURE_LEVEL_11_1: UInt32 = 0xB100_u32
pub const D3D_FEATURE_LEVEL_12_0: UInt32 = 0xC000_u32

pub const D3D_SHADER_MODEL_5_1: UInt32 = 0x51_u32
pub const D3D_SHADER_MODEL_6_0: UInt32 = 0x60_u32

pub const D3D12_RESOURCE_BINDING_TIER_2: UInt32 = 2_u32
pub const D3D12_RESOURCE_HEAP_TIER_2: UInt32 = 2_u32
pub const D3D_ROOT_SIGNATURE_VERSION_1_1: UInt32 = 2_u32

# Explicit DEFER-* NOT_SUPPORTED tier constants (RFC-0003 Section 5)
pub const TIER_NOT_SUPPORTED: UInt32 = 0_u32

# Exact WDK D3D12DDICAPS_TYPE enum values (d3d12umddi.h & live Win11 26100 d3d10warp.dll)
pub const D3D12DDICAPS_TYPE_TEXTURE_LAYOUT: UInt32 = 1000_u32
pub const D3D12DDICAPS_TYPE_SWIZZLE_PATTERN: UInt32 = 1001_u32
pub const D3D12DDICAPS_TYPE_MEMORY_ARCHITECTURE: UInt32 = 1002_u32
pub const D3D12DDICAPS_TYPE_TEXTURE_LAYOUT_SETS: UInt32 = 1003_u32
pub const D3D12DDICAPS_TYPE_SHADER: UInt32 = 1004_u32
pub const D3D12DDICAPS_TYPE_ARCHITECTURE_INFO: UInt32 = 1005_u32
pub const D3D12DDICAPS_TYPE_D3D12_OPTIONS: UInt32 = 1006_u32
pub const D3D12DDICAPS_TYPE_3DPIPELINESUPPORT: UInt32 = 1007_u32
pub const D3D12DDICAPS_TYPE_GPUVA_CAPS: UInt32 = 1009_u32
pub const D3D12DDICAPS_TYPE_TEXTURE_LAYOUT1: UInt32 = 1010_u32
pub const D3D12DDICAPS_TYPE_0011_SHADER_MODELS: UInt32 = 1012_u32
pub const D3D12DDI_3DPIPELINELEVEL_12_0: UInt32 = 12_u32

# D3D12DDI_FORMAT_SUPPORT_* bitmasks (d3d12umddi.h)
pub const D3D12DDI_FMT_SHADER_SAMPLE: UInt32 = 0x0000_0001_u32
pub const D3D12DDI_FMT_RENDERTARGET: UInt32 = 0x0000_0002_u32
pub const D3D12DDI_FMT_BLENDABLE: UInt32 = 0x0000_0004_u32
pub const D3D12DDI_FMT_VERTEX_BUFFER: UInt32 = 0x0000_0100_u32
pub const D3D12DDI_FMT_UAV_WRITES: UInt32 = 0x0000_0200_u32
pub const D3D12DDI_FMT_BUFFER: UInt32 = 0x0000_0400_u32
pub const D3D12DDI_FMT_LOGIC_OP: UInt32 = 0x0000_2000_u32
pub const D3D12DDI_FMT_SHADER_GATHER: UInt32 = 0x0000_4000_u32
pub const D3D12DDI_FMT_UAV_READS: UInt32 = 0x0002_0000_u32

# D3D12DDI_CAPSTYPE query IDs (internal snapshot helpers)
pub const CAPS_D3D12_OPTIONS: UInt32 = 1_u32
pub const CAPS_ARCHITECTURE: UInt32 = 2_u32
pub const CAPS_FEATURE_LEVELS: UInt32 = 3_u32
pub const CAPS_SHADER_MODEL: UInt32 = 4_u32
pub const CAPS_D3D12_OPTIONS1_WAVE: UInt32 = 5_u32
pub const CAPS_ROOT_SIGNATURE: UInt32 = 6_u32
pub const CAPS_DEFERRED_TIERS: UInt32 = 7_u32
pub const CAPS_FORMAT_SUPPORT: UInt32 = 8_u32

# D3D12 Texture Alignment Constants (frozen by D3D12 specification)
pub const D3D12_TEXTURE_DATA_PITCH_ALIGNMENT: UInt64 = 256_u64
pub const D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT: UInt64 = 512_u64
pub const D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT: UInt64 = 65536_u64
pub const D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT: UInt64 = 4096_u64
pub const D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT: UInt64 = 4194304_u64

# CheckFormatSupport1 bitmask flags
pub const FMT_SUP_BUFFER: UInt32 = 0x0000_0001_u32
pub const FMT_SUP_IA_VERTEX_BUFFER: UInt32 = 0x0000_0002_u32
pub const FMT_SUP_IA_INDEX_BUFFER: UInt32 = 0x0000_0004_u32
pub const FMT_SUP_TEXTURE2D: UInt32 = 0x0000_0020_u32
pub const FMT_SUP_TEXTURE3D: UInt32 = 0x0000_0040_u32
pub const FMT_SUP_TEXTURECUBE: UInt32 = 0x0000_0080_u32
pub const FMT_SUP_SHADER_LOAD: UInt32 = 0x0000_0100_u32
pub const FMT_SUP_SHADER_SAMPLE: UInt32 = 0x0000_0200_u32
pub const FMT_SUP_MIP: UInt32 = 0x0000_1000_u32
pub const FMT_SUP_RENDER_TARGET: UInt32 = 0x0000_4000_u32
pub const FMT_SUP_BLENDABLE: UInt32 = 0x0000_8000_u32
pub const FMT_SUP_DEPTH_STENCIL: UInt32 = 0x0001_0000_u32
pub const FMT_SUP_TYPED_UAV: UInt32 = 0x0100_0000_u32
pub const FMT_SUP_CAST_WITHIN_BIT_LAYOUT: UInt32 = 0x0000_2000_u32

# ============================================================================
# 2. D3D12 Capabilities Snapshot Struct
# ============================================================================

pub struct D3d12CapsSnapshot
  max_feature_level: UInt32
  max_shader_model: UInt32
  resource_binding_tier: UInt32
  resource_heap_tier: UInt32
  typed_uav_load_additional_formats: Bool
  ps_specified_stencil_ref_supported: Bool
  depth_bounds_test_supported: Bool
  isolated_mmu: Bool
  root_signature_highest_version: UInt32
  wave_ops_supported: Bool
  wave_lane_count_min: UInt32
  wave_lane_count_max: UInt32
  # All DEFER-* tiers MUST remain 0 (NOT_SUPPORTED)
  raytracing_tier: UInt32
  mesh_shader_tier: UInt32
  variable_shading_rate_tier: UInt32
  sampler_feedback_tier: UInt32
  tiled_resources_tier: UInt32
  rovs_supported: Bool
  conservative_rasterization_tier: UInt32
end

pub def default_d3d12_caps -> D3d12CapsSnapshot
  D3d12CapsSnapshot.new(
    max_feature_level: D3D_FEATURE_LEVEL_12_0,
    max_shader_model: D3D_SHADER_MODEL_6_0,
    resource_binding_tier: D3D12_RESOURCE_BINDING_TIER_2,
    resource_heap_tier: D3D12_RESOURCE_HEAP_TIER_2,
    typed_uav_load_additional_formats: true,
    ps_specified_stencil_ref_supported: true,
    depth_bounds_test_supported: true,
    isolated_mmu: true,
    root_signature_highest_version: D3D_ROOT_SIGNATURE_VERSION_1_1,
    wave_ops_supported: true,
    wave_lane_count_min: 32_u32,
    wave_lane_count_max: 32_u32,
    raytracing_tier: TIER_NOT_SUPPORTED,
    mesh_shader_tier: TIER_NOT_SUPPORTED,
    variable_shading_rate_tier: TIER_NOT_SUPPORTED,
    sampler_feedback_tier: TIER_NOT_SUPPORTED,
    tiled_resources_tier: TIER_NOT_SUPPORTED,
    rovs_supported: false,
    conservative_rasterization_tier: TIER_NOT_SUPPORTED
  )
end

# Verified predicate: checks whether a requested feature level is supported (11_0, 11_1, 12_0).
pub verified total def feature_level_supported?(fl: UInt32) -> res: Bool
  ensures res == (fl == D3D_FEATURE_LEVEL_11_0 || fl == D3D_FEATURE_LEVEL_11_1 || fl == D3D_FEATURE_LEVEL_12_0)

  fl == D3D_FEATURE_LEVEL_11_0 || fl == D3D_FEATURE_LEVEL_11_1 || fl == D3D_FEATURE_LEVEL_12_0
end

# Verified predicate: checks whether a requested shader model is supported (5.1 or 6.0).
pub verified total def shader_model_supported?(sm: UInt32) -> res: Bool
  ensures res == (sm == D3D_SHADER_MODEL_5_1 || sm == D3D_SHADER_MODEL_6_0)

  sm == D3D_SHADER_MODEL_5_1 || sm == D3D_SHADER_MODEL_6_0
end

# Verified invariant: ensures all DEFER-* tiers are strictly NOT_SUPPORTED (0 / false).
pub verified total def deferred_tiers_disabled?(
  rt_tier: UInt32,
  mesh_tier: UInt32,
  vrs_tier: UInt32,
  sf_tier: UInt32,
  tiled_tier: UInt32,
  rovs: Bool
) -> res: Bool
  ensures res == (rt_tier == 0_u32 && mesh_tier == 0_u32 && vrs_tier == 0_u32 && sf_tier == 0_u32 && tiled_tier == 0_u32 && !rovs)

  rt_tier == 0_u32 &&
  mesh_tier == 0_u32 &&
  vrs_tier == 0_u32 &&
  sf_tier == 0_u32 &&
  tiled_tier == 0_u32 &&
  !rovs
end

# Query a single caps word by cap_type and field_index (0-RTT, no heap alloc).
pub def query_caps_word(caps: D3d12CapsSnapshot, cap_type: UInt32, field_idx: UInt32) -> UInt32
  case cap_type
  when CAPS_D3D12_OPTIONS
    case field_idx
    when 0_u32 then caps.resource_binding_tier
    when 1_u32 then caps.resource_heap_tier
    when 2_u32 then (if caps.typed_uav_load_additional_formats then 1_u32 else 0_u32 end)
    when 3_u32 then (if caps.ps_specified_stencil_ref_supported then 1_u32 else 0_u32 end)
    when 4_u32 then (if caps.depth_bounds_test_supported then 1_u32 else 0_u32 end)
    when 5_u32 then caps.tiled_resources_tier
    when 6_u32 then (if caps.rovs_supported then 1_u32 else 0_u32 end)
    when _     then caps.conservative_rasterization_tier
    end
  when CAPS_ARCHITECTURE
    case field_idx
    when 0_u32 then (if caps.isolated_mmu then 1_u32 else 0_u32 end)
    when _     then 0_u32
    end
  when CAPS_FEATURE_LEVELS
    case field_idx
    when 0_u32 then D3D_FEATURE_LEVEL_11_0
    when 1_u32 then D3D_FEATURE_LEVEL_11_1
    when _     then caps.max_feature_level
    end
  when CAPS_SHADER_MODEL
    caps.max_shader_model
  when CAPS_D3D12_OPTIONS1_WAVE
    case field_idx
    when 0_u32 then (if caps.wave_ops_supported then 1_u32 else 0_u32 end)
    when 1_u32 then caps.wave_lane_count_min
    when _     then caps.wave_lane_count_max
    end
  when CAPS_ROOT_SIGNATURE
    caps.root_signature_highest_version
  when CAPS_DEFERRED_TIERS
    case field_idx
    when 0_u32 then caps.raytracing_tier
    when 1_u32 then caps.mesh_shader_tier
    when 2_u32 then caps.variable_shading_rate_tier
    when 3_u32 then caps.sampler_feedback_tier
    when _     then caps.tiled_resources_tier
    end
  when CAPS_FORMAT_SUPPORT
    dxgi_format_support_flags(field_idx)
  when _
    0_u32
  end
end

# ============================================================================
# 3. Total DXGI_FORMAT <-> VkFormat Mapping (WebGPU/Dawn + _TYPELESS + BC1-7 + NV12/P010)
# ============================================================================

# Total mapping from DXGI_FORMAT -> VkFormat (0 = VK_FORMAT_UNDEFINED).
# Covers all WebGPU/Dawn, D3D12 core, _TYPELESS, depth/stencil, BC1..BC7, NV12, P010 formats.
pub def dxgi_format_to_vk(dxgi_fmt: UInt32) -> UInt32
  case dxgi_fmt
  when 1_u32, 2_u32   then 109_u32 # R32G32B32A32_TYPELESS / FLOAT
  when 3_u32          then 107_u32 # R32G32B32A32_UINT
  when 4_u32          then 108_u32 # R32G32B32A32_SINT
  when 5_u32, 6_u32   then 106_u32 # R32G32B32_TYPELESS / FLOAT
  when 7_u32          then 104_u32 # R32G32B32_UINT
  when 8_u32          then 105_u32 # R32G32B32_SINT
  when 9_u32, 10_u32  then 97_u32  # R16G16B16A16_TYPELESS / FLOAT
  when 11_u32         then 91_u32  # R16G16B16A16_UNORM
  when 12_u32         then 95_u32  # R16G16B16A16_UINT
  when 13_u32         then 92_u32  # R16G16B16A16_SNORM
  when 14_u32         then 96_u32  # R16G16B16A16_SINT
  when 15_u32, 16_u32 then 103_u32 # R32G32_TYPELESS / FLOAT
  when 17_u32         then 101_u32 # R32G32_UINT
  when 18_u32         then 102_u32 # R32G32_SINT
  when 19_u32, 20_u32 then 130_u32 # R32G8X24_TYPELESS / D32_FLOAT_S8X24_UINT
  when 23_u32, 24_u32 then 64_u32  # R10G10B10A2_TYPELESS / UNORM -> A2B10G10R10_UNORM_PACK32
  when 25_u32         then 68_u32  # R10G10B10A2_UINT -> A2B10G10R10_UINT_PACK32
  when 26_u32         then 122_u32 # R11G11B10_FLOAT -> B10G11R11_UFLOAT_PACK32
  when 27_u32, 28_u32 then 37_u32  # R8G8B8A8_TYPELESS / UNORM
  when 29_u32         then 43_u32  # R8G8B8A8_UNORM_SRGB
  when 30_u32         then 41_u32  # R8G8B8A8_UINT
  when 31_u32         then 38_u32  # R8G8B8A8_SNORM
  when 32_u32         then 42_u32  # R8G8B8A8_SINT
  when 33_u32, 34_u32 then 83_u32  # R16G16_TYPELESS / FLOAT
  when 35_u32         then 77_u32  # R16G16_UNORM
  when 36_u32         then 81_u32  # R16G16_UINT
  when 37_u32         then 78_u32  # R16G16_SNORM
  when 38_u32         then 82_u32  # R16G16_SINT
  when 39_u32, 40_u32 then 126_u32 # R32_TYPELESS (depth) / D32_FLOAT
  when 41_u32         then 100_u32 # R32_FLOAT
  when 42_u32         then 98_u32  # R32_UINT
  when 43_u32         then 99_u32  # R32_SINT
  when 44_u32, 45_u32 then 129_u32 # R24G8_TYPELESS / D24_UNORM_S8_UINT
  when 48_u32, 49_u32 then 16_u32  # R8G8_TYPELESS / UNORM
  when 50_u32         then 20_u32  # R8G8_UINT
  when 51_u32         then 17_u32  # R8G8_SNORM
  when 52_u32         then 21_u32  # R8G8_SINT
  when 53_u32, 54_u32 then 76_u32  # R16_TYPELESS / FLOAT
  when 55_u32         then 124_u32 # D16_UNORM
  when 56_u32         then 70_u32  # R16_UNORM
  when 57_u32         then 74_u32  # R16_UINT
  when 58_u32         then 71_u32  # R16_SNORM
  when 59_u32         then 75_u32  # R16_SINT
  when 60_u32, 61_u32 then 9_u32   # R8_TYPELESS / UNORM
  when 62_u32         then 13_u32  # R8_UINT
  when 63_u32         then 10_u32  # R8_SNORM
  when 64_u32         then 14_u32  # R8_SINT
  when 65_u32         then 9_u32   # A8_UNORM (swizzled R8_UNORM)
  when 67_u32         then 123_u32 # R9G9B9E5_SHAREDEXP -> E5B9G9R9_UFLOAT_PACK32
  when 70_u32, 71_u32 then 133_u32 # BC1_TYPELESS / BC1_UNORM -> BC1_RGBA_UNORM_BLOCK
  when 72_u32         then 134_u32 # BC1_UNORM_SRGB
  when 73_u32, 74_u32 then 135_u32 # BC2_TYPELESS / BC2_UNORM
  when 75_u32         then 136_u32 # BC2_UNORM_SRGB
  when 76_u32, 77_u32 then 137_u32 # BC3_TYPELESS / BC3_UNORM
  when 78_u32         then 138_u32 # BC3_UNORM_SRGB
  when 79_u32, 80_u32 then 139_u32 # BC4_TYPELESS / BC4_UNORM
  when 81_u32         then 140_u32 # BC4_SNORM
  when 82_u32, 83_u32 then 141_u32 # BC5_TYPELESS / BC5_UNORM
  when 84_u32         then 142_u32 # BC5_SNORM
  when 85_u32         then 4_u32   # B5G6R5_UNORM -> R5G6B5_UNORM_PACK16
  when 86_u32         then 6_u32   # B5G5R5A1_UNORM -> A1R5G5B5_UNORM_PACK16
  when 87_u32, 90_u32 then 44_u32  # B8G8R8A8_UNORM / TYPELESS
  when 88_u32, 92_u32 then 44_u32  # B8G8R8X8_UNORM / TYPELESS
  when 91_u32, 93_u32 then 50_u32  # B8G8R8A8_UNORM_SRGB / B8G8R8X8_UNORM_SRGB
  when 94_u32, 95_u32 then 143_u32 # BC6H_TYPELESS / UF16
  when 96_u32         then 144_u32 # BC6H_SF16
  when 97_u32, 98_u32 then 145_u32 # BC7_TYPELESS / BC7_UNORM
  when 99_u32         then 146_u32 # BC7_UNORM_SRGB
  when 103_u32        then 1000156003_u32 # NV12
  when 104_u32        then 1000156013_u32 # P010
  when _              then 0_u32
  end
end

# Reverse canonical mapping VkFormat -> primary DXGI_FORMAT (0 if unmapped).
pub def vk_format_to_dxgi(vk_fmt: UInt32) -> UInt32
  case vk_fmt
  when 9_u32   then 61_u32
  when 16_u32  then 49_u32
  when 37_u32  then 28_u32
  when 43_u32  then 29_u32
  when 44_u32  then 87_u32
  when 50_u32  then 91_u32
  when 64_u32  then 24_u32
  when 76_u32  then 54_u32
  when 83_u32  then 34_u32
  when 97_u32  then 10_u32
  when 100_u32 then 41_u32
  when 103_u32 then 16_u32
  when 106_u32 then 6_u32
  when 109_u32 then 2_u32
  when 122_u32 then 26_u32
  when 124_u32 then 55_u32
  when 126_u32 then 40_u32
  when 129_u32 then 45_u32
  when 130_u32 then 20_u32
  when 133_u32 then 71_u32
  when 135_u32 then 74_u32
  when 137_u32 then 77_u32
  when 139_u32 then 80_u32
  when 141_u32 then 83_u32
  when 143_u32 then 95_u32
  when 145_u32 then 98_u32
  when 1000156003_u32 then 103_u32
  when 1000156013_u32 then 104_u32
  when _       then 0_u32
  end
end

pub def dxgi_format_is_typeless?(dxgi_fmt: UInt32) -> Bool
  case dxgi_fmt
  when 1_u32, 5_u32, 9_u32, 15_u32, 19_u32, 23_u32, 27_u32, 33_u32, 39_u32, 44_u32, 48_u32, 53_u32, 60_u32, 70_u32, 73_u32, 76_u32, 79_u32, 82_u32, 90_u32, 92_u32, 94_u32, 97_u32
    true
  when _
    false
  end
end

pub verified total def dxgi_format_is_bc?(dxgi_fmt: UInt32) -> res: Bool
  ensures res == ((dxgi_fmt >= 70_u32 && dxgi_fmt <= 84_u32) || (dxgi_fmt >= 94_u32 && dxgi_fmt <= 99_u32))

  (dxgi_fmt >= 70_u32 && dxgi_fmt <= 84_u32) || (dxgi_fmt >= 94_u32 && dxgi_fmt <= 99_u32)
end

# Block dimension in texels (4 for BC1..BC7, 1 for uncompressed).
pub verified total def dxgi_format_block_dim(dxgi_fmt: UInt32) -> dim: UInt64
  ensures dim == 1_u64 || dim == 4_u64
  ensures (dxgi_format_is_bc?(dxgi_fmt) ==> dim == 4_u64)
  ensures (!dxgi_format_is_bc?(dxgi_fmt) ==> dim == 1_u64)

  if dxgi_format_is_bc?(dxgi_fmt)
    4_u64
  else
    1_u64
  end
end

# Bytes per texel (uncompressed) or bytes per 4x4 block (BC1/BC4 = 8B; BC2/BC3/BC5/BC6H/BC7 = 16B).
pub def dxgi_format_block_bytes(dxgi_fmt: UInt32) -> UInt64
  case dxgi_fmt
  when 1_u32, 2_u32, 3_u32, 4_u32                               then 16_u64
  when 5_u32, 6_u32, 7_u32, 8_u32                               then 12_u64
  when 9_u32, 10_u32, 11_u32, 12_u32, 13_u32, 14_u32            then 8_u64
  when 15_u32, 16_u32, 17_u32, 18_u32, 19_u32, 20_u32           then 8_u64
  when 23_u32, 24_u32, 25_u32, 26_u32, 27_u32, 28_u32, 29_u32   then 4_u64
  when 30_u32, 31_u32, 32_u32, 33_u32, 34_u32, 35_u32, 36_u32   then 4_u64
  when 37_u32, 38_u32, 39_u32, 40_u32, 41_u32, 42_u32, 43_u32   then 4_u64
  when 44_u32, 45_u32, 67_u32, 87_u32, 88_u32, 90_u32, 91_u32   then 4_u64
  when 92_u32, 93_u32                                           then 4_u64
  when 48_u32, 49_u32, 50_u32, 51_u32, 52_u32                   then 2_u64
  when 53_u32, 54_u32, 55_u32, 56_u32, 57_u32, 58_u32, 59_u32   then 2_u64
  when 85_u32, 86_u32, 104_u32                                  then 2_u64
  when 60_u32, 61_u32, 62_u32, 63_u32, 64_u32, 65_u32, 103_u32  then 1_u64
  when 70_u32, 71_u32, 72_u32, 79_u32, 80_u32, 81_u32           then 8_u64
  when 73_u32, 74_u32, 75_u32, 76_u32, 77_u32, 78_u32           then 16_u64
  when 82_u32, 83_u32, 84_u32, 94_u32, 95_u32, 96_u32           then 16_u64
  when 97_u32, 98_u32, 99_u32                                   then 16_u64
  when _                                                        then 4_u64
  end
end

# CheckFormatSupport1 flags for WebGPU/Dawn + D3D12 core formats (0-RTT).
pub def dxgi_format_support_flags(dxgi_fmt: UInt32) -> UInt32
  return 0_u32 if dxgi_format_to_vk(dxgi_fmt) == 0_u32
  base = FMT_SUP_TEXTURE2D | FMT_SUP_TEXTURE3D | FMT_SUP_TEXTURECUBE |
         FMT_SUP_SHADER_LOAD | FMT_SUP_SHADER_SAMPLE | FMT_SUP_MIP
  return base | FMT_SUP_CAST_WITHIN_BIT_LAYOUT if dxgi_format_is_typeless?(dxgi_fmt)
  return base if dxgi_format_is_bc?(dxgi_fmt)
  case dxgi_fmt
  when 20_u32, 40_u32, 45_u32, 55_u32
    base | FMT_SUP_DEPTH_STENCIL
  when 103_u32, 104_u32
    FMT_SUP_TEXTURE2D | FMT_SUP_SHADER_LOAD | FMT_SUP_SHADER_SAMPLE
  when 28_u32, 87_u32, 10_u32, 2_u32, 41_u32, 42_u32, 43_u32, 61_u32
    base | FMT_SUP_BUFFER | FMT_SUP_IA_VERTEX_BUFFER | FMT_SUP_RENDER_TARGET |
    FMT_SUP_BLENDABLE | FMT_SUP_TYPED_UAV
  when 29_u32, 91_u32
    base | FMT_SUP_RENDER_TARGET | FMT_SUP_BLENDABLE
  when 57_u32
    base | FMT_SUP_BUFFER | FMT_SUP_IA_VERTEX_BUFFER | FMT_SUP_IA_INDEX_BUFFER | FMT_SUP_TYPED_UAV
  when _
    base | FMT_SUP_BUFFER | FMT_SUP_IA_VERTEX_BUFFER | FMT_SUP_RENDER_TARGET | FMT_SUP_BLENDABLE
  end
end

# Exact WDK D3D12DDI_FORMAT_SUPPORT_* flags returned by pfnCheckFormatSupport.
pub def d3d12_ddi_format_support_flags(dxgi_fmt: UInt32) -> UInt32
  return 0_u32 if dxgi_format_to_vk(dxgi_fmt) == 0_u32
  return D3D12DDI_FMT_SHADER_SAMPLE if dxgi_format_is_typeless?(dxgi_fmt)
  return D3D12DDI_FMT_SHADER_SAMPLE | D3D12DDI_FMT_SHADER_GATHER if dxgi_format_is_bc?(dxgi_fmt)
  case dxgi_fmt
  when 20_u32, 40_u32, 45_u32, 55_u32
    D3D12DDI_FMT_SHADER_SAMPLE
  when 28_u32, 87_u32, 10_u32, 2_u32, 41_u32, 42_u32, 43_u32, 61_u32
    D3D12DDI_FMT_SHADER_SAMPLE | D3D12DDI_FMT_RENDERTARGET | D3D12DDI_FMT_BLENDABLE |
    D3D12DDI_FMT_VERTEX_BUFFER | D3D12DDI_FMT_UAV_WRITES | D3D12DDI_FMT_BUFFER |
    D3D12DDI_FMT_LOGIC_OP | D3D12DDI_FMT_SHADER_GATHER | D3D12DDI_FMT_UAV_READS
  when 29_u32, 91_u32
    D3D12DDI_FMT_SHADER_SAMPLE | D3D12DDI_FMT_RENDERTARGET | D3D12DDI_FMT_BLENDABLE | D3D12DDI_FMT_SHADER_GATHER
  when _
    D3D12DDI_FMT_SHADER_SAMPLE | D3D12DDI_FMT_RENDERTARGET | D3D12DDI_FMT_BLENDABLE |
    D3D12DDI_FMT_VERTEX_BUFFER | D3D12DDI_FMT_BUFFER
  end
end

# ============================================================================
# 4. Formally Verified 256B Row Pitch & 512B Placement GetCopyableFootprints
# ============================================================================

pub struct CopyableFootprintResult
  offset: UInt64
  row_pitch: UInt64
  num_rows: UInt64
  total_bytes: UInt64
  next_placement_offset: UInt64
end

pub verified total def align_up_256(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 255_u64
  ensures  res >= v
  ensures  res - v < 256_u64
  ensures  (res % 256_u64) == 0_u64

  ((v + 255_u64) / 256_u64) * 256_u64
end

pub verified total def align_up_512(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 511_u64
  ensures  res >= v
  ensures  res - v < 512_u64
  ensures  (res % 512_u64) == 0_u64

  ((v + 511_u64) / 512_u64) * 512_u64
end

pub verified total def align_up_pow2_generic(v: UInt64, align: UInt64) -> res: UInt64
  requires align == 4096_u64 || align == 65536_u64 || align == 4194304_u64
  requires v <= UInt64::MAX - align
  ensures  res >= v
  ensures  res - v < align
  ensures  (align == 4096_u64 ==> (res % 4096_u64) == 0_u64)
  ensures  (align == 65536_u64 ==> (res % 65536_u64) == 0_u64)
  ensures  (align == 4194304_u64 ==> (res % 4194304_u64) == 0_u64)

  if align == 4096_u64
    ((v + 4095_u64) / 4096_u64) * 4096_u64
  elsif align == 65536_u64
    ((v + 65535_u64) / 65536_u64) * 65536_u64
  else
    ((v + 4194303_u64) / 4194304_u64) * 4194304_u64
  end
end

# Formally proves block count for uncompressed (bdim=1) or BC1-BC7 4x4 (bdim=4) extents.
pub verified total def footprint_blocks_for_extent(extent: UInt64, bdim: UInt64) -> blocks: UInt64
  requires extent >= 1_u64 && extent <= 16384_u64
  requires bdim == 1_u64 || bdim == 4_u64
  ensures  blocks >= 1_u64 && blocks <= extent
  ensures  (bdim == 1_u64 ==> blocks == extent)
  ensures  (bdim == 4_u64 ==> blocks * 4_u64 >= extent && blocks * 4_u64 < extent + 4_u64)

  if bdim == 4_u64
    (extent + 3_u64) / 4_u64
  else
    extent
  end
end

# Formally proves 256-byte row pitch alignment for D3D12 GetCopyableFootprints!
pub verified total def footprint_row_pitch_aligned(unaligned_row_bytes: UInt64) -> row_pitch: UInt64
  requires unaligned_row_bytes >= 1_u64 && unaligned_row_bytes <= 262_144_u64
  ensures  (row_pitch % 256_u64) == 0_u64
  ensures  row_pitch >= unaligned_row_bytes
  ensures  row_pitch - unaligned_row_bytes < 256_u64
  ensures  row_pitch >= 256_u64 && row_pitch <= 262_144_u64

  align_up_256(unaligned_row_bytes)
end

# Formally proves 512-byte placement offset alignment for D3D12 GetCopyableFootprints!
pub verified total def footprint_placement_offset(base_offset: UInt64) -> placed_off: UInt64
  requires base_offset <= 1_073_741_824_u64
  ensures  (placed_off % 512_u64) == 0_u64
  ensures  placed_off >= base_offset
  ensures  placed_off - base_offset < 512_u64

  align_up_512(base_offset)
end

# Formally proves 512-byte next subresource placement offset alignment & monotonicity!
pub verified total def footprint_next_placement_offset(placed_off: UInt64, total_bytes: UInt64) -> next_off: UInt64
  requires (placed_off % 512_u64) == 0_u64
  requires placed_off <= 1_073_742_336_u64
  requires total_bytes >= 256_u64 && total_bytes <= 4_294_967_296_u64
  ensures  (next_off % 512_u64) == 0_u64
  ensures  next_off >= placed_off + total_bytes
  ensures  next_off - (placed_off + total_bytes) < 512_u64

  align_up_512(placed_off + total_bytes)
end

pub def compute_copyable_footprint(
  base_offset: UInt64,
  width: UInt64,
  height: UInt64,
  depth: UInt64,
  dxgi_fmt: UInt32
) -> CopyableFootprintResult
  bdim = dxgi_format_block_dim(dxgi_fmt)
  bpb = dxgi_format_block_bytes(dxgi_fmt)
  w = if width == 0_u64 then 1_u64 elsif width > 16384_u64 then 16384_u64 else width end
  h = if height == 0_u64 then 1_u64 elsif height > 16384_u64 then 16384_u64 else height end
  d = if depth == 0_u64 then 1_u64 elsif depth > 2048_u64 then 2048_u64 else depth end
  bo = if base_offset > 1_073_741_824_u64 then 1_073_741_824_u64 else base_offset end
  placed_off = footprint_placement_offset(bo)
  blocks_w = footprint_blocks_for_extent(w, bdim)
  blocks_h = footprint_blocks_for_extent(h, bdim)
  unaligned_row = blocks_w * bpb
  row_pitch = footprint_row_pitch_aligned(unaligned_row)
  total = row_pitch * blocks_h * d
  total_clamped = if total > 4_294_967_296_u64 then 4_294_967_296_u64 else total end
  next_off = footprint_next_placement_offset(placed_off, total_clamped)
  CopyableFootprintResult.new(
    offset: placed_off,
    row_pitch: row_pitch,
    num_rows: blocks_h,
    total_bytes: total,
    next_placement_offset: next_off
  )
end

# Verified subresource index bijectivity for standard 1..16 mip levels (linear per mip count).
pub verified total def d3d12_subresource_index_4mip(
  mip_slice: UInt32,
  array_slice: UInt32
) -> idx: UInt32
  requires mip_slice < 4_u32
  requires array_slice < 2048_u32
  ensures  idx == mip_slice + array_slice * 4_u32
  ensures  (idx % 4_u32) == mip_slice
  ensures  (idx / 4_u32) == array_slice

  mip_slice + array_slice * 4_u32
end

# Formally proves resource allocation alignment (64 KiB standard / 4 MiB MSAA).
pub verified total def compute_resource_alloc_aligned_size(
  raw_bytes: UInt64,
  sample_count: UInt32
) -> aligned_sz: UInt64
  requires raw_bytes >= 1_u64 && raw_bytes <= 1_073_741_824_u64
  requires sample_count == 1_u32 || sample_count == 2_u32 || sample_count == 4_u32 || sample_count == 8_u32
  ensures  (sample_count == 1_u32 ==> (aligned_sz % 65536_u64) == 0_u64 && aligned_sz >= 65536_u64)
  ensures  (sample_count > 1_u32 ==> (aligned_sz % 4194304_u64) == 0_u64 && aligned_sz >= 4194304_u64)

  align = if sample_count > 1_u32 then D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT else D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT end
  align_up_pow2_generic(raw_bytes * sample_count.to_u64, align)
end

# Computes 16-byte D3D12DDI_RESOURCE_ALLOCATION_INFO for sret GetResourceAllocationInfo.
pub def compute_resource_allocation_info(
  width: UInt64,
  height: UInt64,
  depth_or_layers: UInt64,
  dxgi_fmt: UInt32,
  sample_count: UInt32
) -> uabi.D3D12DDI_RESOURCE_ALLOCATION_INFO
  fp = compute_copyable_footprint(0_u64, width, height, depth_or_layers, dxgi_fmt)
  align = if sample_count > 1_u32 then D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT else D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT end
  raw_clamped = if fp.total_bytes > 1_073_741_824_u64 then 1_073_741_824_u64 else fp.total_bytes end
  aligned_sz = compute_resource_alloc_aligned_size(raw_clamped, sample_count)
  uabi.D3D12DDI_RESOURCE_ALLOCATION_INFO.new(size_in_bytes: aligned_sz, alignment: align)
end

# WebGPU / D3D12 security contract: new non-opened committed/placed resources MUST be zero-initialized.
pub verified total def resource_needs_zero_init?(is_opened_shared: Bool, has_initial_data: Bool) -> res: Bool
  ensures res == (!is_opened_shared && !has_initial_data)

  !is_opened_shared && !has_initial_data
end

# Pure bit-level IEEE-754 Float32 -> UNORM8 (0..255, round-to-nearest), zero x87/SSE dependence.
pub def f32_bits_to_unorm8(bits: UInt32) -> UInt32
  return 0_u32 if (bits & 0x8000_0000_u32) != 0_u32
  exp_raw = (bits >> 23_u32) & 0xFF_u32
  return 255_u32 if exp_raw >= 127_u32
  return 0_u32 if exp_raw < 118_u32
  mant: UInt64 = (0x80_0000_u32 | (bits & 0x7F_FFFF_u32)).to_u64
  shift: UInt64 = (23_u32 + (127_u32 - exp_raw)).to_u64
  half: UInt64 = 1_u64 << (shift - 1_u64)
  scaled = (mant * 255_u64 + half) >> shift
  if scaled > 255_u64 then 255_u32 else scaled.to_u32 end
end

pub def pack_rgba_unorm8_from_f32_bits(r_bits: UInt32, g_bits: UInt32, b_bits: UInt32, a_bits: UInt32) -> UInt32
  r = f32_bits_to_unorm8(r_bits)
  g = f32_bits_to_unorm8(g_bits)
  b = f32_bits_to_unorm8(b_bits)
  a = f32_bits_to_unorm8(a_bits)
  r | (g << 8_u32) | (b << 16_u32) | (a << 24_u32)
end
