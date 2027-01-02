# Helios Client Core — Comprehensive Unit, Wire-Parity & Cross-ABI Test Suite
# Owns:    Full test coverage for win_heap, wddm_abi, dxgi_formats, win_shm_transport, vk_wire_client
# Flow:    DM_ALLOC_DEBUG=1 dm test tests/client_core_test.dm
# Failure: fails on any ABI drift, constant mismatch, ring/arena bug, or memory leak
# Debug:   Also cross-checked against helios/tests/abi_verify/extract_c_abi.py for x64 & x86

module HeliosClientCoreTests

import std.test as test
import helios_shm.constants as shm_c
import helios_proto.opcodes as op
import helios_proto.handle as ph
import src.win_heap as wheap
import src.wddm_abi as abi
import src.dxgi_formats as fmt
import src.win_shm_transport as tr
import src.vk_wire_client as vkw
import src.blake3_fs as b3
import src.vk_gpu_wire as wire
import src.vk_gpu_client as gpu_cli
import src.main as cmain

# ============================================================================
# 1. `win_heap` Tests: Aligned Alloc, Zeroed, Realloc, Free & Bounds
# ============================================================================

def test_win_heap_aligned_alloc_realloc_free!
  test.eq!(wheap.win_heap_align_valid?(1_u64), true)
  test.eq!(wheap.win_heap_align_valid?(16_u64), true)
  test.eq!(wheap.win_heap_align_valid?(64_u64), true)
  test.eq!(wheap.win_heap_align_valid?(4096_u64), true)
  test.eq!(wheap.win_heap_align_valid?(65536_u64), true)
  test.eq!(wheap.win_heap_align_valid?(0_u64), false)
  test.eq!(wheap.win_heap_align_valid?(3_u64), false)
  test.eq!(wheap.win_heap_align_valid?(131072_u64), false)

  mut aligns: FixedArray[UInt64, 4] = FixedArray.filled(16_u64)
  aligns[0] = 16_u64
  aligns[1] = 64_u64
  aligns[2] = 256_u64
  aligns[3] = 4096_u64

  for idx in 0...4
    al = aligns[idx]
    p = trusted(reason: "test win_heap_alloc_zeroed") do
      wheap.win_heap_alloc_zeroed(512_u64, al)
    end
    test.eq!(Ffi.null?(p), false)
    addr = trusted(reason: "inspect win_heap pointer alignment") do
      wheap.fs_ptr_to_u64(p)
    end
    test.eq!(addr % al, 0_u64)
    first_word = trusted(reason: "read zeroed first u64") do Mem.volatile_read_u64(p) end
    last_word = trusted(reason: "read zeroed last u64") do Mem.volatile_read_u64(Ffi.ptr_add(p, 504)) end
    test.eq!(first_word, 0_u64)
    test.eq!(last_word, 0_u64)
    trusted(reason: "write realloc sentinel") do
      Mem.volatile_write_u64(p, 0xCAFE_BABE_1234_5678_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(p, 504), 0xDEAD_BEEF_9988_7766_u64)
    end
    p2 = trusted(reason: "test win_heap_realloc") do
      wheap.win_heap_realloc(p, 512_u64, 1024_u64, al)
    end
    test.eq!(Ffi.null?(p2), false)
    addr2 = trusted(reason: "inspect realloc pointer alignment") do wheap.fs_ptr_to_u64(p2) end
    test.eq!(addr2 % al, 0_u64)
    v0 = trusted(reason: "verify preserved first u64") do Mem.volatile_read_u64(p2) end
    v1 = trusted(reason: "verify preserved tail u64") do Mem.volatile_read_u64(Ffi.ptr_add(p2, 504)) end
    test.eq!(v0, 0xCAFE_BABE_1234_5678_u64)
    test.eq!(v1, 0xDEAD_BEEF_9988_7766_u64)
    trusted(reason: "free test win_heap block") do
      wheap.win_heap_free(p2, 1024_u64, al)
    end
  end

  bad_p = trusted(reason: "test win_heap invalid align") do wheap.win_heap_alloc(64_u64, 3_u64) end
  test.eq!(Ffi.null?(bad_p), true)
  test.eq!(wheap.win_qpc_freq > 0_u64, true)
end

# ============================================================================
# 2. `wddm_abi` Tests: Exact Sizes, Offsets, Constructors & Escape Bounds
# ============================================================================

def test_wddm_abi_layouts_and_constructors!
  test.eq!(abi.verify_wddm_abi_layouts, true)
  test.eq!(Mem.size_of[abi.HeliosUmdPrivateDriverData](), 64_u64)
  test.eq!(Mem.size_of[abi.HeliosDmaPrivateData](), 48_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeHeader](), 24_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeMapShm](), 64_u64)

  umd = abi.HeliosUmdPrivateDriverData.create(
    42_u64, 1920_u32, 1080_u32, 1_u32, 1_u32,
    fmt.DXGI_FORMAT_B8G8R8A8_UNORM, fmt.VK_FORMAT_B8G8R8A8_UNORM,
    7680_u32, 1_u32, abi.UMD_PRIV_FLAG_PRIMARY | abi.UMD_PRIV_FLAG_SHARED, 0x20_u32, 8294400_u64
  )
  test.eq!(umd.valid?, true)
  test.eq!(umd.global_surf_id, 42_u64)

  dma = abi.HeliosDmaPrivateData.create(
    abi.DMA_OP_PRESENT_PRIMARY, abi.DMA_FLAG_VSYNC | abi.DMA_FLAG_WAIT_SEM,
    77_u64, 1001_u64, 42_u64, 320_u32, 9_u32
  )
  test.eq!(dma.valid?, true)
  test.eq!(abi.dma_sync_slot_valid?(320_u32), true)
  test.eq!(abi.dma_sync_slot_valid?(383_u32), true)
  test.eq!(abi.dma_sync_slot_valid?(abi.DMA_SYNC_SLOT_NONE), true)
  test.eq!(abi.dma_sync_slot_valid?(319_u32), false)
  test.eq!(abi.dma_sync_slot_valid?(384_u32), false)

  test.eq!(abi.escape_map_range_valid?(0_u64, 16777216_u64, 268435456_u64), true)
  test.eq!(abi.escape_map_range_valid?(1_u64, 4096_u64, 268435456_u64), false)
  test.eq!(abi.escape_map_range_valid?(0_u64, 0_u64, 268435456_u64), false)
  test.eq!(cmain.verify_wow64_escape_map_always_valid?(268435456_u64, 67108864_u64), true)
  test.eq!(tr.WOW64_MAX_VIEW_BYTES, 134217728_u64)
  test.eq!(tr.wow64_clamped_view_len(2147483648_u64, tr.WOW64_MAX_VIEW_BYTES), 134217728_u64)
  test.eq!(cmain.verify_wow64_escape_map_always_valid?(2147483648_u64, tr.WOW64_MAX_VIEW_BYTES), true)
  # Overflow/underflow-free span check (#830 WoW64 shm_len=64MiB < ba_sz=128MiB)
  test.eq!(tr.shm_span_in_bounds?(67108864_u64, 134217728_u64, 67108864_u64), false)
  test.eq!(tr.shm_span_in_bounds?(0x24000_u64, 134217728_u64, 67108864_u64), false)
  test.eq!(tr.shm_span_in_bounds?(UInt64::MAX - 8_u64, 16_u64, UInt64::MAX), false)
  test.eq!(tr.shm_span_in_bounds?(4096_u64, 4096_u64, 8192_u64), true)
  test.eq!(cmain.verify_win_heap_overaligned_in_bounds?(0x10000_u64, 512_u64, 4096_u64), true)
end

# ============================================================================
# 3. `dxgi_formats` Tests: DWM + ANGLE + BC1..BC7 + NV12/P010 + Pitch Math
# ============================================================================

def test_dxgi_formats_and_pitch_math!
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_B8G8R8A8_UNORM), fmt.VK_FORMAT_B8G8R8A8_UNORM)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), fmt.VK_FORMAT_B8G8R8A8_SRGB)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_R8G8B8A8_UNORM), fmt.VK_FORMAT_R8G8B8A8_UNORM)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_R16G16B16A16_FLOAT), fmt.VK_FORMAT_R16G16B16A16_SFLOAT)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_D24_UNORM_S8_UINT), fmt.VK_FORMAT_D24_UNORM_S8_UINT)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_D32_FLOAT), fmt.VK_FORMAT_D32_SFLOAT)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_A8_UNORM), fmt.VK_FORMAT_R8_UNORM)
  test.eq!(fmt.dxgi_format_needs_a8_swizzle?(fmt.DXGI_FORMAT_A8_UNORM), true)
  test.eq!(fmt.dxgi_format_needs_a8_swizzle?(fmt.DXGI_FORMAT_R8_UNORM), false)

  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_BC1_UNORM), fmt.VK_FORMAT_BC1_RGBA_UNORM_BLOCK)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_BC7_UNORM), fmt.VK_FORMAT_BC7_UNORM_BLOCK)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_BC7_UNORM_SRGB), fmt.VK_FORMAT_BC7_SRGB_BLOCK)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_NV12), fmt.VK_FORMAT_G8_B8R8_2PLANE_420_UNORM)
  test.eq!(fmt.dxgi_to_vk_format(fmt.DXGI_FORMAT_P010), fmt.VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16)
  test.eq!(fmt.dxgi_to_vk_format(9999_u32), fmt.VK_FORMAT_UNDEFINED)

  test.eq!(fmt.dxgi_format_is_bc?(fmt.DXGI_FORMAT_BC1_UNORM), true)
  test.eq!(fmt.dxgi_format_is_bc?(fmt.DXGI_FORMAT_BC7_UNORM_SRGB), true)
  test.eq!(fmt.dxgi_format_is_bc?(fmt.DXGI_FORMAT_B8G8R8A8_UNORM), false)
  test.eq!(fmt.dxgi_format_is_depth_stencil?(fmt.DXGI_FORMAT_D24_UNORM_S8_UINT), true)
  test.eq!(fmt.dxgi_format_is_srgb?(fmt.DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), true)
  test.eq!(fmt.dxgi_format_is_planar_yuv?(fmt.DXGI_FORMAT_NV12), true)
  test.eq!(fmt.dxgi_format_is_planar_yuv?(fmt.DXGI_FORMAT_P010), true)

  test.eq!(fmt.dxgi_format_block_dim(fmt.DXGI_FORMAT_BC7_UNORM), 4_u64)
  test.eq!(fmt.dxgi_format_block_bytes(fmt.DXGI_FORMAT_BC1_UNORM), 8_u64)
  test.eq!(fmt.dxgi_format_block_bytes(fmt.DXGI_FORMAT_BC7_UNORM), 16_u64)
  test.eq!(fmt.dxgi_format_block_bytes(fmt.DXGI_FORMAT_B8G8R8A8_UNORM), 4_u64)

  test.eq!(fmt.calc_subresource(3_u32, 2_u32, 8_u32), 19_u32)
  test.eq!(fmt.mip_extent(1920_u32, 0_u32), 1920_u32)
  test.eq!(fmt.mip_extent(1920_u32, 1_u32), 960_u32)
  test.eq!(fmt.mip_extent(16_u32, 10_u32), 1_u32)
  test.eq!(fmt.calc_row_pitch(13_u64, 4_u64, 16_u64), 64_u64)
  test.eq!(fmt.calc_slice_pitch(64_u64, 9_u64, 4_u64), 192_u64)

  nv12 = fmt.calc_nv12_plane_layout(1920_u64, 1080_u64)
  test.eq!(nv12.y_pitch, 1920_u64)
  test.eq!(nv12.y_size, 2073600_u64)
  test.eq!(nv12.uv_offset, 2073600_u64)
  test.eq!(nv12.uv_size, 1036800_u64)
  test.eq!(nv12.total_bytes, 3110400_u64)
  test.eq!(fmt.calc_planar_yuv_total_bytes(1920_u64, 1080_u64, 1_u64), 3110400_u64)
  test.eq!(fmt.calc_planar_yuv_total_bytes(1920_u64, 1080_u64, 2_u64), 6220800_u64)
  test.eq!(cmain.verify_bc7_pitch_and_subresource?(1920_u64, 2_u32, 5_u32), true)
end

# ============================================================================
# 4. Constant Parity Gate vs Live `helios-shm` & `helios-proto`
# ============================================================================

def test_constant_parity_against_live_shm_and_proto!
  test.eq!(tr.HELIOS_SHM_MAGIC_U32, shm_c.HELIOS_SHM_MAGIC_U32)
  test.eq!(tr.SB_OFF_MAGIC, shm_c.SB_OFF_MAGIC)
  test.eq!(tr.SB_OFF_QUEUE_COUNT, shm_c.SB_OFF_QUEUE_COUNT)
  test.eq!(tr.SB_OFF_STATUS_BLOCK_OFFSET, shm_c.SB_OFF_STATUS_BLOCK_OFFSET)
  test.eq!(tr.SB_OFF_QUEUE_TABLE_OFFSET, shm_c.SB_OFF_QUEUE_TABLE_OFFSET)
  test.eq!(tr.SB_OFF_BULK_ARENA_OFFSET, shm_c.SB_OFF_BULK_ARENA_OFFSET)
  test.eq!(tr.SB_OFF_BULK_ARENA_SIZE, shm_c.SB_OFF_BULK_ARENA_SIZE)
  test.eq!(tr.SB_OFF_COHERENT_HEAP_OFFSET, shm_c.SB_OFF_COHERENT_HEAP_OFFSET)
  test.eq!(tr.SB_OFF_COHERENT_HEAP_SIZE, shm_c.SB_OFF_COHERENT_HEAP_SIZE)
  test.eq!(tr.SB_OFF_MAX_INLINE_PACKET_BYTES, shm_c.SB_OFF_MAX_INLINE_PACKET_BYTES)
  test.eq!(tr.SB_OFF_ACTIVE_FEATURES, shm_c.SB_OFF_ACTIVE_FEATURES)
  test.eq!(tr.HSB_OFF_KMD_FENCE_COMPLETED, shm_c.HSB_OFF_KMD_FENCE_COMPLETED)
  test.eq!(tr.HSB_OFF_KMD_FENCE_NODE1_COMPLETED, shm_c.HSB_OFF_KMD_FENCE_NODE1_COMPLETED)
  test.eq!(tr.HSB_OFF_KMD_VSYNC_SEQ, shm_c.HSB_OFF_KMD_VSYNC_SEQ)
  test.eq!(tr.HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID, shm_c.HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID)
  test.eq!(tr.HSB_OFF_KMD_ACTIVE_PRESENT_ID, shm_c.HSB_OFF_KMD_ACTIVE_PRESENT_ID)
  test.eq!(tr.HSB_OFF_SYNC_SLOTS, shm_c.HSB_OFF_SYNC_SLOTS)
  test.eq!(tr.QPC_OFF_CMD_HEAD, shm_c.QPC_OFF_CMD_HEAD)
  test.eq!(tr.QPC_OFF_CMD_TAIL, shm_c.QPC_OFF_CMD_TAIL)
  test.eq!(tr.QPC_OFF_COMP_HEAD, shm_c.QPC_OFF_COMP_HEAD)
  test.eq!(tr.QPC_OFF_COMP_TAIL, shm_c.QPC_OFF_COMP_TAIL)
  test.eq!(tr.BAH_OFF_QUEUES, shm_c.BAH_OFF_QUEUES)
  test.eq!(tr.BQC_STRIDE, shm_c.BQC_STRIDE)
  test.eq!(tr.BQC_OFF_G2H, shm_c.BQC_OFF_G2H)
  test.eq!(tr.BQC_OFF_H2G, shm_c.BQC_OFF_H2G)
  test.eq!(tr.BSAC_OFF_HEAD, shm_c.BSAC_OFF_HEAD)
  test.eq!(tr.BSAC_OFF_TAIL, shm_c.BSAC_OFF_TAIL)

  test.eq!(vkw.OP_VK_WRITE_MEMORY_RANGE, op.OP_VK_WRITE_MEMORY_RANGE)
  test.eq!(vkw.OP_VK_READ_MEMORY_RANGE, op.OP_VK_READ_MEMORY_RANGE)
  test.eq!(vkw.OP_VK_EXPORT_SHARED_SURFACE, op.OP_VK_EXPORT_SHARED_SURFACE)
  test.eq!(vkw.OP_VK_IMPORT_SHARED_SURFACE, op.OP_VK_IMPORT_SHARED_SURFACE)
  test.eq!(vkw.OP_VK_SYNC_SHARED_SURFACE, op.OP_VK_SYNC_SHARED_SURFACE)
  test.eq!(vkw.OP_VK_EXPORT_SHARED_SYNC, op.OP_VK_EXPORT_SHARED_SYNC)
  test.eq!(vkw.OP_VK_IMPORT_SHARED_SYNC, op.OP_VK_IMPORT_SHARED_SYNC)
  test.eq!(vkw.OP_VK_CREATE_SHADER_MODULE, op.OP_VK_CREATE_SHADER_MODULE)
  test.eq!(vkw.OP_VK_CREATE_SHADER_MODULE_BY_HASH, op.OP_VK_CREATE_SHADER_MODULE_BY_HASH)
  test.eq!(vkw.OP_VK_QUEUE_SUBMIT2, op.OP_VK_QUEUE_SUBMIT2)

  # Full `vk_gpu_wire` DXVK-wire opcode parity vs live `helios_proto.opcodes`
  test.eq!(wire.OP_CTRL_CREATE_CONTEXT, op.OP_CTRL_CREATE_CONTEXT)
  test.eq!(wire.OP_CTRL_DESTROY_CONTEXT, op.OP_CTRL_DESTROY_CONTEXT)
  test.eq!(wire.OP_VK_CREATE_DEVICE, op.OP_VK_CREATE_DEVICE)
  test.eq!(wire.OP_VK_DESTROY_DEVICE, op.OP_VK_DESTROY_DEVICE)
  test.eq!(wire.OP_VK_ALLOCATE_MEMORY, op.OP_VK_ALLOCATE_MEMORY)
  test.eq!(wire.OP_VK_REGISTER_SHM_MEMORY, op.OP_VK_REGISTER_SHM_MEMORY)
  test.eq!(wire.OP_VK_FREE_MEMORY, op.OP_VK_FREE_MEMORY)
  test.eq!(wire.OP_VK_WRITE_MEMORY_RANGE, op.OP_VK_WRITE_MEMORY_RANGE)
  test.eq!(wire.OP_VK_READ_MEMORY_RANGE, op.OP_VK_READ_MEMORY_RANGE)
  test.eq!(wire.OP_VK_CREATE_BUFFER, op.OP_VK_CREATE_BUFFER)
  test.eq!(wire.OP_VK_DESTROY_BUFFER, op.OP_VK_DESTROY_BUFFER)
  test.eq!(wire.OP_VK_GET_BUFFER_MEM_REQS, op.OP_VK_GET_BUFFER_MEM_REQS)
  test.eq!(wire.OP_VK_BIND_BUFFER_MEMORY2, op.OP_VK_BIND_BUFFER_MEMORY2)
  test.eq!(wire.OP_VK_CREATE_IMAGE, op.OP_VK_CREATE_IMAGE)
  test.eq!(wire.OP_VK_DESTROY_IMAGE, op.OP_VK_DESTROY_IMAGE)
  test.eq!(wire.OP_VK_GET_IMAGE_MEM_REQS, op.OP_VK_GET_IMAGE_MEM_REQS)
  test.eq!(wire.OP_VK_BIND_IMAGE_MEMORY2, op.OP_VK_BIND_IMAGE_MEMORY2)
  test.eq!(wire.OP_VK_CREATE_IMAGE_VIEW, op.OP_VK_CREATE_IMAGE_VIEW)
  test.eq!(wire.OP_VK_DESTROY_IMAGE_VIEW, op.OP_VK_DESTROY_IMAGE_VIEW)
  test.eq!(wire.OP_VK_CREATE_SAMPLER, op.OP_VK_CREATE_SAMPLER)
  test.eq!(wire.OP_VK_DESTROY_SAMPLER, op.OP_VK_DESTROY_SAMPLER)
  test.eq!(wire.OP_VK_EXPORT_SHARED_SURFACE, op.OP_VK_EXPORT_SHARED_SURFACE)
  test.eq!(wire.OP_VK_IMPORT_SHARED_SURFACE, op.OP_VK_IMPORT_SHARED_SURFACE)
  test.eq!(wire.OP_VK_SYNC_SHARED_SURFACE, op.OP_VK_SYNC_SHARED_SURFACE)
  test.eq!(wire.OP_VK_CREATE_SHADER_MODULE, op.OP_VK_CREATE_SHADER_MODULE)
  test.eq!(wire.OP_VK_CREATE_SHADER_MODULE_BY_HASH, op.OP_VK_CREATE_SHADER_MODULE_BY_HASH)
  test.eq!(wire.OP_VK_DESTROY_SHADER_MODULE, op.OP_VK_DESTROY_SHADER_MODULE)
  test.eq!(wire.OP_VK_CREATE_DESC_SET_LAYOUT, op.OP_VK_CREATE_DESC_SET_LAYOUT)
  test.eq!(wire.OP_VK_DESTROY_DESC_SET_LAYOUT, op.OP_VK_DESTROY_DESC_SET_LAYOUT)
  test.eq!(wire.OP_VK_CREATE_DESC_POOL, op.OP_VK_CREATE_DESC_POOL)
  test.eq!(wire.OP_VK_DESTROY_DESC_POOL, op.OP_VK_DESTROY_DESC_POOL)
  test.eq!(wire.OP_VK_ALLOCATE_DESC_SETS, op.OP_VK_ALLOCATE_DESC_SETS)
  test.eq!(wire.OP_VK_UPDATE_DESC_SETS, op.OP_VK_UPDATE_DESC_SETS)
  test.eq!(wire.OP_VK_CREATE_PIPELINE_LAYOUT, op.OP_VK_CREATE_PIPELINE_LAYOUT)
  test.eq!(wire.OP_VK_DESTROY_PIPELINE_LAYOUT, op.OP_VK_DESTROY_PIPELINE_LAYOUT)
  test.eq!(wire.OP_VK_CREATE_GRAPHICS_PIPELINES, op.OP_VK_CREATE_GRAPHICS_PIPELINES)
  test.eq!(wire.OP_VK_CREATE_COMPUTE_PIPELINES, op.OP_VK_CREATE_COMPUTE_PIPELINES)
  test.eq!(wire.OP_VK_DESTROY_PIPELINE, op.OP_VK_DESTROY_PIPELINE)
  test.eq!(wire.OP_VK_CREATE_FENCE, op.OP_VK_CREATE_FENCE)
  test.eq!(wire.OP_VK_DESTROY_FENCE, op.OP_VK_DESTROY_FENCE)
  test.eq!(wire.OP_VK_RESET_FENCES, op.OP_VK_RESET_FENCES)
  test.eq!(wire.OP_VK_WAIT_FOR_FENCES, op.OP_VK_WAIT_FOR_FENCES)
  test.eq!(wire.OP_VK_CREATE_SEMAPHORE, op.OP_VK_CREATE_SEMAPHORE)
  test.eq!(wire.OP_VK_DESTROY_SEMAPHORE, op.OP_VK_DESTROY_SEMAPHORE)
  test.eq!(wire.OP_VK_QUEUE_SUBMIT2, op.OP_VK_QUEUE_SUBMIT2)
end

# ============================================================================
# 5. `win_shm_transport` Live SHM Ring, Wrap-Around, BulkArena, CL3 & Escape Tests
# ============================================================================

def init_synthetic_shm(base_u64: UInt64)
  trusted(reason: "populate synthetic SHM superblock, QPC, and BulkArena for unit test") do
    b = wheap.fs_u64_to_ptr(base_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAGIC.to_i64), tr.HELIOS_SHM_MAGIC_U32)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_COUNT.to_i64), 2_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_STATUS_BLOCK_OFFSET.to_i64), 0x1000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_QUEUE_TABLE_OFFSET.to_i64), 0x2000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_OFFSET.to_i64), 0x24000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_BULK_ARENA_SIZE.to_i64), 0xD000_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, tr.SB_OFF_MAX_INLINE_PACKET_BYTES.to_i64), 4096_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, tr.SB_OFF_ACTIVE_FEATURES.to_i64), 0xFF_u64)

    q1 = 0x2000_u64 + tr.SHM_QUEUE_PAIR_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_OFFSET).to_i64), 0x4000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_CMD_RING_CAPACITY).to_i64), 65536_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_OFFSET).to_i64), 0x14000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (q1 + tr.QPC_OFF_COMP_RING_CAPACITY).to_i64), 65536_u64)

    bq1 = 0x24000_u64 + tr.BAH_OFF_QUEUES + tr.BQC_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_OFFSET).to_i64), 0x29000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_G2H + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_OFFSET).to_i64), 0x2D000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_CAPACITY).to_i64), 16384_u64)

    hsb = 0x1000_u64
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_VRAM_USED_BYTES).to_i64), 1048576_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_KMD_FENCE_COMPLETED).to_i64), 55_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_KMD_FENCE_NODE1_COMPLETED).to_i64), 12_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_KMD_VSYNC_SEQ).to_i64), 120_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID).to_i64), 77_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_KMD_ACTIVE_PRESENT_ID).to_i64), 999_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(b, (hsb + tr.HSB_OFF_SYNC_SLOTS + 320_u64 * 8_u64).to_i64), 88_u64)
  end
end

static mut G_MOCK_SHM_VA: UInt64 = 0_u64
static mut G_MOCK_SHM_LEN: UInt64 = 262144_u64
static mut G_MOCK_LAST_MAP_FLAGS: UInt32 = 0_u32

#[extern_c(no_unwind, system)]
def mock_kmd_escape_cb(_h_adapter: RawPtr, p_esc: RawPtr) -> Int32
  trusted(reason: "mock KMD pfnEscapeCb handler for unit testing win_shm_transport") do
    data_ptr = Mem.volatile_read_u64(Ffi.ptr_add(p_esc, Mem.offset_of[tr.D3dDdiCbEscape, :p_private_driver_data]().to_i64))
    dp = wheap.fs_u64_to_ptr(data_ptr)
    opcode = Mem.volatile_read_u32(Ffi.ptr_add(dp, 8))
    if opcode == abi.ESC_QUERY_SHM_INFO
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 24), Mem.volatile_read_u64(Mem.addr_of(G_MOCK_SHM_LEN)))
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 32), 2_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    elsif opcode == abi.ESC_LEASE_SHM_QUEUE
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    elsif opcode == abi.ESC_MAP_SHM_USER
      Mem.volatile_write_u32(Mem.addr_of(G_MOCK_LAST_MAP_FLAGS), Mem.volatile_read_u32(Ffi.ptr_add(dp, 56)))
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 40), Mem.volatile_read_u64(Mem.addr_of(G_MOCK_SHM_VA)))
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 48), Mem.volatile_read_u64(Mem.addr_of(G_MOCK_SHM_LEN)))
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    elsif opcode == abi.ESC_ALLOC_GET_GLOBAL_ID
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 32), 0x1234_5678_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(dp, 40), 8294400_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    elsif opcode == abi.ESC_ALLOC_SYNC_SLOT
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 24), 42_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    else
      Mem.volatile_write_u32(Ffi.ptr_add(dp, 16), 0_u32)
    end
  end
  0_i32
end

def test_win_shm_transport_escape_ring_bulk_and_cl3!
  shm_len: UInt64 = 262144_u64
  shm_ptr = trusted(reason: "alloc 256 KiB synthetic SHM buffer") do
    wheap.win_heap_alloc_zeroed(shm_len, 4096_u64)
  end
  test.eq!(Ffi.null?(shm_ptr), false)
  shm_va = trusted(reason: "convert synthetic SHM ptr to u64") do wheap.fs_ptr_to_u64(shm_ptr) end
  init_synthetic_shm(shm_va)
  trusted(reason: "publish synthetic SHM VA for mock escape") do
    Mem.volatile_write_u64(Mem.addr_of(G_MOCK_SHM_VA), shm_va)
    Mem.volatile_write_u64(Mem.addr_of(G_MOCK_SHM_LEN), shm_len)
  end

  pfn_esc = Ffi.fn_addr(mock_kmd_escape_cb)
  mut trs = match trusted(reason: "attach via mock KMD escape") do
    tr.WinShmTransport.attach_via_escape!(pfn_esc, Ffi.null, Ffi.null, Ffi.null, 0_u64)
  end
    when Some(v) then v
    when None
      test.eq!(true, false)
      return
  end
  test.eq!(trs.queue_id, 1_u32)

  mut gid_resp = abi.HeliosKmdEscapeAllocGlobalId.create(7_u32)
  rc_gid = trusted(reason: "test escape_alloc_get_global_id!") do
    tr.escape_alloc_get_global_id!(pfn_esc, Ffi.null, Ffi.null, Ffi.null, 7_u32, mut gid_resp)
  end
  test.eq!(rc_gid, 0_i32)
  test.eq!(gid_resp.global_surf_id, 0x1234_5678_u64)

  mut slot_resp = abi.HeliosKmdEscapeSyncSlot.create_alloc(0_u64)
  rc_slot = trusted(reason: "test escape_alloc_sync_slot!") do
    tr.escape_alloc_sync_slot!(pfn_esc, Ffi.null, Ffi.null, Ffi.null, 0_u64, mut slot_resp)
  end
  test.eq!(rc_slot, 0_i32)
  test.eq!(slot_resp.sync_slot, 42_u32)

  test.eq!(trs.read_device_lost, false)
  test.eq!(trs.read_vram_used, 1048576_u64)
  test.eq!(trs.read_kmd_fence_completed, 55_u64)
  test.eq!(trs.read_kmd_fence_node1_completed, 12_u64)
  test.eq!(trs.read_kmd_vsync_seq, 120_u64)
  test.eq!(trs.read_kmd_active_primary_surface_id, 77_u32)
  test.eq!(trs.read_kmd_active_present_id, 999_u64)
  test.eq!(trs.read_sync_slot(320_u16), 88_u64)
  test.eq!(trs.poll_sync_slot_until(320_u16, 88_u64, 10_u32), tr.SHM_TR_OK)

  trs.set_context_id!(9_u32)
  trs.set_timeline_sem!(0xABCD_u64, 320_u32)
  test.eq!(trs.next_timeline_milestone!, 1_u64)
  tok = trs.build_dma_sync_token(abi.DMA_OP_PRESENT_PRIMARY, abi.DMA_FLAG_VSYNC, 0x1234_5678_u64, abi.DMA_SYNC_SLOT_NONE)
  test.eq!(tok.valid?, true)
  test.eq!(tok.host_sem_id, 0xABCD_u64)
  test.eq!(tok.target_val, 1_u64)
  test.eq!(tok.global_surf_id, 0x1234_5678_u64)
  test.eq!(tok.sync_slot, 320_u32)
  test.eq!(tok.context_id, 9_u32)

  mut req_bytes: FixedArray[UInt8, 16] = FixedArray.filled(0x5A_u8)
  rc_push = trusted(reason: "push inline CmdRing packet") do
    trs.cmd_ring_try_push!(vkw.OP_VK_SYNC_SHARED_SURFACE, tr.SHM_FLAG_SYNC_REPLY, 1_u64, 9_u64, Mem.addr_of(req_bytes), 16_u64)
  end
  test.eq!(rc_push, tr.SHM_TR_OK)

  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD, 65496_u64)
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_TAIL, 65496_u64)
  rc_wrap = trusted(reason: "push wrapping CmdRing packet") do
    trs.cmd_ring_try_push!(vkw.OP_VK_SYNC_SHARED_SURFACE, 0_u16, 2_u64, 9_u64, Mem.addr_of(req_bytes), 16_u64)
  end
  test.eq!(rc_wrap, tr.SHM_TR_OK)
  nop_op = trusted(reason: "verify OP_NOP_PAD at wrap tail") do
    Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 65496_u64 + 4_u64).to_i64))
  end
  wrap_op = trusted(reason: "verify wrapped opcode at offset 0") do
    Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 4_u64).to_i64))
  end
  test.eq!(nop_op, tr.SHM_OP_NOP_PAD)
  test.eq!(wrap_op, vkw.OP_VK_SYNC_SHARED_SURFACE)

  # Regression tests for 8/16/24-byte OP_NOP_PAD wrap on BOTH CmdRing (1-part & 2-part) and CompRing (#789)
  test.eq!(tr.shm_ring_valid_nop_pad?(8_u64, 8_u64, 48_u64), true)
  test.eq!(tr.shm_ring_valid_nop_pad?(16_u64, 16_u64, 96_u64), true)
  test.eq!(tr.shm_ring_valid_nop_pad?(24_u64, 24_u64, 64_u64), true)
  test.eq!(tr.shm_ring_valid_nop_pad?(4_u64, 8_u64, 48_u64), false)
  test.eq!(tr.shm_ring_valid_nop_pad?(12_u64, 16_u64, 48_u64), false)
  test.eq!(tr.shm_ring_valid_nop_pad?(24_u64, 16_u64, 48_u64), false)
  test.eq!(tr.shm_ring_valid_nop_pad?(16_u64, 16_u64, 8_u64), false)

  # CmdRing wrap at rem = 8, 16, 24 for both `cmd_ring_try_push!` and `cmd_ring_try_push_2part!`:
  # Guard bytes immediately after CmdRing end (CompRing[0..32] at 0x14000..0x14020) MUST stay untouched!
  mut wrap_rems: FixedArray[UInt64, 3] = FixedArray.filled(0_u64)
  wrap_rems[0] = 8_u64
  wrap_rems[1] = 16_u64
  wrap_rems[2] = 24_u64
  guard_pat: UInt64 = 0xA5A5_5A5A_DEAD_BEEF_u64
  for wi in 0...3
    rem = wrap_rems[wi]
    # Test 1-part `cmd_ring_try_push!`
    trusted(reason: "stamp CompRing[0..32] guard bytes before CmdRing wrap") do
      for gi in 0...4
        Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (0x14000_u64 + gi.to_u64 * 8_u64).to_i64), guard_pat)
      end
      # Also stamp trailing bytes inside CmdRing past the 8B sentinel when rem > 8
      if rem > 8_u64
        Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 65536_u64 - rem + 8_u64).to_i64), guard_pat)
      end
    end
    pos = 65536_u64 + (65536_u64 - rem)
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD, pos)
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_TAIL, pos)
    rc_w1 = trusted(reason: "push 1-part CmdRing packet wrapping at rem=8/16/24") do
      trs.cmd_ring_try_push!(vkw.OP_VK_SYNC_SHARED_SURFACE, 0_u16, 100_u64 + rem, 9_u64, Mem.addr_of(req_bytes), 16_u64)
    end
    test.eq!(rc_w1, tr.SHM_TR_OK)
    trusted(reason: "verify 8B OP_NOP_PAD and zero OOB into CompRing") do
      pad_base = Ffi.ptr_add(shm_ptr, (0x4000_u64 + 65536_u64 - rem).to_i64)
      test.eq!(Mem.volatile_read_u32(pad_base), rem.to_u32)
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(pad_base, 4)), tr.SHM_OP_NOP_PAD)
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(pad_base, 6)), 0_u16)
      if rem > 8_u64
        test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(pad_base, 8)), guard_pat)
      end
      for gi in 0...4
        test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(shm_ptr, (0x14000_u64 + gi.to_u64 * 8_u64).to_i64)), guard_pat)
      end
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 4_u64).to_i64)), vkw.OP_VK_SYNC_SHARED_SURFACE)
      test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 8_u64).to_i64)), 100_u64 + rem)
    end
    test.eq!(Atomic.load_u64_acquire(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD), pos + rem + 48_u64)

    # Test 2-part `cmd_ring_try_push_2part!`
    mut p2_hdr: FixedArray[UInt8, 8] = FixedArray.filled(0x33_u8)
    mut p2_body: FixedArray[UInt8, 8] = FixedArray.filled(0x77_u8)
    trusted(reason: "stamp guard bytes before 2-part CmdRing wrap") do
      for gi in 0...4
        Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (0x14000_u64 + gi.to_u64 * 8_u64).to_i64), guard_pat)
      end
      if rem > 8_u64
        Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 65536_u64 - rem + 8_u64).to_i64), guard_pat)
      end
    end
    pos2 = 131072_u64 + (65536_u64 - rem)
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD, pos2)
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_TAIL, pos2)
    rc_w2 = trusted(reason: "push 2-part CmdRing packet wrapping at rem=8/16/24") do
      trs.cmd_ring_try_push_2part!(wire.OP_VK_QUEUE_SUBMIT2, tr.SHM_FLAG_SYNC_REPLY, 200_u64 + rem, 9_u64, Mem.addr_of(p2_hdr), 8_u64, Mem.addr_of(p2_body), 8_u64)
    end
    test.eq!(rc_w2, tr.SHM_TR_OK)
    trusted(reason: "verify 2-part 8B OP_NOP_PAD and zero OOB into CompRing") do
      pad_base = Ffi.ptr_add(shm_ptr, (0x4000_u64 + 65536_u64 - rem).to_i64)
      test.eq!(Mem.volatile_read_u32(pad_base), rem.to_u32)
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(pad_base, 4)), tr.SHM_OP_NOP_PAD)
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(pad_base, 6)), 0_u16)
      if rem > 8_u64
        test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(pad_base, 8)), guard_pat)
      end
      for gi in 0...4
        test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(shm_ptr, (0x14000_u64 + gi.to_u64 * 8_u64).to_i64)), guard_pat)
      end
      test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 4_u64).to_i64)), wire.OP_VK_QUEUE_SUBMIT2)
      test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 32_u64).to_i64)), 0x33_u8)
      test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(shm_ptr, (0x4000_u64 + 40_u64).to_i64)), 0x77_u8)
    end
    test.eq!(Atomic.load_u64_acquire(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD), pos2 + rem + 48_u64)

    # CompRing wrap pop at rem = 8, 16, 24 (exact live #789 scenario: 8B OP_NOP_PAD at cap-rem, reply at 0)
    cpos = 131072_u64 + (65536_u64 - rem)
    reply_seq = 0x3F_u64 + rem
    reply_magic: UInt64 = 0xCAFE_BABE_1234_5678_u64 ^ rem
    trusted(reason: "stage 8B OP_NOP_PAD at CompRing end and real reply at CompRing[0]") do
      pad_p = Ffi.ptr_add(shm_ptr, (0x14000_u64 + 65536_u64 - rem).to_i64)
      Mem.volatile_write_u32(pad_p, rem.to_u32)
      Mem.volatile_write_u16(Ffi.ptr_add(pad_p, 4), tr.SHM_OP_NOP_PAD)
      Mem.volatile_write_u16(Ffi.ptr_add(pad_p, 6), 0_u16)
      r0 = Ffi.ptr_add(shm_ptr, 0x14000)
      Mem.volatile_write_u32(r0, 40_u32)
      Mem.volatile_write_u16(Ffi.ptr_add(r0, 4), wire.OP_VK_CREATE_GRAPHICS_PIPELINES)
      Mem.volatile_write_u16(Ffi.ptr_add(r0, 6), 0_u16)
      Mem.volatile_write_u64(Ffi.ptr_add(r0, 8), reply_seq)
      Mem.volatile_write_u64(Ffi.ptr_add(r0, 16), 9_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(r0, 24), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(r0, 28), 0_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(r0, 32), reply_magic)
    end
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_COMP_TAIL, cpos)
    Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_COMP_HEAD, cpos + rem + 40_u64)
    mut comp_out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    popped = trusted(reason: "pop CompRing reply across 8/16/24-byte OP_NOP_PAD wrap") do
      trs.comp_ring_try_pop!(Mem.addr_of(comp_out), 16_u64)
    end
    match popped
      when Some(ph)
        test.eq!(ph.opcode, wire.OP_VK_CREATE_GRAPHICS_PIPELINES)
        test.eq!(ph.seq_id, reply_seq)
        test.eq!(ph.payload_len, 8_u32)
        got_magic = trusted(reason: "read popped CompRing reply payload") do
          Mem.volatile_read_u64(Mem.addr_of(comp_out))
        end
        test.eq!(got_magic, reply_magic)
      when None
        test.eq!(true, false)
    end
    test.eq!(Atomic.load_u64_acquire(trs.ctrl_addr + tr.QPC_OFF_COMP_TAIL), cpos + rem + 40_u64)
    test.eq!(Atomic.load_u64_acquire(trs.ctrl_addr + tr.QPC_OFF_CONSUMED_COMP_SEQ), reply_seq)
  end

  # Negative check: corrupt OP_NOP_PAD (non-zero flags) MUST be rejected without advancing COMP_TAIL
  bad_cpos = 262144_u64 - 16_u64
  trusted(reason: "stage corrupt OP_NOP_PAD with non-zero flags") do
    pad_p = Ffi.ptr_add(shm_ptr, (0x14000_u64 + 65536_u64 - 16_u64).to_i64)
    Mem.volatile_write_u32(pad_p, 16_u32)
    Mem.volatile_write_u16(Ffi.ptr_add(pad_p, 4), tr.SHM_OP_NOP_PAD)
    Mem.volatile_write_u16(Ffi.ptr_add(pad_p, 6), 1_u16)
  end
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_COMP_TAIL, bad_cpos)
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_COMP_HEAD, bad_cpos + 16_u64)
  mut dummy_out: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
  bad_pop = trusted(reason: "verify corrupt OP_NOP_PAD rejected") do
    trs.comp_ring_try_pop!(Mem.addr_of(dummy_out), 8_u64)
  end
  match bad_pop
    when Some(_) then test.eq!(true, false)
    when None    then test.eq!(Atomic.load_u64_acquire(trs.ctrl_addr + tr.QPC_OFF_COMP_TAIL), bad_cpos)
  end

  mut hdr4: FixedArray[UInt8, 4] = FixedArray.filled(0x11_u8)
  mut body8: FixedArray[UInt8, 8] = FixedArray.filled(0x22_u8)
  g2h_ref = match trusted(reason: "test BulkArena G2H 2-part write") do
    trs.bulk_g2h_write_2part!(Mem.addr_of(hdr4), 4_u64, Mem.addr_of(body8), 8_u64)
  end
    when Some(r) then r
    when None
      test.eq!(true, false)
      return
  end
  test.eq!(g2h_ref.arena_offset, 0_u64)
  test.eq!(g2h_ref.byte_len, 12_u32)

  trusted(reason: "stage synthetic H2G BulkArena reply") do
    h2g_data = Ffi.ptr_add(shm_ptr, 0x2D000)
    Mem.volatile_write_u64(h2g_data, 0x0102_0304_0506_0708_u64)
  end
  bq1 = 0x24000_u64 + tr.BAH_OFF_QUEUES + tr.BQC_STRIDE
  Atomic.store_u64_release(shm_va + bq1 + tr.BQC_OFF_H2G + tr.BSAC_OFF_HEAD, 64_u64)
  mut dst8: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
  h2g_rc = trusted(reason: "test bulk_h2g_read_into!") do
    trs.bulk_h2g_read_into!(tr.ShmBulkRef.new(arena_offset: 0_u64, byte_len: 8_u32, epoch: 0_u32), Mem.addr_of(dst8), 8_u64)
  end
  test.eq!(h2g_rc, tr.SHM_TR_OK)
  test.eq!(dst8[0], 0x08_u8)
  test.eq!(dst8[7], 0x01_u8)

  # Regression: bulk_h2g_read_into! MUST reject oversized > 64 MiB length cleanly before contract call
  h2g_oob_rc = trusted(reason: "verify oversized bulk_h2g_read_into! rejected") do
    trs.bulk_h2g_read_into!(tr.ShmBulkRef.new(arena_offset: 0_u64, byte_len: 134217728_u32, epoch: 0_u32), Mem.addr_of(dst8), 8_u64)
  end
  test.eq!(h2g_oob_rc, tr.SHM_TR_ERR_INVALID)

  # Regression: WoW64 subrange request MUST preserve MAP_SHM_FLAG_WOW64_SUBRANGE even when total_shm_size <= 128 MiB
  trusted(reason: "reset mock map flags") do
    Mem.volatile_write_u32(Mem.addr_of(G_MOCK_LAST_MAP_FLAGS), 0_u32)
  end
  mut tr_wow_flag = match trusted(reason: "attach via mock KMD escape with WoW64 128 MiB cap on 256 KiB SHM") do
    tr.WinShmTransport.attach_via_escape!(pfn_esc, Ffi.null, Ffi.null, Ffi.null, tr.WOW64_MAX_VIEW_BYTES)
  end
    when Some(v) then v
    when None
      test.eq!(true, false)
      return
  end
  got_flags = trusted(reason: "read captured map_flags") do Mem.volatile_read_u32(Mem.addr_of(G_MOCK_LAST_MAP_FLAGS)) end
  test.eq!(got_flags, abi.MAP_SHM_FLAG_WOW64_SUBRANGE)
  trusted(reason: "detach WoW64 flag test transport") do
    tr_wow_flag.detach_via_escape!(pfn_esc, Ffi.null, Ffi.null, Ffi.null)
  end

  # Regression test (#830): WoW64 truncated SHM view where shm_len < ba_sz AND ba_off >= shm_len
  # Previously `ba_off <= shm_len - ba_sz` underflowed UInt64 and AV'd reading unmapped bq_off!
  trusted(reason: "stage 2 GiB superblock BulkArena metadata exceeding 256 KiB mapped view") do
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, tr.SB_OFF_BULK_ARENA_OFFSET.to_i64), 0x4000000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, tr.SB_OFF_BULK_ARENA_SIZE.to_i64), 134217728_u64)
  end
  mut tr_wow_oob = match tr.WinShmTransport.from_mapped_shm(shm_va, shm_len, 1_u32)
    when Some(v) then v
    when None
      test.eq!(true, false)
      return
  end
  test.eq!(tr_wow_oob.ba_sz, 0_u64)
  test.eq!(tr_wow_oob.g2h_cap, 0_u64)
  test.eq!(tr_wow_oob.h2g_cap, 0_u64)
  # BulkArena G2H write must fail cleanly (None), while inline CmdRing push still works!
  match trusted(reason: "verify bulk_g2h_write! returns None when BulkArena unmapped") do
    tr_wow_oob.bulk_g2h_write!(Mem.addr_of(hdr4), 4_u64)
  end
    when Some(_) then test.eq!(true, false)
    when None    then test.eq!(true, true)
  end
  Atomic.store_u64_release(tr_wow_oob.ctrl_addr + tr.QPC_OFF_CMD_HEAD, 0_u64)
  Atomic.store_u64_release(tr_wow_oob.ctrl_addr + tr.QPC_OFF_CMD_TAIL, 0_u64)
  rc_wow_inline = trusted(reason: "verify inline CmdRing still works on WoW64 sub-range") do
    tr_wow_oob.cmd_ring_try_push!(vkw.OP_VK_SYNC_SHARED_SURFACE, 0_u16, 777_u64, 9_u64, Mem.addr_of(req_bytes), 16_u64)
  end
  test.eq!(rc_wow_inline, tr.SHM_TR_OK)

  # Regression test (#830b): BulkArena header fits in view, but sub-arenas extend past shm_len
  trusted(reason: "stage BulkArena header in-bounds with OOB g2h/h2g sub-arenas") do
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, tr.SB_OFF_BULK_ARENA_OFFSET.to_i64), 0x24000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, tr.SB_OFF_BULK_ARENA_SIZE.to_i64), 134217728_u64)
    bq1_p = 0x24000_u64 + tr.BAH_OFF_QUEUES + tr.BQC_STRIDE
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (bq1_p + tr.BQC_OFF_G2H + tr.BSAC_OFF_OFFSET).to_i64), 0x5000000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (bq1_p + tr.BQC_OFF_G2H + tr.BSAC_OFF_CAPACITY).to_i64), 4194304_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (bq1_p + tr.BQC_OFF_H2G + tr.BSAC_OFF_OFFSET).to_i64), 0x5400000_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_ptr, (bq1_p + tr.BQC_OFF_H2G + tr.BSAC_OFF_CAPACITY).to_i64), 4194304_u64)
  end
  tr_wow_sub = match tr.WinShmTransport.from_mapped_shm(shm_va, shm_len, 1_u32)
    when Some(v) then v
    when None
      test.eq!(true, false)
      return
  end
  test.eq!(tr_wow_sub.ba_sz, 0_u64)
  test.eq!(tr_wow_sub.g2h_cap, 0_u64)
  test.eq!(tr_wow_sub.h2g_cap, 0_u64)

  # Regression test (#859): Free-threaded atomic rpc_lock & monotonic seq_id across value-copied transports
  test.eq!(tr.next_monotonic_seq(0_u64, 1_u64), 1_u64)
  test.eq!(tr.next_monotonic_seq(43_u64, 42_u64), 44_u64)
  test.eq!(tr.next_monotonic_seq(43_u64, 43_u64), 44_u64)
  test.eq!(tr.next_monotonic_seq(43_u64, 45_u64), 45_u64)
  test.eq!(tr.next_monotonic_seq(UInt64::MAX, 1_u64), 1_u64)
  emp = tr.WinShmTransport.empty
  test.eq!(emp.rpc_lock_addr, 0_u64)

  mut dev_lock: FixedArray[Int32, 2] = FixedArray.filled(0_i32)
  lock_va = trusted(reason: "get rpc_lock addr for multi-copy transport test") do wheap.fs_ptr_to_u64(Mem.addr_of(dev_lock)) end
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_HEAD, 0_u64)
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_CMD_TAIL, 0_u64)
  Atomic.store_u64_release(trs.ctrl_addr + tr.QPC_OFF_PRODUCED_CMD_SEQ, 0_u64)
  trs.set_rpc_lock_addr!(lock_va)
  test.eq!(trs.rpc_lock_addr, lock_va)
  # Verify explicit acquire/release transitions 0 -> 1 -> 0
  trs.acquire_rpc_lock!
  test.eq!(Atomic.load_i32_acquire(lock_va), 1_i32)
  trs.release_rpc_lock!
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)

  # Two value-copied transports starting with identical stale next_seq_id=1 must produce distinct seqs (1, 2)
  mut copy_a = tr_wow_oob
  mut copy_b = tr_wow_oob
  copy_a.set_rpc_lock_addr!(lock_va)
  copy_b.set_rpc_lock_addr!(lock_va)
  rc_sa = trusted(reason: "send_async! on value-copy A under rpc_lock") do
    copy_a.send_async!(vkw.OP_VK_SYNC_SHARED_SURFACE, 9_u64, Mem.addr_of(req_bytes), 16_u64)
  end
  test.eq!(rc_sa, tr.SHM_TR_OK)
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)
  test.eq!(Atomic.load_u64_acquire(copy_a.ctrl_addr + tr.QPC_OFF_PRODUCED_CMD_SEQ), 1_u64)
  rc_sb = trusted(reason: "send_async! on stale value-copy B under rpc_lock") do
    copy_b.send_async!(vkw.OP_VK_SYNC_SHARED_SURFACE, 9_u64, Mem.addr_of(req_bytes), 16_u64)
  end
  test.eq!(rc_sb, tr.SHM_TR_OK)
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)
  test.eq!(Atomic.load_u64_acquire(copy_b.ctrl_addr + tr.QPC_OFF_PRODUCED_CMD_SEQ), 2_u64)

  # Error paths (SHM_TR_ERR_TOO_LARGE on WoW64 unmapped BulkArena) MUST still release rpc_lock cleanly!
  mut dummy_rlen: UInt64 = 0_u64
  rc_err1 = trusted(reason: "verify send_async! releases rpc_lock on error") do
    copy_a.send_async!(vkw.OP_VK_SYNC_SHARED_SURFACE, 9_u64, Mem.addr_of(req_bytes), 8192_u64)
  end
  test.eq!(rc_err1, tr.SHM_TR_ERR_TOO_LARGE)
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)
  rc_err2 = trusted(reason: "verify call_rpc_sync! releases rpc_lock on error") do
    copy_a.call_rpc_sync!(vkw.OP_VK_SYNC_SHARED_SURFACE, 9_u64, Mem.addr_of(req_bytes), 8192_u64, Ffi.null, 0_u64, 10_u32, mut dummy_rlen)
  end
  test.eq!(rc_err2, tr.SHM_TR_ERR_TOO_LARGE)
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)
  rc_err3 = trusted(reason: "verify call_rpc_sync_2part! releases rpc_lock on error") do
    copy_a.call_rpc_sync_2part!(vkw.OP_VK_SYNC_SHARED_SURFACE, 9_u64, Mem.addr_of(req_bytes), 4096_u64, Mem.addr_of(req_bytes), 4096_u64, Ffi.null, 0_u64, 10_u32, mut dummy_rlen)
  end
  test.eq!(rc_err3, tr.SHM_TR_ERR_TOO_LARGE)
  test.eq!(Atomic.load_i32_acquire(lock_va), 0_i32)
  trs.set_rpc_lock_addr!(0_u64)

  trusted(reason: "detach escape & free synthetic SHM") do
    trs.detach_via_escape!(pfn_esc, Ffi.null, Ffi.null, Ffi.null)
    wheap.win_heap_free(shm_ptr, shm_len, 4096_u64)
  end
end

# ============================================================================
# 6. `vk_wire_client` Tests: HCMD, HostShadow, Buddy, StagingRing, Handles & Codecs
# ============================================================================

def test_vk_wire_client_hcmd_shadow_staging_and_codecs!
  mut pri_buf: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
  mut sec_buf: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
  mut sec = trusted(reason: "create secondary HcmdRecorder") do
    vkw.HcmdRecorder.create(Mem.addr_of(sec_buf), 256_u64, true)
  end
  test.eq!(sec.begin!, true)
  test.eq!(sec.cmd_draw!(3_u32, 1_u32, 0_u32, 0_u32), true)
  test.eq!(sec.cmd_dispatch!(4_u32, 2_u32, 1_u32), true)
  test.eq!(sec.finish!, true)
  test.eq!(sec.cmd_count, 2_u32)
  test.eq!(sec.byte_len % 8_u64, 0_u64)

  mut pri = trusted(reason: "create primary HcmdRecorder") do
    vkw.HcmdRecorder.create(Mem.addr_of(pri_buf), 1024_u64, false)
  end
  test.eq!(pri.begin!, true)
  test.eq!(pri.cmd_bind_pipeline!(0_u32, 0x1111_u64), true)
  mut pc_data: FixedArray[UInt32, 2] = FixedArray.filled(0_u32)
  pc_data[0] = 0xAAAA_BBBB_u32; pc_data[1] = 0xCCCC_DDDD_u32
  pc_ok = trusted(reason: "emit push constants") do
    pri.cmd_push_constants!(0x2222_u64, 0x1F_u32, 0_u32, Mem.addr_of(pc_data), 8_u32)
  end
  test.eq!(pc_ok, true)
  test.eq!(pri.cmd_bind_vertex_buffer_one!(0_u32, 0x3333_u64, 64_u64), true)
  test.eq!(pri.cmd_bind_index_buffer!(0x4444_u64, 0_u64, 0_u32), true)
  test.eq!(pri.cmd_pipeline_barrier2_global!(1_u32, 2_u32, 4_u32, 8_u32), true)
  test.eq!(pri.cmd_pipeline_barrier2_image!(1_u32, 2_u32, 4_u32, 8_u32, 0x5555_u64, 0_u32, 2_u32, 1_u32, 0_u32, 1_u32, 0_u32, 1_u32), true)
  test.eq!(pri.cmd_copy_buffer2_one!(0x6666_u64, 0x7777_u64, 0_u64, 128_u64, 256_u64), true)
  test.eq!(pri.cmd_fill_buffer!(0x7777_u64, 0_u64, 64_u64, 0xFF_u32), true)
  test.eq!(pri.cmd_begin_conditional_rendering!(0x8888_u64, 0_u64, 0_u32), true)
  test.eq!(pri.cmd_end_conditional_rendering!, true)
  test.eq!(pri.cmd_end_rendering!, true)
  test.eq!(pri.cmd_end_render_pass2!, true)
  sp_ok = trusted(reason: "splice secondary HCMD stream") do
    pri.splice_secondary!(Mem.addr_of(sec_buf), sec.byte_len)
  end
  test.eq!(sp_ok, true)
  test.eq!(pri.finish!, true)
  test.eq!(pri.cmd_count, 14_u32)
  test.eq!(pri.byte_len % 8_u64, 0_u64)

  mut page: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
  h0 = trusted(reason: "hash zero 256B shadow block") do vkw.hash_shadow_page_ptr(Mem.addr_of(page), 256_u64) end
  page[128] = 0x42_u8
  h1 = trusted(reason: "hash mutated 256B shadow block") do vkw.hash_shadow_page_ptr(Mem.addr_of(page), 256_u64) end
  test.eq!(h0 != h1, true)
  test.eq!(vkw.shadow_should_overwrite_block?(true, true), false)
  test.eq!(vkw.shadow_should_overwrite_block?(true, false), true)
  test.eq!(vkw.shadow_effective_merge_gap(4096_u64, 1_u64), 0_u64)
  test.eq!(vkw.shadow_effective_merge_gap(4096_u64, 0_u64), 4096_u64)

  mut fsm = vkw.SubmitOrderFsm.create
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_ENQUEUED_SUBMIT), false)
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_FLUSHING_SHADOWS), true)
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_ENQUEUED_SUBMIT), true)
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_MARKED_GPU_WRITES), true)
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_SYNCING_READBACKS), true)
  test.eq!(fsm.advance_to!(vkw.SUBMIT_PHASE_IDLE), true)
  test.eq!(fsm.completed_cycles, 1_u64)
  test.eq!(cmain.verify_submit_order_full_cycle, true)

  mut buddy = match vkw.SuperSlabBuddy.create(0x100000_u64, 262144_u64)
    when Some(b) then b
    when None
      test.eq!(true, false)
      return
  end
  a0 = match buddy.alloc!(8192_u64) when Some(o) then o when None then 0_u64 end
  a1 = match buddy.alloc!(4096_u64) when Some(o) then o when None then 0_u64 end
  test.eq!(a0, 0x100000_u64)
  test.eq!(a1, 0x102000_u64)
  test.eq!(buddy.used_bytes, 12288_u64)
  test.eq!(buddy.free!(a0, 8192_u64), true)
  test.eq!(buddy.used_bytes, 4096_u64)

  mut ring = match vkw.DynamicStagingRing.create(0x200000_u64, 65536_u64)
    when Some(r) then r
    when None
      test.eq!(true, false)
      return
  end
  s0 = match ring.alloc_discard!(32768_u64, 256_u64) when Some(s) then s when None then test.eq!(true, false); return end
  test.eq!(s0.offset, 0x200000_u64)
  test.eq!(s0.wrapped, false)
  test.eq!(ring.retire_epoch!(10_u64, 32768_u64), true)
  s1 = match ring.alloc_discard!(16384_u64, 256_u64) when Some(s) then s when None then test.eq!(true, false); return end
  test.eq!(s1.offset, 0x208000_u64)
  test.eq!(ring.retire_epoch!(20_u64, 16384_u64), true)
  test.eq!(ring.reclaim_completed!(5_u64), 0_u64)
  test.eq!(ring.reclaim_completed!(10_u64), 32768_u64)
  s2 = match ring.alloc_discard!(24576_u64, 256_u64) when Some(s) then s when None then test.eq!(true, false); return end
  test.eq!(s2.offset, 0x200000_u64)
  test.eq!(s2.wrapped, true)
  test.eq!(cmain.verify_staging_ring_aligned_reclaim?(100_u64, 256_u64, 4096_u64, 65536_u64, 10_u64), true)

  mut halloc = vkw.ClientHandleAllocator.create(3_u8)
  h_img = halloc.alloc!(ph.HANDLE_TYPE_IMAGE)
  test.eq!(h_img.raw != 0_u64, true)
  test.eq!(h_img.device_slot, 3_u8)
  test.eq!(h_img.generation, 1_u16)
  test.eq!(h_img.slot_index, 1_u32)

  mut exp_req = vkw.encode_export_shared_surface_req(h_img.raw, 1920_u32, 1080_u32, 44_i32, 0x10_u32)
  exp_img = trusted(reason: "read encoded image_h from 24B export req") do
    Mem.volatile_read_u64(Mem.addr_of(exp_req))
  end
  exp_w = trusted(reason: "read encoded width from 24B export req") do
    Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(exp_req), 8))
  end
  test.eq!(exp_img, h_img.raw)
  test.eq!(exp_w, 1920_u32)
  imp_req = vkw.encode_import_shared_surface_req(h_img.raw, 999_u64)
  test.eq!(imp_req[8], 0xE7_u8)
  test.eq!(imp_req[9], 0x03_u8)
  sync_req = vkw.encode_sync_shared_surface_req(999_u64, 0x55_u64, 42_u64)
  test.eq!(sync_req[16], 42_u8)
  mut b3h: FixedArray[UInt8, 32] = FixedArray.filled(0xAB_u8)
  sh_req = vkw.encode_create_shader_by_hash_req(0x7777_u64, b3h)
  test.eq!(sh_req[0], 0x77_u8)
  test.eq!(sh_req[8], 0xAB_u8)
  test.eq!(sh_req[39], 0xAB_u8)
end

# ============================================================================
# 7. Exact DXVK `CmdRecCursor` Byte-Layout, BLAKE3 & `vk_gpu_wire` Parity Tests
# ============================================================================

def test_dxvk_hcmd_exact_byte_layouts_and_blake3!
  # 7a. Verify exact byte layouts of ALL fixed DXVK HCMD records matching `vk_dxvk_replay.dm`
  mut buf: FixedArray[UInt8, 2048] = FixedArray.filled(0_u8)
  mut rec = trusted(reason: "create HcmdRecorder for DXVK layout check") do
    vkw.HcmdRecorder.create(Mem.addr_of(buf), 2048_u64, false)
  end
  test.eq!(rec.begin!, true)

  # (1) CMD_OP_BIND_PIPELINE (0x0010): [u64 pipe_h, u32 bind_point, u32 0]
  off_bp = rec.byte_len
  test.eq!(rec.cmd_bind_pipeline!(1_u32, 0xCAFE_1234_5678_9ABC_u64), true)
  trusted(reason: "inspect CMD_OP_BIND_PIPELINE bytes") do
    p = Ffi.ptr_add(Mem.addr_of(buf), off_bp.to_i64)
    test.eq!(Mem.volatile_read_u16(p), vkw.CMD_OP_BIND_PIPELINE)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 4)), 16_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 8)), 0xCAFE_1234_5678_9ABC_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 16)), 1_u32)
  end

  # (2) CMD_OP_PUSH_CONSTANTS (0x0012): 24B pod + take_bytes [u32 len, u32 0, data, align8]
  off_pc = rec.byte_len
  mut pc4: FixedArray[UInt32, 1] = FixedArray.filled(0xDEAD_BEEF_u32)
  pc_ok = trusted(reason: "emit push constants") do
    rec.cmd_push_constants!(0x1122_3344_u64, 0x11_u32, 16_u32, Mem.addr_of(pc4), 4_u32)
  end
  test.eq!(pc_ok, true)
  trusted(reason: "inspect CMD_OP_PUSH_CONSTANTS bytes") do
    p = Ffi.ptr_add(Mem.addr_of(buf), off_pc.to_i64)
    test.eq!(Mem.volatile_read_u16(p), vkw.CMD_OP_PUSH_CONSTANTS)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 4)), 40_u32) # 24 + 8 + align8(4)=8
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 8)), 0x1122_3344_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 16)), 0x11_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 20)), 16_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 24)), 0_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 32)), 4_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 40)), 0xDEAD_BEEF_u32)
  end

  # (3) CMD_OP_BIND_VERTEX_BUFFERS (0x0014): 8B pod + slice<u64> bufs + slice<u64> offs = 40B
  off_vb = rec.byte_len
  test.eq!(rec.cmd_bind_vertex_buffer_one!(2_u32, 0xAAAA_u64, 128_u64), true)
  trusted(reason: "inspect CMD_OP_BIND_VERTEX_BUFFERS bytes") do
    p = Ffi.ptr_add(Mem.addr_of(buf), off_vb.to_i64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 4)), 40_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 8)), 2_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 16)), 1_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 24)), 0xAAAA_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 32)), 1_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 40)), 128_u64)
  end

  # (4) CMD_OP_BIND_INDEX_BUFFER (0x0016): 32B pod [buf, off, whole_size, idx_type, pad]
  off_ib = rec.byte_len
  test.eq!(rec.cmd_bind_index_buffer!(0xBBBB_u64, 64_u64, 1_u32), true)
  trusted(reason: "inspect CMD_OP_BIND_INDEX_BUFFER bytes") do
    p = Ffi.ptr_add(Mem.addr_of(buf), off_ib.to_i64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 4)), 32_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 8)), 0xBBBB_u64)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 16)), 64_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 32)), 1_u32)
  end

  # (5) CMD_OP_PIPELINE_BARRIER2 (0x0020): 3 slices (Mem=0, Buf=0, Img=1 -> 104B)
  off_pb = rec.byte_len
  test.eq!(rec.cmd_pipeline_barrier2_image64!(0x1_u64, 0_u64, 0x400_u64, 0x100_u64, 0x9999_u64, 0_u32, 2_u32, 1_u32, 0_u32, 1_u32, 0_u32, 1_u32), true)
  trusted(reason: "inspect CMD_OP_PIPELINE_BARRIER2 image bytes") do
    p = Ffi.ptr_add(Mem.addr_of(buf), off_pb.to_i64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 4)), 104_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 8)), 0_u32)  # mem cnt=0
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 16)), 0_u32) # buf cnt=0
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 24)), 1_u32) # img cnt=1
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 32)), 0x1_u64)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 48)), 0x400_u64)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 64)), 0_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(p, 68)), 2_u32)
    test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(p, 80)), 0x9999_u64)
  end

  # (6) Dynamic rendering, viewport, scissor, copy_image_to_buffer2, blit, clear, draw_indexed (24B)
  test.eq!(rec.cmd_begin_rendering_1rt!(0_i32, 0_i32, 64_u32, 64_u32, 0xA1_u64, 1_u32, 0_u32, 0_u32, 0_u32, 0_u32, wire.VK_F32_ONE_BITS, 0_u64, 0_u32, 0_u32, 0_u32, 0_u32), true)
  test.eq!(rec.cmd_bind_descriptor_set_one!(0x1122_3344_u64, 0_u32, 0_u32, 0xD1_u64), true)
  test.eq!(rec.cmd_set_viewport!(0_u16, 0_u32, 0_u32, 0x4280_0000_u32, 0x4280_0000_u32, 0_u32, wire.VK_F32_ONE_BITS), true)
  test.eq!(rec.cmd_set_viewport_with_count!(0_u32, 0_u32, 0x4280_0000_u32, 0x4280_0000_u32, 0_u32, wire.VK_F32_ONE_BITS), true)
  test.eq!(rec.cmd_set_scissor!(0_u16, 0_i32, 0_i32, 64_u32, 64_u32), true)
  test.eq!(rec.cmd_set_scissor_with_count!(0_i32, 0_i32, 64_u32, 64_u32), true)
  test.eq!(rec.cmd_draw_indexed!(6_u32, 1_u32, 0_u32, 0_i32, 0_u32), true)
  test.eq!(rec.cmd_end_rendering!, true)
  test.eq!(rec.cmd_copy_image_to_buffer2!(0x9999_u64, 6_u32, 0xBBBB_u64, 0_u64, 0_u32, 0_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_u32, 64_u32, 1_u32), true)
  test.eq!(rec.cmd_copy_buffer_to_image2!(0xBBBB_u64, 0x9999_u64, 7_u32, 0_u64, 0_u32, 0_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_u32, 64_u32, 1_u32), true)
  test.eq!(rec.cmd_copy_image2!(0x9999_u64, 6_u32, 0x9998_u64, 7_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_u32, 64_u32, 1_u32), true)
  test.eq!(rec.cmd_blit_image2!(0x9999_u64, 6_u32, 0x9998_u64, 7_u32, 1_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_i32, 64_i32, 1_i32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_i32, 64_i32, 1_i32), true)
  test.eq!(rec.cmd_clear_color_image!(0x9999_u64, 7_u32, 0_u32, wire.VK_F32_ONE_BITS, 0_u32, wire.VK_F32_ONE_BITS, 1_u32, 0_u32, 1_u32, 0_u32, 1_u32), true)
  test.eq!(rec.finish!, true)
  test.eq!(rec.cmd_count, 18_u32)
  test.eq!(rec.byte_len % 8_u64, 0_u64)

  # 7b. Official BLAKE3-256 test vectors (empty "" and "abc")
  d_empty = trusted(reason: "BLAKE3 empty vector") do b3.blake3_hash_ptr(Ffi.null, 0_u64) end
  test.eq!(d_empty[0], 0xAF_u8); test.eq!(d_empty[1], 0x13_u8); test.eq!(d_empty[2], 0x49_u8); test.eq!(d_empty[3], 0xB9_u8)
  test.eq!(d_empty[30], 0x32_u8); test.eq!(d_empty[31], 0x62_u8)

  mut abc: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
  abc[0] = 97_u8; abc[1] = 98_u8; abc[2] = 99_u8
  d_abc = trusted(reason: "BLAKE3 'abc' vector") do b3.blake3_hash_ptr(Mem.addr_of(abc), 3_u64) end
  test.eq!(d_abc[0], 0x64_u8); test.eq!(d_abc[1], 0x37_u8); test.eq!(d_abc[2], 0xB3_u8); test.eq!(d_abc[3], 0xAC_u8)
  test.eq!(d_abc[30], 0x9D_u8); test.eq!(d_abc[31], 0x85_u8)

  # 7c. Multi-chunk (>1024B) BLAKE3 determinism check & cross-module invariants
  mut big: FixedArray[UInt8, 2500] = FixedArray.filled(0x5A_u8)
  d_big1 = trusted(reason: "BLAKE3 multi-chunk") do b3.blake3_hash_ptr(Mem.addr_of(big), 2500_u64) end
  big[2499] = 0x5B_u8
  d_big2 = trusted(reason: "BLAKE3 multi-chunk mutated") do b3.blake3_hash_ptr(Mem.addr_of(big), 2500_u64) end
  test.eq!(d_big1[0] != d_big2[0] || d_big1[1] != d_big2[1], true)

  test.eq!(cmain.verify_vk_gpu_client_wire_invariants?(7_u64, 1_u8, 1_u32, 1_u32, 128_u64), true)
  test.eq!(wire.dxvk_device_context_id(7_u64, 1_u8), 1793_u64)
  test.eq!(wire.queue_submit2_hdr_bytes(1_u32, 1_u32), 88_u64)

  # 7d. MSAA rasterization_samples in VkGfxPipelineDynSpec & OP_VK_CREATE_GRAPHICS_PIPELINES wire encoding (#822/#823)
  test.eq!(wire.normalize_rasterization_samples(0_u32), 1_u32)
  test.eq!(wire.normalize_rasterization_samples(1_u32), 1_u32)
  test.eq!(wire.normalize_rasterization_samples(2_u32), 2_u32)
  test.eq!(wire.normalize_rasterization_samples(4_u32), 4_u32)
  test.eq!(wire.normalize_rasterization_samples(8_u32), 8_u32)
  test.eq!(wire.normalize_rasterization_samples(3_u32), 1_u32)
  test.eq!(wire.normalize_rasterization_samples(128_u32), 1_u32)

  mut spec1 = wire.VkGfxPipelineDynSpec.create(0x11_u64, 0x22_u64, 0x33_u64, 37_i32)
  test.eq!(spec1.rasterization_samples, 1_u32)
  mut spec4 = wire.VkGfxPipelineDynSpec.create(0x11_u64, 0x22_u64, 0x33_u64, 37_i32)
  spec4.rasterization_samples = 4_u32
  mut spec0 = wire.VkGfxPipelineDynSpec.create(0x11_u64, 0x22_u64, 0x33_u64, 37_i32)
  spec0.rasterization_samples = 0_u32

  mut pbuf1: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
  mut pbuf4: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
  mut pbuf0: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
  trusted(reason: "encode VkGfxPipelineDynSpec for 1x, 4x, and 0->1x MSAA wire parity") do
    mut w1 = wire.WireBuf.create(Mem.addr_of(pbuf1), 1024_u64)
    wire.encode_create_gfx_pipeline_dyn!(mut w1, 0x99_u64, spec1)
    mut w4 = wire.WireBuf.create(Mem.addr_of(pbuf4), 1024_u64)
    wire.encode_create_gfx_pipeline_dyn!(mut w4, 0x99_u64, spec4)
    mut w0 = wire.WireBuf.create(Mem.addr_of(pbuf0), 1024_u64)
    wire.encode_create_gfx_pipeline_dyn!(mut w0, 0x99_u64, spec0)
    test.eq!(w1.ok?, true)
    test.eq!(w4.ok?, true)
    test.eq!(w0.ok?, true)
    test.eq!(w1.byte_len, w4.byte_len)
    test.eq!(w1.byte_len, w0.byte_len)
    # Exact byte offset of rasterizationSamples in encode_create_gfx_pipeline_dyn! (2 stages, 0 vb, 0 va):
    # 28B header + 2*36B stages (100) + 8B vb/va counts (108) + 9B ia (117) + 16B vp/sc (133) + 31B rast = 164
    ms_off: Int64 = 164
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(pbuf1), ms_off)), 1_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(pbuf4), ms_off)), 4_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(pbuf0), ms_off)), 1_u32)

    # 7f. Dynamic VK_DYNAMIC_STATE_BLEND_CONSTANTS (5) + STENCIL_REFERENCE (8) & VkStencilOpState wire parity
    mut spec_bc = wire.VkGfxPipelineDynSpec.create(0x11_u64, 0x22_u64, 0x33_u64, 37_i32)
    spec_bc.dyn_blend_constants = true
    mut pbuf_bc: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
    mut w_bc = wire.WireBuf.create(Mem.addr_of(pbuf_bc), 1024_u64)
    wire.encode_create_gfx_pipeline_dyn!(mut w_bc, 0x99_u64, spec_bc)
    test.eq!(w_bc.ok?, true)
    test.eq!(w_bc.byte_len, w1.byte_len + 4_u64)

    mut spec_st = wire.VkGfxPipelineDynSpec.create(0x11_u64, 0x22_u64, 0x33_u64, 37_i32)
    spec_st.stencil_test = true
    spec_st.dyn_blend_constants = true
    spec_st.dyn_stencil_reference = true
    spec_st.stencil_fmt = 129_i32
    spec_st.front_stencil = wire.VkStencilOpState.new(
      fail_op: 0_u32, pass_op: 2_u32, depth_fail_op: 0_u32, compare_op: 2_u32,
      compare_mask: 0xFF_u32, write_mask: 0x0F_u32, reference: 1_u32
    )
    mut pbuf_st: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
    mut w_st = wire.WireBuf.create(Mem.addr_of(pbuf_st), 1024_u64)
    wire.encode_create_gfx_pipeline_dyn!(mut w_st, 0x99_u64, spec_st)
    test.eq!(w_st.ok?, true)
    test.eq!(w_st.byte_len, w1.byte_len + 8_u64)

    # 7g. CMD_OP_RESOLVE_IMAGE2 (0x0035), CMD_OP_SET_STENCIL_MASK_REF (0x0040) & BeginRendering with stencil attachment
    mut hbuf_r: FixedArray[UInt8, 1024] = FixedArray.filled(0_u8)
    mut rec_r = vkw.HcmdRecorder.create(Mem.addr_of(hbuf_r), 1024_u64, false)
    test.eq!(rec_r.begin!, true)
    test.eq!(rec_r.cmd_resolve_image2!(0xA1_u64, 6_u32, 0xB2_u64, 7_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 1_u32, 0_u32, 0_u32, 1_u32, 0_i32, 0_i32, 0_i32, 64_u32, 64_u32, 1_u32), true)
    test.eq!(rec_r.cmd_set_stencil_reference!(3_u32, 0x7A_u32), true)
    test.eq!(rec_r.cmd_begin_rendering_1rt_ds!(0_i32, 0_i32, 64_u32, 64_u32, 0_u64, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0xD5_u64, 0_u32, 0_u32, true, 0_u32, 0_u32, wire.VK_F32_ONE_BITS, 0_u32), true)
    test.eq!(rec_r.cmd_end_rendering!, true)
    test.eq!(rec_r.finish!, true)
    # Record 0 at offset 16: opcode = CMD_OP_RESOLVE_IMAGE2 (0x0035), payload_len = 112
    test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(Mem.addr_of(hbuf_r), 16)), vkw.CMD_OP_RESOLVE_IMAGE2)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 20)), 112_u32)
    # Record 1 at offset 16 + 8 + 112 = 136: opcode = CMD_OP_SET_STENCIL_MASK_REF (0x0040), payload_len = 12, [face=3, ref=0x7A, kind=2]
    test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(Mem.addr_of(hbuf_r), 136)), vkw.CMD_OP_SET_STENCIL_MASK_REF)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 140)), 12_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 144)), 3_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 148)), 0x7A_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 152)), 2_u32)
    # Record 2 at offset 136 + 8 + 16(aligned12) = 160: CMD_OP_BEGIN_RENDERING with color_cnt=0, has_depth=1, has_stencil=1
    test.eq!(Mem.volatile_read_u16(Ffi.ptr_add(Mem.addr_of(hbuf_r), 160)), vkw.CMD_OP_BEGIN_RENDERING)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(hbuf_r), 164)), 152_u32) # 32 + 8 + 0 + 56 + 56
  end

  # 7e. Atomic handle uniqueness across value-copied VkGpuClient instances (#859)
  sb_ptr = trusted(reason: "alloc 64B sync block for atomic handle test") do
    wheap.win_heap_alloc_zeroed(gpu_cli.VK_GPU_SYNC_BLK_SIZE, 64_u64)
  end
  test.eq!(Ffi.null?(sb_ptr), false)
  trusted(reason: "init atomic handle slot counter") do
    Atomic.store_i32_release(wheap.fs_ptr_to_u64(sb_ptr) + 8_u64, 1_i32)
  end
  mut c1 = gpu_cli.VkGpuClient.create(tr.WinShmTransport.empty, 1_u8)
  c1.sync_blk_ptr = sb_ptr
  mut c2 = c1
  h1 = c1.alloc_handle!(ph.HANDLE_TYPE_SHADER_MODULE)
  h2 = c2.alloc_handle!(ph.HANDLE_TYPE_SHADER_MODULE)
  h3 = c1.alloc_handle!(ph.HANDLE_TYPE_IMAGE)
  test.eq!(h1 != 0_u64, true)
  test.eq!(h2 != 0_u64, true)
  test.eq!(h1 != h2, true)
  test.eq!(h1 & 0xFFFF_FFFF_u64, 1_u64)
  test.eq!(h2 & 0xFFFF_FFFF_u64, 2_u64)
  test.eq!(h3 & 0xFFFF_FFFF_u64, 3_u64)
  # 7h. Bug E1: BufferView opcode/usage/descriptor parity against helios-proto
  test.eq!(wire.OP_VK_CREATE_BUFFER_VIEW, op.OP_VK_CREATE_BUFFER_VIEW)
  test.eq!(wire.OP_VK_DESTROY_BUFFER_VIEW, op.OP_VK_DESTROY_BUFFER_VIEW)
  test.eq!(wire.VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER, 0x0000_0004_u32)
  test.eq!(wire.VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 4_i32)
  hbv = c1.alloc_handle!(ph.HANDLE_TYPE_BUFFER_VIEW)
  test.eq!((hbv >> 56_u64) & 0xFF_u64, ph.HANDLE_TYPE_BUFFER_VIEW.to_u64)
  trusted(reason: "free test sync block") do
    wheap.win_heap_free(sb_ptr, gpu_cli.VK_GPU_SYNC_BLK_SIZE, 64_u64)
  end
end

def test_bug_g1_adaptive_qpc_shm_wait_backoff!
  # Bug G1 regression: QPC-bounded adaptive SHM wait keeps hot RPCs in spin/yield for 2ms
  # instead of calling Win32 Sleep(1) (= 15.625ms OS tick stall) after 512 spins!
  test.eq!(tr.shm_qpc_budget_ticks(10_000_000_u64, 2_u64), 20_000_u64)
  test.eq!(tr.shm_qpc_budget_ticks(0_u64, 2_u64), 0_u64)
  test.eq!(tr.shm_qpc_budget_ticks(10_000_000_u64, 0_u64), 0_u64)
  test.eq!(tr.shm_wait_backoff_stage(0_u32, 0_u64, 20_000_u64), tr.SHM_WAIT_STAGE_SPIN)
  test.eq!(tr.shm_wait_backoff_stage(255_u32, 19_999_u64, 20_000_u64), tr.SHM_WAIT_STAGE_SPIN)
  test.eq!(tr.shm_wait_backoff_stage(256_u32, 500_u64, 20_000_u64), tr.SHM_WAIT_STAGE_YIELD)
  test.eq!(tr.shm_wait_backoff_stage(10_000_u32, 19_999_u64, 20_000_u64), tr.SHM_WAIT_STAGE_YIELD)
  test.eq!(tr.shm_wait_backoff_stage(10_000_u32, 20_000_u64, 20_000_u64), tr.SHM_WAIT_STAGE_SLEEP)
  # Host-CI fallback without QPC (budget == 0): yield for 256..511, sleep at 512+
  test.eq!(tr.shm_wait_backoff_stage(256_u32, 0_u64, 0_u64), tr.SHM_WAIT_STAGE_YIELD)
  test.eq!(tr.shm_wait_backoff_stage(512_u32, 0_u64, 0_u64), tr.SHM_WAIT_STAGE_SLEEP)
end

def test_4mib_h2g_spill_chunk_contract!
  # Regression test (Fase 1.1): 4 MiB D3D12 MapHeap / OGL readback on 2 MiB H2G BulkArena
  # MUST chunk to <= h2g_cap / 2 - 8B header so `helios-host` NEVER sees `len=4194312`!
  test.eq!(wire.safe_shm_io_chunk_bytes(0_u64, 8_u64), 3072_u64)
  test.eq!(wire.safe_shm_io_chunk_bytes(4096_u64, 8_u64), 3072_u64)
  # Minimum valid BulkArena sub-arena (8192 B -> max_slice_len = 4096 B)
  min_h2g = wire.safe_shm_io_chunk_bytes(8192_u64, 8_u64)
  test.eq!(min_h2g, 4088_u64)
  assert(min_h2g + 8_u64 <= 4096_u64)
  min_g2h = wire.safe_shm_io_chunk_bytes(8192_u64, 20_u64)
  test.eq!(min_g2h, 4076_u64)
  assert(min_g2h + 20_u64 <= 4096_u64)
  # Live Win11-Verified geometry: 2 MiB H2G sub-arena (max_slice_len = 1 MiB = 1,048,576 B)
  h2g_2m = wire.safe_shm_io_chunk_bytes(2_097_152_u64, 8_u64)
  test.eq!(h2g_2m, 262_144_u64)
  assert(wire.read_memory_icd_reply_bytes(h2g_2m) == 262_152_u64)
  assert(wire.read_memory_icd_reply_bytes(h2g_2m) <= 1_048_576_u64)
  # 4 MiB H2G sub-arena (max_slice_len = 2 MiB) still caps at 256 KiB, never 4 MiB
  h2g_4m = wire.safe_shm_io_chunk_bytes(4_194_304_u64, 8_u64)
  test.eq!(h2g_4m, 262_144_u64)
  assert(wire.read_memory_icd_reply_bytes(h2g_4m) <= 2_097_152_u64)
  # Simulate chunking a 4 MiB (4,194,304 B) D3D12 heap readback over 2 MiB H2G sub-arena
  mut pos: UInt64 = 0_u64
  mut chunks: UInt64 = 0_u64
  while pos < 4_194_304_u64
    c = wire.shm_io_chunk_step(4_194_304_u64 - pos, h2g_2m)
    assert(wire.read_memory_icd_reply_bytes(c) <= 1_048_576_u64)
    pos += c
    chunks += 1_u64
  end
  test.eq!(pos, 4_194_304_u64)
  test.eq!(chunks, 16_u64)
end

def main
  test_win_heap_aligned_alloc_realloc_free!
  test_wddm_abi_layouts_and_constructors!
  test_dxgi_formats_and_pitch_math!
  test_constant_parity_against_live_shm_and_proto!
  test_win_shm_transport_escape_ring_bulk_and_cl3!
  test_vk_wire_client_hcmd_shadow_staging_and_codecs!
  test_dxvk_hcmd_exact_byte_layouts_and_blake3!
  test_bug_g1_adaptive_qpc_shm_wait_backoff!
  test_4mib_h2g_spill_chunk_contract!
end
