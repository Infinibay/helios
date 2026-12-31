# Helios Host — Live RTX A5000 DXVK 2.6+ Guest-Preassigned Wire Protocol Test Suite
# Owns:    End-to-end live GPU proofs for DXVK 2.6+ proto v1 wire mode, COHERENT_SHM suballoc, Robustness2 nullDescriptor, EDS3, Dynamic Rendering, WSI ReadbackStream & ReadbackShm
# Flow:    dm test -> vk_dxvk_wire_live_test -> session -> vk_dxvk_{res,desc,pipe,gfx_pipe,sync_wsi,replay,replay_ext,state,ffi} -> live RTX GPU
# Failure: panics on any non-zero VkResult, wrong pixel/compute output, VRAM ledger leak, or DM_ALLOC_DEBUG heap leak
# Debug:   DM_ALLOC_DEBUG=1 dm test verifies zero leaks across full DXVK context + swapchain teardown

module HeliosHostVkDxvkWireLiveTest

import std.test as t
import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.present as present
import helios_proto.cmd_stream as cmd_stream
import helios_shm.layout as shm_layout
import gpu_backend as gpu
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import vk_abi as abi
import vk_dxvk_ffi as dffi
import vk_dxvk_replay as dxrep
import vk_dxvk_replay_ext as drext
import session as sess
import session_auth as sa

def build_compute_spirv -> Array[UInt8]
  mut w = codec.BinWriter.create
  w.write_u32!(0x07230203_u32); w.write_u32!(0x00010000_u32); w.write_u32!(0x000D000B_u32); w.write_u32!(0x00000022_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00020011_u32)
  w.write_u32!(0x00000001_u32); w.write_u32!(0x0006000B_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x4C534C47_u32); w.write_u32!(0x6474732E_u32); w.write_u32!(0x3035342E_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x0003000E_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0006000F_u32); w.write_u32!(0x00000005_u32)
  w.write_u32!(0x00000004_u32); w.write_u32!(0x6E69616D_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00060010_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00000011_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x0000000B_u32)
  w.write_u32!(0x0000000B_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x00000010_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00030047_u32); w.write_u32!(0x00000011_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00050048_u32); w.write_u32!(0x00000011_u32); w.write_u32!(0x00000000_u32)
  w.write_u32!(0x00000023_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00000021_u32); w.write_u32!(0x00000000_u32)
  w.write_u32!(0x00040047_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00000022_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x00000021_u32)
  w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000019_u32); w.write_u32!(0x00020013_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00030021_u32); w.write_u32!(0x00000003_u32)
  w.write_u32!(0x00000002_u32); w.write_u32!(0x00040015_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040017_u32)
  w.write_u32!(0x00000009_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00040020_u32); w.write_u32!(0x0000000A_u32); w.write_u32!(0x00000001_u32)
  w.write_u32!(0x00000009_u32); w.write_u32!(0x0004003B_u32); w.write_u32!(0x0000000A_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0004002B_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000C_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040020_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0x00000001_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x0003001D_u32); w.write_u32!(0x00000010_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0003001E_u32); w.write_u32!(0x00000011_u32)
  w.write_u32!(0x00000010_u32); w.write_u32!(0x00040020_u32); w.write_u32!(0x00000012_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00000011_u32); w.write_u32!(0x0004003B_u32)
  w.write_u32!(0x00000012_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00040015_u32); w.write_u32!(0x00000014_u32); w.write_u32!(0x00000020_u32)
  w.write_u32!(0x00000001_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000014_u32); w.write_u32!(0x00000015_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040020_u32)
  w.write_u32!(0x00000018_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000001B_u32)
  w.write_u32!(0x00000003_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000001D_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0004002B_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0006002C_u32); w.write_u32!(0x00000009_u32); w.write_u32!(0x00000021_u32)
  w.write_u32!(0x00000020_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00050036_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x000200F8_u32); w.write_u32!(0x00000005_u32); w.write_u32!(0x00050041_u32); w.write_u32!(0x0000000D_u32)
  w.write_u32!(0x0000000E_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x0000000C_u32); w.write_u32!(0x0004003D_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000F_u32)
  w.write_u32!(0x0000000E_u32); w.write_u32!(0x00060041_u32); w.write_u32!(0x00000018_u32); w.write_u32!(0x00000019_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00000015_u32)
  w.write_u32!(0x0000000F_u32); w.write_u32!(0x0004003D_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000001A_u32); w.write_u32!(0x00000019_u32); w.write_u32!(0x00050084_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x0000001A_u32); w.write_u32!(0x0000001B_u32); w.write_u32!(0x00050080_u32); w.write_u32!(0x00000006_u32)
  w.write_u32!(0x0000001E_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x0000001D_u32); w.write_u32!(0x0003003E_u32); w.write_u32!(0x00000019_u32); w.write_u32!(0x0000001E_u32)
  w.write_u32!(0x000100FD_u32); w.write_u32!(0x00010038_u32)
  w.to_array
end

def build_vert_spirv -> Array[UInt8]
  mut w = codec.BinWriter.create
  w.write_u32!(0x07230203_u32); w.write_u32!(0x00010000_u32); w.write_u32!(0x000D000B_u32); w.write_u32!(0x00000028_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00020011_u32)
  w.write_u32!(0x00000001_u32); w.write_u32!(0x0006000B_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x4C534C47_u32); w.write_u32!(0x6474732E_u32); w.write_u32!(0x3035342E_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x0003000E_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0007000F_u32); w.write_u32!(0x00000000_u32)
  w.write_u32!(0x00000004_u32); w.write_u32!(0x6E69616D_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000018_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x00030047_u32)
  w.write_u32!(0x00000016_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00050048_u32); w.write_u32!(0x00000016_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x0000000B_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x00050048_u32); w.write_u32!(0x00000016_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000001_u32)
  w.write_u32!(0x00050048_u32); w.write_u32!(0x00000016_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00050048_u32)
  w.write_u32!(0x00000016_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000004_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x0000001C_u32)
  w.write_u32!(0x0000000B_u32); w.write_u32!(0x0000002A_u32); w.write_u32!(0x00020013_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00030021_u32); w.write_u32!(0x00000003_u32)
  w.write_u32!(0x00000002_u32); w.write_u32!(0x00030016_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00040017_u32); w.write_u32!(0x00000007_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00040015_u32); w.write_u32!(0x00000008_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000000_u32)
  w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000008_u32); w.write_u32!(0x00000009_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x0004001C_u32); w.write_u32!(0x0000000A_u32)
  w.write_u32!(0x00000007_u32); w.write_u32!(0x00000009_u32); w.write_u32!(0x00040020_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0000000A_u32)
  w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0xBF800000_u32); w.write_u32!(0x0005002C_u32); w.write_u32!(0x00000007_u32)
  w.write_u32!(0x0000000E_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000F_u32)
  w.write_u32!(0x40400000_u32); w.write_u32!(0x0005002C_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x00000010_u32); w.write_u32!(0x0000000F_u32); w.write_u32!(0x0000000D_u32)
  w.write_u32!(0x0005002C_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x00000011_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0x0000000F_u32); w.write_u32!(0x0006002C_u32)
  w.write_u32!(0x0000000A_u32); w.write_u32!(0x00000012_u32); w.write_u32!(0x0000000E_u32); w.write_u32!(0x00000010_u32); w.write_u32!(0x00000011_u32); w.write_u32!(0x00040017_u32)
  w.write_u32!(0x00000013_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000004_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000008_u32); w.write_u32!(0x00000014_u32)
  w.write_u32!(0x00000001_u32); w.write_u32!(0x0004001C_u32); w.write_u32!(0x00000015_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000014_u32); w.write_u32!(0x0006001E_u32)
  w.write_u32!(0x00000016_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000015_u32); w.write_u32!(0x00000015_u32); w.write_u32!(0x00040020_u32)
  w.write_u32!(0x00000017_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00000016_u32); w.write_u32!(0x0004003B_u32); w.write_u32!(0x00000017_u32); w.write_u32!(0x00000018_u32)
  w.write_u32!(0x00000003_u32); w.write_u32!(0x00040015_u32); w.write_u32!(0x00000019_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0004002B_u32)
  w.write_u32!(0x00000019_u32); w.write_u32!(0x0000001A_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00040020_u32); w.write_u32!(0x0000001B_u32); w.write_u32!(0x00000001_u32)
  w.write_u32!(0x00000019_u32); w.write_u32!(0x0004003B_u32); w.write_u32!(0x0000001B_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x00040020_u32)
  w.write_u32!(0x0000001E_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000021_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000022_u32); w.write_u32!(0x3F800000_u32); w.write_u32!(0x00040020_u32)
  w.write_u32!(0x00000026_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00000013_u32); w.write_u32!(0x00050036_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x000200F8_u32); w.write_u32!(0x00000005_u32); w.write_u32!(0x0004003B_u32); w.write_u32!(0x0000000B_u32)
  w.write_u32!(0x0000000C_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0003003E_u32); w.write_u32!(0x0000000C_u32); w.write_u32!(0x00000012_u32); w.write_u32!(0x0004003D_u32)
  w.write_u32!(0x00000019_u32); w.write_u32!(0x0000001D_u32); w.write_u32!(0x0000001C_u32); w.write_u32!(0x00050041_u32); w.write_u32!(0x0000001E_u32); w.write_u32!(0x0000001F_u32)
  w.write_u32!(0x0000000C_u32); w.write_u32!(0x0000001D_u32); w.write_u32!(0x0004003D_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x0000001F_u32)
  w.write_u32!(0x00050051_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000023_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00050051_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x00000024_u32); w.write_u32!(0x00000020_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x00070050_u32); w.write_u32!(0x00000013_u32)
  w.write_u32!(0x00000025_u32); w.write_u32!(0x00000023_u32); w.write_u32!(0x00000024_u32); w.write_u32!(0x00000021_u32); w.write_u32!(0x00000022_u32); w.write_u32!(0x00050041_u32)
  w.write_u32!(0x00000026_u32); w.write_u32!(0x00000027_u32); w.write_u32!(0x00000018_u32); w.write_u32!(0x0000001A_u32); w.write_u32!(0x0003003E_u32); w.write_u32!(0x00000027_u32)
  w.write_u32!(0x00000025_u32); w.write_u32!(0x000100FD_u32); w.write_u32!(0x00010038_u32)
  w.to_array
end

def build_frag_spirv -> Array[UInt8]
  mut w = codec.BinWriter.create
  w.write_u32!(0x07230203_u32); w.write_u32!(0x00010000_u32); w.write_u32!(0x000D000B_u32); w.write_u32!(0x0000000D_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00020011_u32)
  w.write_u32!(0x00000001_u32); w.write_u32!(0x0006000B_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x4C534C47_u32); w.write_u32!(0x6474732E_u32); w.write_u32!(0x3035342E_u32)
  w.write_u32!(0x00000000_u32); w.write_u32!(0x0003000E_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000001_u32); w.write_u32!(0x0006000F_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00000004_u32); w.write_u32!(0x6E69616D_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000009_u32); w.write_u32!(0x00030010_u32); w.write_u32!(0x00000004_u32)
  w.write_u32!(0x00000007_u32); w.write_u32!(0x00040047_u32); w.write_u32!(0x00000009_u32); w.write_u32!(0x0000001E_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00020013_u32)
  w.write_u32!(0x00000002_u32); w.write_u32!(0x00030021_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00000002_u32); w.write_u32!(0x00030016_u32); w.write_u32!(0x00000006_u32)
  w.write_u32!(0x00000020_u32); w.write_u32!(0x00040017_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x00000004_u32); w.write_u32!(0x00040020_u32)
  w.write_u32!(0x00000008_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0004003B_u32); w.write_u32!(0x00000008_u32); w.write_u32!(0x00000009_u32)
  w.write_u32!(0x00000003_u32); w.write_u32!(0x0004002B_u32); w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000A_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x0004002B_u32)
  w.write_u32!(0x00000006_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x3F800000_u32); w.write_u32!(0x0007002C_u32); w.write_u32!(0x00000007_u32); w.write_u32!(0x0000000C_u32)
  w.write_u32!(0x0000000A_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x0000000A_u32); w.write_u32!(0x0000000B_u32); w.write_u32!(0x00050036_u32); w.write_u32!(0x00000002_u32)
  w.write_u32!(0x00000004_u32); w.write_u32!(0x00000000_u32); w.write_u32!(0x00000003_u32); w.write_u32!(0x000200F8_u32); w.write_u32!(0x00000005_u32); w.write_u32!(0x0003003E_u32)
  w.write_u32!(0x00000009_u32); w.write_u32!(0x0000000C_u32); w.write_u32!(0x000100FD_u32); w.write_u32!(0x00010038_u32)
  w.to_array
end

def call_pkt!(
  mut vm: sess.VmSession,
  opc: UInt16,
  ctx_id: UInt64,
  payload: Bytes,
  mut auth_mgr: sa.AuthManager,
  mut vram: ledger.HeliosVramLedger,
  mut drr: sched.DrrScheduler,
  mut cas: cache.SpirvCas
) -> sa.DispatchOutcome
  vm.dispatch_packet!(opc, ctx_id, 1_u64, true, payload, 1700000000_u64, 1000_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
end

def read_slot(sb: shm_layout.StatusBlockView, slot: UInt16) -> UInt64
  match sb.read_sync_slot(slot)
    when Some(v) then v
    when None    then assert(false); 0_u64
  end
end

def assert_vk_ok(step: StrView, out: sa.DispatchOutcome)
  if out.reply_flags != 0_u16 || out.reply_payload.size < 4_u64
    puts "FAIL #{step}: reply_flags=#{out.reply_flags} len=#{out.reply_payload.size}"
    assert(false)
  end
  rc = endian.read_le_i32(out.reply_payload.as_bytes, 0_u64)
  if rc != 0_i32
    puts "FAIL #{step}: vk_result=#{rc} len=#{out.reply_payload.size}"
    assert(false)
  end
end

struct TestHcmdBuf
  count: UInt32
  body: Array[UInt8]
end

def hcmd_new -> TestHcmdBuf = TestHcmdBuf.new(count: 0_u32, body: Array[UInt8].new)

def push_hcmd_rec!(mut b: TestHcmdBuf, opc: UInt16, flags: UInt16, p: Bytes)
  hdr = cmd_stream.CmdRecordHeader.new(opcode: opc, flags: flags, payload_len: p.size.to_u32).to_le_bytes
  for i in 0...8
    b.body.push!(hdr[i])
  end
  for i in 0_u64...p.size
    b.body.push!(p[i])
  end
  while (b.body.size % 8_u64) != 0_u64
    b.body.push!(0_u8)
  end
  b.count += 1_u32
end

def hcmd_finish(b: TestHcmdBuf) -> Array[UInt8]
  total = 16_u32 + b.body.size.to_u32
  sh = cmd_stream.CmdStreamHeader.create(0_u16, b.count, total).to_le_bytes
  mut out = Array[UInt8].with_capacity(total.to_u64)
  for i in 0...16
    out.push!(sh[i])
  end
  for i in 0_u64...b.body.size
    out.push!(b.body[i])
  end
  out
end

def write_dxvk_image_desc!(mut w: codec.BinWriter, img_h: UInt64, fmt: Int32, width: UInt32, height: UInt32, usage: UInt32)
  w.write_u64!(img_h)
  w.write_u32!(0_u32) # flags
  w.write_i32!(1_i32) # IMAGE_TYPE_2D
  w.write_i32!(fmt)
  w.write_u32!(width); w.write_u32!(height); w.write_u32!(1_u32)
  w.write_u32!(1_u32) # mip_levels
  w.write_u32!(1_u32) # array_layers
  w.write_u32!(1_u32) # samples
  w.write_i32!(0_i32) # TILING_OPTIMAL
  w.write_u32!(usage)
  w.write_i32!(0_i32) # SHARING_MODE_EXCLUSIVE
  w.write_u32!(0_u32) # queue_family_indices len
  w.write_i32!(0_i32) # INITIAL_LAYOUT_UNDEFINED
  w.write_u32!(0_u32) # view_formats len
  w.write_u32!(0_u32) # stencil_usage
end

def test_dxvk_cursor_and_layout_sanitizer
  t.eq!(dffi.sanitize_headless_layout(1000001002_u32), 1_u32)
  t.eq!(dffi.sanitize_headless_layout(2_u32), 2_u32)
  t.eq!(dffi.sanitize_headless_layout(0_u32), 0_u32)
  mut w = codec.BinWriter.create
  w.write_u64!(0x11223344_55667788_u64)
  w.write_u32!(2_u32); w.write_u32!(0_u32)
  w.write_u32!(10_u32); w.write_u32!(20_u32)
  w.write_u32!(3_u32); w.write_u32!(0_u32)
  w.write_u8!(1_u8); w.write_u8!(2_u8); w.write_u8!(3_u8)
  for _p in 0...5
    w.write_u8!(0_u8)
  end
  raw = w.to_array
  mut cur = dxrep.CmdRecCursor.from_bytes(raw.as_bytes)
  assert(cur.rem == raw.size)
  match cur.take_pod!(8_u64)
    when Some(o) then t.eq!(endian.read_le_u64(raw.as_bytes, o), 0x11223344_55667788_u64)
    when None    then assert(false)
  end
  match cur.take_slice!(4_u64, 16_u64)
    when Some((o, n))
      t.eq!(n, 2_u64)
      t.eq!(endian.read_le_u32(raw.as_bytes, o), 10_u32)
      t.eq!(endian.read_le_u32(raw.as_bytes, o + 4_u64), 20_u32)
    when None then assert(false)
  end
  match cur.take_bytes!(16_u64)
    when Some((o, n))
      t.eq!(n, 3_u64)
      t.eq!(raw[o + 2_u64], 3_u8)
    when None then assert(false)
  end
  t.eq!(cur.rem, 0_u64)
end

def test_live_dxvk_wire_compute_graphics_wsi_end_to_end
  mut vm = sess.VmSession.create("vm-dxvk-live", true, true, false)
  _ = vm.enable_real_vulkan!(None)
  if !vm.has_real_vulkan?
    puts "  [skip] no live Vulkan GPU available — skipping live DXVK 2.6+ RTX test"
    return ()
  end
  vm.set_shm_hypervisor_bound!(true)
  # Allocate a 16 MiB page-aligned backing buffer simulating guest COHERENT_SHM super-slab 0.
  mut shm_backing = Array[UInt8].filled(16_777_216_u64 + 65536_u64, 0_u8)
  raw_p = ffi.ptr_to_u64(shm_backing.as_mut_ptr)
  aligned_base = ((raw_p + 65535_u64) / 65536_u64) * 65536_u64
  base_delta = aligned_base - raw_p
  _ = vm.register_pinned_shm!(abi.u64_to_raw(aligned_base), 16_777_216_u64)
  vm.set_shm_coherent_heap_offset!(0_u64)
  # Allocate a 4 KiB page simulating HostStatusBlock so we verify atomic sync_slots[0..479] live!
  mut sb_backing = Array[UInt8].filled(4096_u64, 0_u8)
  sb_view = shm_layout.StatusBlockView.from_addr(ffi.ptr_to_u64(sb_backing.as_mut_ptr))
  vm.set_status_block_addr!(sb_view.addr)

  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(2_147_483_648_u64, 1_073_741_824_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-dxvk-live", hard_limit_bytes: 1_073_741_824_u64, soft_limit_bytes: 536_870_912_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-dxvk-live")
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # 1. Exact Windows DXVK 2.6+ bootstrap: OP_CTRL_CREATE_CONTEXT (0x0004) -> OP_VK_CREATE_DEVICE (0x0105).
  mut w_ctx = codec.BinWriter.create
  w_ctx.write_str!("Quasimorph"); w_ctx.write_u32!(1_u32); w_ctx.write_u32!(0x0040_3000_u32)
  r_ctx = call_pkt!(mut vm, op.OP_CTRL_CREATE_CONTEXT, 0_u64, w_ctx.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert(r_ctx.reply_flags == 0_u16)
  inst_ctx = endian.read_le_u64(r_ctx.reply_payload.as_bytes, 0_u64)
  assert(inst_ctx > 0_u64)
  dev_h = match handle.HeliosHandle.pack(handle.HandleType::Device, 1_u8, 1_u16, 1_u32) when Some(h) then h.raw when None then 0_u64 end
  dev_ctx = (inst_ctx << 8_u64) | 1_u64

  mut w_dev = codec.BinWriter.create
  w_dev.write_u64!(dev_h)
  w_dev.write_u32!(0_u32) # physical_device_index
  w_dev.write_u32!(0_u32) # enabled_extensions len
  w_dev.write_u32!(1_u32); w_dev.write_u32!(0_u32); w_dev.write_u32!(1_u32) # 1 queue family
  w_dev.write_bool!(true) # request_bda
  r_dev = call_pkt!(mut vm, op.OP_VK_CREATE_DEVICE, dev_ctx, w_dev.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert(r_dev.reply_flags == 0_u16)
  assert(r_dev.reply_payload.size >= 24_u64)
  t.eq!(endian.read_le_i32(r_dev.reply_payload.as_bytes, 0_u64), 0_i32)

  # 2. Exact Win11 Quasimorph image + device-image-reqs + subresource layout + memory + view + sampler!
  img_h: UInt64 = 0x09020001_00000000_u64
  mut w_im = codec.BinWriter.create
  write_dxvk_image_desc!(mut w_im, img_h, 37_i32, 64_u32, 64_u32, abi.VK_IMAGE_USAGE_SAMPLED | abi.VK_IMAGE_USAGE_TRANSFER_DST | abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT)
  assert_vk_ok("s1", call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE, dev_ctx, w_im.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  mut w_imr = codec.BinWriter.create; w_imr.write_u64!(img_h)
  r_imr = call_pkt!(mut vm, op.OP_VK_GET_IMAGE_MEM_REQS, dev_ctx, w_imr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s2", r_imr)
  t.eq!(r_imr.reply_payload.size, 24_u64)
  img_req_sz = endian.read_le_u64(r_imr.reply_payload.as_bytes, 4_u64)
  img_req_mt = endian.read_le_u32(r_imr.reply_payload.as_bytes, 20_u64)
  assert(img_req_sz >= 64_u64 * 64_u64 * 4_u64)

  # OP_VK_GET_DEVICE_IMAGE_MEM_REQS (0x015B) + OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT (0x015C)
  r_dimr = call_pkt!(mut vm, op.OP_VK_GET_DEVICE_IMAGE_MEM_REQS, dev_ctx, w_im.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s3", r_dimr); t.eq!(r_dimr.reply_payload.size, 24_u64)
  assert(endian.read_le_u64(r_dimr.reply_payload.as_bytes, 4_u64) >= 64_u64 * 64_u64 * 4_u64)

  mut w_disl = codec.BinWriter.create
  write_dxvk_image_desc!(mut w_disl, 0_u64, 37_i32, 32_u32, 32_u32, abi.VK_IMAGE_USAGE_TRANSFER_SRC)
  w_disl.write_u32!(1_u32); w_disl.write_u32!(0_u32); w_disl.write_u32!(0_u32)
  r_disl = call_pkt!(mut vm, op.OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT, dev_ctx, w_disl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_disl.reply_payload.size, 44_u64)

  mut w_isl = codec.BinWriter.create; w_isl.write_u64!(img_h); w_isl.write_u32!(1_u32); w_isl.write_u32!(0_u32); w_isl.write_u32!(0_u32)
  r_isl = call_pkt!(mut vm, op.OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT, dev_ctx, w_isl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_isl.reply_payload.size, 44_u64)

  # Allocate dedicated device-local memory + BindImageMemory2 + CreateImageView + CreateSampler
  mut mt_idx: UInt32 = 0_u32
  for b in 0_u32...32_u32
    if (img_req_mt & (1_u32 << b)) != 0_u32 then mt_idx = b; break end
  end
  img_mem_h: UInt64 = 0x05020001_00000001_u64
  mut w_am = codec.BinWriter.create
  w_am.write_u64!(img_mem_h); w_am.write_u64!(img_req_sz); w_am.write_u32!(mt_idx)
  w_am.write_u32!(0_u32); w_am.write_u64!(img_h); w_am.write_u64!(0_u64)
  assert_vk_ok("s4", call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_ctx, w_am.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  mut w_bi = codec.BinWriter.create
  w_bi.write_u32!(1_u32); w_bi.write_u64!(img_h); w_bi.write_u64!(img_mem_h); w_bi.write_u64!(0_u64)
  assert_vk_ok("s5", call_pkt!(mut vm, op.OP_VK_BIND_IMAGE_MEMORY2, dev_ctx, w_bi.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  iv_h: UInt64 = 0x0A020001_00000001_u64
  mut w_iv = codec.BinWriter.create
  w_iv.write_u64!(iv_h); w_iv.write_u32!(0_u32); w_iv.write_u64!(img_h); w_iv.write_i32!(1_i32); w_iv.write_i32!(37_i32)
  w_iv.write_i32!(0_i32); w_iv.write_i32!(0_i32); w_iv.write_i32!(0_i32); w_iv.write_i32!(0_i32)
  w_iv.write_u32!(1_u32); w_iv.write_u32!(0_u32); w_iv.write_u32!(1_u32); w_iv.write_u32!(0_u32); w_iv.write_u32!(1_u32)
  w_iv.write_u32!(0_u32); w_iv.write_bool!(false); w_iv.write_u32!(0_u32)
  assert_vk_ok("s6", call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE_VIEW, dev_ctx, w_iv.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  samp_h: UInt64 = 0x0B020001_00000001_u64
  mut w_sp = codec.BinWriter.create
  w_sp.write_u64!(samp_h); w_sp.write_u32!(0_u32); w_sp.write_i32!(1_i32); w_sp.write_i32!(1_i32); w_sp.write_i32!(1_i32)
  w_sp.write_i32!(0_i32); w_sp.write_i32!(0_i32); w_sp.write_i32!(0_i32); w_sp.write_u32!(0_u32)
  w_sp.write_bool!(true); w_sp.write_u32!(0x4080_0000_u32) # 4.0f aniso
  w_sp.write_bool!(false); w_sp.write_i32!(0_i32); w_sp.write_u32!(0_u32); w_sp.write_u32!(0x4180_0000_u32)
  w_sp.write_i32!(0_i32); w_sp.write_bool!(false)
  w_sp.write_bool!(false); w_sp.write_u32!(0_u32); w_sp.write_u32!(0_u32); w_sp.write_u32!(0_u32); w_sp.write_u32!(0_u32); w_sp.write_i32!(0_i32)
  w_sp.write_bool!(false); w_sp.write_i32!(0_i32)
  w_sp.write_bool!(false); w_sp.write_i32!(0_i32); w_sp.write_i32!(0_i32); w_sp.write_i32!(0_i32); w_sp.write_i32!(0_i32); w_sp.write_bool!(false)
  assert_vk_ok("s7", call_pkt!(mut vm, op.OP_VK_CREATE_SAMPLER, dev_ctx, w_sp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # 3. COHERENT_SHM super-slab sub-allocation (OP_VK_REGISTER_SHM_MEMORY 26B) + Storage & Staging Buffers!
  shm_mem_h: UInt64 = 0x05020001_00000002_u64
  shm_off: UInt64 = 4096_u64
  mut w_rshm = codec.BinWriter.create
  w_rshm.write_u64!(shm_mem_h); w_rshm.write_u16!(0_u16); w_rshm.write_u64!(shm_off); w_rshm.write_u64!(65536_u64)
  assert_vk_ok("s8", call_pkt!(mut vm, op.OP_VK_REGISTER_SHM_MEMORY, dev_ctx, w_rshm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  buf_h: UInt64 = 0x07020001_00000001_u64
  mut w_cb = codec.BinWriter.create
  w_cb.write_u64!(buf_h); w_cb.write_u32!(0_u32); w_cb.write_u64!(4096_u64)
  w_cb.write_u32!(abi.VK_BUFFER_USAGE_STORAGE_BUFFER | abi.VK_BUFFER_USAGE_TRANSFER_SRC | abi.VK_BUFFER_USAGE_TRANSFER_DST | 0x0000_0004_u32 | 0x0002_0000_u32)
  w_cb.write_i32!(0_i32); w_cb.write_u32!(0_u32)
  assert_vk_ok("s9", call_pkt!(mut vm, op.OP_VK_CREATE_BUFFER, dev_ctx, w_cb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  mut w_bmr = codec.BinWriter.create; w_bmr.write_u64!(buf_h)
  r_bmr = call_pkt!(mut vm, op.OP_VK_GET_BUFFER_MEM_REQS, dev_ctx, w_bmr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s10", r_bmr); t.eq!(r_bmr.reply_payload.size, 24_u64)

  mut w_bb = codec.BinWriter.create
  w_bb.write_u32!(1_u32); w_bb.write_u64!(buf_h); w_bb.write_u64!(shm_mem_h); w_bb.write_u64!(0_u64)
  assert_vk_ok("s11", call_pkt!(mut vm, op.OP_VK_BIND_BUFFER_MEMORY2, dev_ctx, w_bb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Second COHERENT_SHM buffer at offset 16384 for ReadbackShm WSI test!
  rb_buf_h: UInt64 = 0x07020001_00000002_u64
  mut w_cb2 = codec.BinWriter.create
  w_cb2.write_u64!(rb_buf_h); w_cb2.write_u32!(0_u32); w_cb2.write_u64!(64_u64 * 64_u64 * 4_u64)
  w_cb2.write_u32!(abi.VK_BUFFER_USAGE_TRANSFER_DST | abi.VK_BUFFER_USAGE_TRANSFER_SRC)
  w_cb2.write_i32!(0_i32); w_cb2.write_u32!(0_u32)
  assert_vk_ok("s12", call_pkt!(mut vm, op.OP_VK_CREATE_BUFFER, dev_ctx, w_cb2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_bb2 = codec.BinWriter.create
  w_bb2.write_u32!(1_u32); w_bb2.write_u64!(rb_buf_h); w_bb2.write_u64!(shm_mem_h); w_bb2.write_u64!(16384_u64)
  assert_vk_ok("s13", call_pkt!(mut vm, op.OP_VK_BIND_BUFFER_MEMORY2, dev_ctx, w_bb2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  r_bda = call_pkt!(mut vm, op.OP_VK_GET_BUFFER_DEVICE_ADDRESS, dev_ctx, w_bmr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_bda.reply_payload.size, 12_u64)

  bv_h: UInt64 = 0x08020001_00000001_u64
  mut w_bv = codec.BinWriter.create
  w_bv.write_u64!(bv_h); w_bv.write_u32!(0_u32); w_bv.write_u64!(buf_h); w_bv.write_i32!(98_i32); w_bv.write_u64!(0_u64); w_bv.write_u64!(256_u64)
  assert_vk_ok("s14", call_pkt!(mut vm, op.OP_VK_CREATE_BUFFER_VIEW, dev_ctx, w_bv.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # 4. Descriptors (Exact Quasimorph DSL + Pool + Alloc + Update INCLUDING Robustness2 nullDescriptor!)
  dsl_h: UInt64 = 0x0E010001_00000014_u64
  mut w_dsl = codec.BinWriter.create
  w_dsl.write_u64!(dsl_h); w_dsl.write_u32!(0_u32); w_dsl.write_u32!(2_u32)
  # binding 0: STORAGE_BUFFER (compute) -> binding, type, count, stages, binding_flags, imm_samplers_len
  w_dsl.write_u32!(0_u32); w_dsl.write_i32!(7_i32); w_dsl.write_u32!(1_u32); w_dsl.write_u32!(0x20_u32); w_dsl.write_u32!(0_u32); w_dsl.write_u32!(0_u32)
  # binding 1: UNIFORM_BUFFER (tests Robustness2 nullDescriptor!)
  w_dsl.write_u32!(1_u32); w_dsl.write_i32!(6_i32); w_dsl.write_u32!(1_u32); w_dsl.write_u32!(0x20_u32); w_dsl.write_u32!(0_u32); w_dsl.write_u32!(0_u32)
  w_dsl.write_u32!(0_u32) # mutable_descriptor_type_lists len
  assert_vk_ok("s15", call_pkt!(mut vm, op.OP_VK_CREATE_DESC_SET_LAYOUT, dev_ctx, w_dsl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  r_dsl_sup = call_pkt!(mut vm, op.OP_VK_GET_DESC_SET_LAYOUT_SUPPORT, dev_ctx, w_dsl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert(r_dsl_sup.reply_flags == 0_u16)

  dp_h: UInt64 = 0x0F020001_00000000_u64
  mut w_dp = codec.BinWriter.create
  w_dp.write_u64!(dp_h); w_dp.write_u32!(1_u32); w_dp.write_u32!(8_u32); w_dp.write_u32!(2_u32)
  w_dp.write_i32!(7_i32); w_dp.write_u32!(8_u32)
  w_dp.write_i32!(6_i32); w_dp.write_u32!(8_u32)
  w_dp.write_u32!(0_u32)
  assert_vk_ok("s16", call_pkt!(mut vm, op.OP_VK_CREATE_DESC_POOL, dev_ctx, w_dp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  ds_h: UInt64 = 0x10020001_00000001_u64
  mut w_ads = codec.BinWriter.create
  w_ads.write_u64!(dp_h); w_ads.write_u32!(1_u32); w_ads.write_u64!(ds_h)
  w_ads.write_u32!(1_u32); w_ads.write_u64!(dsl_h); w_ads.write_u32!(0_u32)
  assert_vk_ok("s17", call_pkt!(mut vm, op.OP_VK_ALLOCATE_DESC_SETS, dev_ctx, w_ads.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  mut w_uds = codec.BinWriter.create
  w_uds.write_u32!(2_u32)
  # Write 0: real COHERENT_SHM storage buffer
  w_uds.write_u64!(ds_h); w_uds.write_u32!(0_u32); w_uds.write_u32!(0_u32); w_uds.write_u32!(1_u32); w_uds.write_i32!(7_i32)
  w_uds.write_u32!(0_u32); w_uds.write_u32!(1_u32); w_uds.write_u64!(buf_h); w_uds.write_u64!(0_u64); w_uds.write_u64!(64_u64)
  w_uds.write_u32!(0_u32); w_uds.write_u32!(0_u32); w_uds.write_u32!(0_u32)
  # Write 1: NULL_HANDLE descriptor (proves CRIT-3 Robustness2 nullDescriptor is active on live RTX device!)
  w_uds.write_u64!(ds_h); w_uds.write_u32!(1_u32); w_uds.write_u32!(0_u32); w_uds.write_u32!(1_u32); w_uds.write_i32!(6_i32)
  w_uds.write_u32!(0_u32); w_uds.write_u32!(1_u32); w_uds.write_u64!(0_u64); w_uds.write_u64!(0_u64); w_uds.write_u64!(0xFFFF_FFFF_FFFF_FFFF_u64)
  w_uds.write_u32!(0_u32); w_uds.write_u32!(0_u32); w_uds.write_u32!(0_u32)
  w_uds.write_u32!(0_u32) # copies
  assert_vk_ok("s18", call_pkt!(mut vm, op.OP_VK_UPDATE_DESC_SETS, dev_ctx, w_uds.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # 5. Shaders + PipelineLayout + PipelineCache + ComputePipeline + RenderPass2 + Framebuffer + DynamicRendering GraphicsPipeline
  cs_h: UInt64 = 0x0C020001_00000001_u64
  vs_h: UInt64 = 0x0C020001_00000002_u64
  fs_h: UInt64 = 0x0C020001_00000003_u64
  cs_code = build_compute_spirv; vs_code = build_vert_spirv; fs_code = build_frag_spirv
  for si in 0...3
    sh = if si == 0 then cs_h elsif si == 1 then vs_h else fs_h end
    sc = if si == 0 then cs_code.as_bytes elsif si == 1 then vs_code.as_bytes else fs_code.as_bytes end
    digest = cache.blake3_hash(sc)
    mut w_sm = codec.BinWriter.create
    w_sm.write_u64!(sh)
    for bi in 0...32
      w_sm.write_u8!(digest[bi])
    end
    w_sm.write_bytes!(sc)
    assert_vk_ok("s19", call_pkt!(mut vm, op.OP_VK_CREATE_SHADER_MODULE, dev_ctx, w_sm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  end

  # Verify CREATE_SHADER_MODULE_BY_HASH returns CAS miss cleanly
  mut w_smh = codec.BinWriter.create; w_smh.write_u64!(0x0C020001_00000099_u64)
  for _bi in 0...32
    w_smh.write_u8!(0xAA_u8)
  end
  r_smh = call_pkt!(mut vm, op.OP_VK_CREATE_SHADER_MODULE_BY_HASH, dev_ctx, w_smh.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert(r_smh.reply_payload.size >= 4_u64)

  pl_h: UInt64 = 0x11020001_00000001_u64
  mut w_pl = codec.BinWriter.create
  w_pl.write_u64!(pl_h); w_pl.write_u32!(0_u32); w_pl.write_u32!(1_u32); w_pl.write_u64!(dsl_h); w_pl.write_u32!(0_u32)
  assert_vk_ok("s20", call_pkt!(mut vm, op.OP_VK_CREATE_PIPELINE_LAYOUT, dev_ctx, w_pl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  pc_h: UInt64 = 0x12020001_00000001_u64
  mut w_pc = codec.BinWriter.create; w_pc.write_u64!(pc_h); w_pc.write_u32!(0_u32); w_pc.write_u32!(0_u32)
  assert_vk_ok("s21", call_pkt!(mut vm, op.OP_VK_CREATE_PIPELINE_CACHE, dev_ctx, w_pc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_pcg = codec.BinWriter.create; w_pcg.write_u64!(pc_h)
  assert_vk_ok("s22", call_pkt!(mut vm, op.OP_VK_GET_PIPELINE_CACHE_DATA, dev_ctx, w_pcg.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_pcm = codec.BinWriter.create; w_pcm.write_u64!(pc_h); w_pcm.write_u32!(0_u32)
  assert_vk_ok("s23", call_pkt!(mut vm, op.OP_VK_MERGE_PIPELINE_CACHES, dev_ctx, w_pcm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  cp_h: UInt64 = 0x13020001_00000001_u64
  mut w_cp = codec.BinWriter.create
  w_cp.write_u64!(pc_h); w_cp.write_u32!(1_u32)
  w_cp.write_u64!(cp_h); w_cp.write_u32!(0_u32)
  w_cp.write_u32!(0_u32); w_cp.write_u32!(0x20_u32); w_cp.write_u64!(cs_h); w_cp.write_str!("main")
  w_cp.write_u32!(0_u32); w_cp.write_u32!(0_u32); w_cp.write_u32!(0_u32)
  w_cp.write_u64!(pl_h)
  assert_vk_ok("s24", call_pkt!(mut vm, op.OP_VK_CREATE_COMPUTE_PIPELINES, dev_ctx, w_cp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # RenderPass2 with PRESENT_SRC_KHR (1000001002) final_layout -> sanitized to GENERAL!
  rp_h: UInt64 = 0x14020001_00000001_u64
  mut w_rp = codec.BinWriter.create
  w_rp.write_u64!(rp_h); w_rp.write_u32!(0_u32); w_rp.write_u32!(1_u32)
  w_rp.write_u32!(0_u32); w_rp.write_i32!(37_i32); w_rp.write_u32!(1_u32)
  w_rp.write_i32!(1_i32); w_rp.write_i32!(0_i32); w_rp.write_i32!(2_i32); w_rp.write_i32!(1_i32)
  w_rp.write_i32!(0_i32); w_rp.write_i32!(1000001002_i32)
  w_rp.write_u32!(1_u32) # 1 subpass
  w_rp.write_u32!(0_u32); w_rp.write_i32!(0_i32); w_rp.write_u32!(0_u32)
  w_rp.write_u32!(0_u32) # input
  w_rp.write_u32!(1_u32); w_rp.write_u32!(0_u32); w_rp.write_i32!(2_i32); w_rp.write_u32!(1_u32)
  w_rp.write_u32!(0_u32); w_rp.write_bool!(false); w_rp.write_u32!(0_u32)
  w_rp.write_bool!(false); w_rp.write_bool!(false); w_rp.write_i32!(0_i32); w_rp.write_i32!(0_i32)
  w_rp.write_u32!(0_u32); w_rp.write_u32!(0_u32)
  assert_vk_ok("s25", call_pkt!(mut vm, op.OP_VK_CREATE_RENDER_PASS2, dev_ctx, w_rp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  fb_h: UInt64 = 0x15020001_00000001_u64
  mut w_fb = codec.BinWriter.create
  w_fb.write_u64!(fb_h); w_fb.write_u32!(0_u32); w_fb.write_u64!(rp_h); w_fb.write_u32!(1_u32); w_fb.write_u64!(iv_h)
  w_fb.write_u32!(64_u32); w_fb.write_u32!(64_u32); w_fb.write_u32!(1_u32)
  assert_vk_ok("s26", call_pkt!(mut vm, op.OP_VK_CREATE_FRAMEBUFFER, dev_ctx, w_fb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Dynamic Rendering Graphics Pipeline (render_pass = 0, color_fmts = [37 R8G8B8A8_UNORM])
  gp_h: UInt64 = 0x13020001_00000002_u64
  mut w_gp = codec.BinWriter.create
  w_gp.write_u64!(pc_h); w_gp.write_u32!(1_u32)
  w_gp.write_u64!(gp_h); w_gp.write_u32!(0_u32); w_gp.write_u32!(2_u32)
  # stage 0: VS
  w_gp.write_u32!(0_u32); w_gp.write_u32!(0x01_u32); w_gp.write_u64!(vs_h); w_gp.write_str!("main"); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32)
  # stage 1: FS
  w_gp.write_u32!(0_u32); w_gp.write_u32!(0x10_u32); w_gp.write_u64!(fs_h); w_gp.write_str!("main"); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32)
  w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32) # vb, va
  w_gp.write_i32!(3_i32); w_gp.write_bool!(false); w_gp.write_u32!(0_u32) # TRIANGLE_LIST
  w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(1_u32); w_gp.write_u32!(1_u32) # dynamic viewport/scissor
  # rast
  w_gp.write_bool!(false); w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_u32!(0_u32); w_gp.write_i32!(0_i32)
  w_gp.write_bool!(false); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(abi.F32_ONE_BITS)
  # ms
  w_gp.write_u32!(1_u32); w_gp.write_bool!(false); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_bool!(false); w_gp.write_bool!(false)
  # ds
  w_gp.write_bool!(false); w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_bool!(false); w_gp.write_bool!(false)
  for _k in 0...14
    w_gp.write_u32!(0_u32)
  end
  w_gp.write_u32!(0_u32); w_gp.write_u32!(abi.F32_ONE_BITS)
  # cb
  w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_u32!(1_u32)
  w_gp.write_bool!(false); w_gp.write_u32!(1_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(1_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0xF_u32)
  w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32)
  # dynamic states: VIEWPORT(0), SCISSOR(1)
  w_gp.write_u32!(2_u32); w_gp.write_i32!(0_i32); w_gp.write_i32!(1_i32)
  # tail: layout, rp=0 (dynamic rendering!), subpass=0, view_mask=0, color_fmts=[37]
  w_gp.write_u64!(pl_h); w_gp.write_u64!(0_u64); w_gp.write_u32!(0_u32); w_gp.write_u32!(0_u32)
  w_gp.write_u32!(1_u32); w_gp.write_i32!(37_i32); w_gp.write_i32!(0_i32); w_gp.write_i32!(0_i32)
  w_gp.write_u32!(0_u32) # divisors
  w_gp.write_bool!(true); w_gp.write_bool!(true) # depth clip enable (CRIT-3!)
  w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_bool!(false); w_gp.write_u32!(0_u32)
  w_gp.write_bool!(false); w_gp.write_bool!(true); w_gp.write_i32!(0_i32) # provoking vertex (CRIT-3!)
  w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_bool!(false); w_gp.write_u32!(1_u32); w_gp.write_u16!(0xFFFF_u16)
  w_gp.write_u32!(0_u32); w_gp.write_bool!(false); w_gp.write_u64!(0_u64); w_gp.write_bool!(true); w_gp.write_bool!(true)
  # trailing optional fields
  w_gp.write_bool!(false); w_gp.write_i32!(0_i32); w_gp.write_u32!(0_u32)
  w_gp.write_bool!(false); w_gp.write_u32!(1_u32); w_gp.write_u32!(1_u32); w_gp.write_i32!(0_i32); w_gp.write_i32!(0_i32)
  w_gp.write_bool!(false); w_gp.write_u32!(0_u32); w_gp.write_bool!(false); w_gp.write_u32!(0_u32); w_gp.write_bool!(false); w_gp.write_bool!(false)
  assert_vk_ok("s27", call_pkt!(mut vm, op.OP_VK_CREATE_GRAPHICS_PIPELINES, dev_ctx, w_gp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Regression (#813): unregistered PS handle (0x57) or 0 stages must return VK_ERROR_UNKNOWN without trapping NVIDIA driver!
  mut w_bad_gp = codec.BinWriter.create
  w_bad_gp.write_u64!(0_u64); w_bad_gp.write_u32!(1_u32)
  w_bad_gp.write_u64!(0x0E020001_00000099_u64); w_bad_gp.write_u32!(0_u32)
  w_bad_gp.write_u32!(2_u32)
  w_bad_gp.write_u32!(0_u32); w_bad_gp.write_u32!(0x0000_0001_u32); w_bad_gp.write_u64!(vs_h); w_bad_gp.write_str!("main"); w_bad_gp.write_u32!(0_u32); _ = w_bad_gp.write_bytes!(Array[UInt8].new.as_bytes); w_bad_gp.write_u32!(0_u32)
  w_bad_gp.write_u32!(0_u32); w_bad_gp.write_u32!(0x0000_0010_u32); w_bad_gp.write_u64!(0x57_u64); w_bad_gp.write_str!("main"); w_bad_gp.write_u32!(0_u32); _ = w_bad_gp.write_bytes!(Array[UInt8].new.as_bytes); w_bad_gp.write_u32!(0_u32)
  r_bad_gp = call_pkt!(mut vm, op.OP_VK_CREATE_GRAPHICS_PIPELINES, dev_ctx, w_bad_gp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_bad_gp.reply_payload.as_bytes, 0_u64) != 0_i32, true)
  mut w_zero_gp = codec.BinWriter.create
  w_zero_gp.write_u64!(0_u64); w_zero_gp.write_u32!(1_u32)
  w_zero_gp.write_u64!(0x0E020001_0000009A_u64); w_zero_gp.write_u32!(0_u32); w_zero_gp.write_u32!(0_u32)
  r_zero_gp = call_pkt!(mut vm, op.OP_VK_CREATE_GRAPHICS_PIPELINES, dev_ctx, w_zero_gp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_zero_gp.reply_payload.as_bytes, 0_u64) != 0_i32, true)

  # Regression (#844): compute shader requiring DescriptorSet 0 rejected cleanly against 0-set PipelineLayout (prevents Xid 31)!
  empty_pl_h: UInt64 = 0x10020001_00000099_u64
  mut w_epl = codec.BinWriter.create; w_epl.write_u64!(empty_pl_h); w_epl.write_u32!(0_u32); w_epl.write_u32!(0_u32); w_epl.write_u32!(0_u32)
  assert_vk_ok("s27b", call_pkt!(mut vm, op.OP_VK_CREATE_PIPELINE_LAYOUT, dev_ctx, w_epl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_bad_cp = codec.BinWriter.create
  w_bad_cp.write_u64!(0_u64); w_bad_cp.write_u32!(1_u32)
  w_bad_cp.write_u64!(0x0E020001_0000009B_u64); w_bad_cp.write_u32!(0_u32)
  w_bad_cp.write_u32!(0_u32); w_bad_cp.write_u32!(0x0000_0020_u32); w_bad_cp.write_u64!(cs_h); w_bad_cp.write_str!("main"); w_bad_cp.write_u32!(0_u32); _ = w_bad_cp.write_bytes!(Array[UInt8].new.as_bytes); w_bad_cp.write_u32!(0_u32)
  w_bad_cp.write_u64!(empty_pl_h); w_bad_cp.write_u64!(0_u64)
  r_bad_cp = call_pkt!(mut vm, op.OP_VK_CREATE_COMPUTE_PIPELINES, dev_ctx, w_bad_cp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_bad_cp.reply_payload.as_bytes, 0_u64) != 0_i32, true)

  # 6. Sync: Timeline Semaphore (sync_slot=11), Binary Acquire Semaphore, Guest Fence (sync_slot=10), Event, QueryPool, Calibrated Timestamps
  sem_h: UInt64 = 0x16020001_00000001_u64
  mut w_sem = codec.BinWriter.create; w_sem.write_u64!(sem_h); w_sem.write_bool!(true); w_sem.write_u64!(5_u64); w_sem.write_u16!(11_u16)
  assert_vk_ok("s28", call_pkt!(mut vm, op.OP_VK_CREATE_SEMAPHORE, dev_ctx, w_sem.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(read_slot(sb_view, 11_u16), 5_u64)
  mut w_ss = codec.BinWriter.create; w_ss.write_u64!(sem_h); w_ss.write_u64!(9_u64)
  assert_vk_ok("s29", call_pkt!(mut vm, op.OP_VK_SIGNAL_SEMAPHORE, dev_ctx, w_ss.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(read_slot(sb_view, 11_u16), 9_u64)
  mut w_gc = codec.BinWriter.create; w_gc.write_u64!(sem_h)
  r_gc = call_pkt!(mut vm, op.OP_VK_GET_SEMAPHORE_COUNTER, dev_ctx, w_gc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s30", r_gc); t.eq!(endian.read_le_u64(r_gc.reply_payload.as_bytes, 4_u64), 9_u64)
  mut w_ws = codec.BinWriter.create; w_ws.write_u32!(0_u32); w_ws.write_u32!(1_u32); w_ws.write_u64!(sem_h); w_ws.write_u32!(1_u32); w_ws.write_u64!(9_u64); w_ws.write_u64!(5_000_000_u64)
  assert_vk_ok("s31", call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_ctx, w_ws.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Binary semaphore for OP_WSI_ACQUIRE_SYNC + guest fence wired to HostStatusBlock.sync_slots[10]
  acq_sem_h: UInt64 = 0x16020001_00000002_u64
  mut w_asem = codec.BinWriter.create; w_asem.write_u64!(acq_sem_h); w_asem.write_bool!(false); w_asem.write_u64!(0_u64); w_asem.write_u16!(0xFFFF_u16)
  assert_vk_ok("s31b", call_pkt!(mut vm, op.OP_VK_CREATE_SEMAPHORE, dev_ctx, w_asem.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  fence_h: UInt64 = 0x15020001_00000010_u64
  mut w_fn = codec.BinWriter.create; w_fn.write_u64!(fence_h); w_fn.write_bool!(false); w_fn.write_u16!(10_u16)
  assert_vk_ok("s31c", call_pkt!(mut vm, op.OP_VK_CREATE_FENCE, dev_ctx, w_fn.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(read_slot(sb_view, 10_u16), 0_u64)

  ev_h: UInt64 = 0x17020001_00000001_u64
  mut w_ev = codec.BinWriter.create; w_ev.write_u64!(ev_h); w_ev.write_u32!(0_u32)
  assert_vk_ok("s32", call_pkt!(mut vm, op.OP_VK_CREATE_EVENT, dev_ctx, w_ev.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_ev1 = codec.BinWriter.create; w_ev1.write_u64!(ev_h)
  assert_vk_ok("s33", call_pkt!(mut vm, op.OP_VK_SET_EVENT, dev_ctx, w_ev1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  r_evs = call_pkt!(mut vm, op.OP_VK_GET_EVENT_STATUS, dev_ctx, w_ev1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_evs.reply_payload.as_bytes, 0_u64), 3_i32) # VK_EVENT_SET
  assert_vk_ok("s34", call_pkt!(mut vm, op.OP_VK_RESET_EVENT, dev_ctx, w_ev1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  qp_h: UInt64 = 0x18020001_00000001_u64
  mut w_qp = codec.BinWriter.create; w_qp.write_u64!(qp_h); w_qp.write_u32!(0_u32); w_qp.write_i32!(2_i32); w_qp.write_u32!(4_u32); w_qp.write_u32!(0_u32)
  assert_vk_ok("s35", call_pkt!(mut vm, op.OP_VK_CREATE_QUERY_POOL, dev_ctx, w_qp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_qpr = codec.BinWriter.create; w_qpr.write_u64!(qp_h); w_qpr.write_u32!(0_u32); w_qpr.write_u32!(4_u32)
  assert_vk_ok("s36", call_pkt!(mut vm, op.OP_VK_RESET_QUERY_POOL, dev_ctx, w_qpr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  assert_vk_ok("s37", call_pkt!(mut vm, op.OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS, dev_ctx, Array[UInt8].new.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_ct = codec.BinWriter.create; w_ct.write_u32!(1_u32); w_ct.write_i32!(1_i32)
  assert_vk_ok("s38", call_pkt!(mut vm, op.OP_VK_GET_CALIBRATED_TIMESTAMPS, dev_ctx, w_ct.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # 7. LIVE RTX A5000 COMPUTE EXECUTION via DXVK HCMD over COHERENT_SHM!
  # Seed [10, 20, 30, 40] directly into shm_backing at (base_delta + shm_off).
  for i in 0_u64...4_u64
    abi.put_u32!(mut shm_backing, (base_delta + shm_off + i * 4_u64).to_int, ((i + 1_u64) * 10_u64).to_u32)
  end
  mut csb = hcmd_new
  # BindPipeline(COMPUTE=1)
  mut rp_bp = codec.BinWriter.create; rp_bp.write_u64!(cp_h); rp_bp.write_u32!(1_u32); rp_bp.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_BIND_PIPELINE, 0_u16, rp_bp.to_array.as_bytes)
  # BindDescriptorSets
  mut rp_bds = codec.BinWriter.create
  rp_bds.write_u64!(pl_h); rp_bds.write_u32!(1_u32); rp_bds.write_u32!(0_u32)
  rp_bds.write_u32!(1_u32); rp_bds.write_u32!(0_u32); rp_bds.write_u64!(ds_h)
  rp_bds.write_u32!(0_u32); rp_bds.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, rp_bds.to_array.as_bytes)
  # Dispatch(4, 1, 1)
  mut rp_disp = codec.BinWriter.create; rp_disp.write_u32!(4_u32); rp_disp.write_u32!(1_u32); rp_disp.write_u32!(1_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_DISPATCH, 0_u16, rp_disp.to_array.as_bytes)
  # SetEvent2 + WaitEvents2 + ResetEvent2 (proves CRIT-4 WAIT_EVENTS2 live!)
  mut rp_sev = codec.BinWriter.create
  rp_sev.write_u64!(ev_h)
  rp_sev.write_u32!(1_u32); rp_sev.write_u32!(0_u32)
  rp_sev.write_u64!(0x800_u64); rp_sev.write_u64!(0x40_u64); rp_sev.write_u64!(0x1000_u64); rp_sev.write_u64!(0x1000_u64)
  rp_sev.write_u32!(0_u32); rp_sev.write_u32!(0_u32); rp_sev.write_u32!(0_u32); rp_sev.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_SET_EVENT2, 0_u16, rp_sev.to_array.as_bytes)
  mut rp_wev = codec.BinWriter.create
  rp_wev.write_u32!(1_u32); rp_wev.write_u32!(0_u32)
  rp_wev.write_u32!(1_u32); rp_wev.write_u32!(0_u32); rp_wev.write_u64!(ev_h)
  rp_wev.write_u32!(1_u32); rp_wev.write_u32!(0_u32)
  rp_wev.write_u64!(0x800_u64); rp_wev.write_u64!(0x40_u64); rp_wev.write_u64!(0x1000_u64); rp_wev.write_u64!(0x1000_u64)
  rp_wev.write_u32!(0_u32); rp_wev.write_u32!(0_u32); rp_wev.write_u32!(0_u32); rp_wev.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_WAIT_EVENTS2, 0_u16, rp_wev.to_array.as_bytes)
  mut rp_rev = codec.BinWriter.create; rp_rev.write_u64!(ev_h); rp_rev.write_u64!(0x1000_u64)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_RESET_EVENT2, 0_u16, rp_rev.to_array.as_bytes)
  # FillBuffer at offset 64 (16 bytes of 0xCAFEBABE)
  mut rp_fb = codec.BinWriter.create; rp_fb.write_u64!(buf_h); rp_fb.write_u64!(64_u64); rp_fb.write_u64!(16_u64); rp_fb.write_u32!(0xCAFE_BABE_u32); rp_fb.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, rp_fb.to_array.as_bytes)
  # PipelineBarrier2 (COMPUTE|TRANSFER -> HOST_READ)
  mut rp_pb = codec.BinWriter.create
  rp_pb.write_u32!(1_u32); rp_pb.write_u32!(0_u32)
  rp_pb.write_u64!(0x1800_u64); rp_pb.write_u64!(0x1040_u64); rp_pb.write_u64!(0x4000_u64); rp_pb.write_u64!(0x2000_u64)
  rp_pb.write_u32!(0_u32); rp_pb.write_u32!(0_u32); rp_pb.write_u32!(0_u32); rp_pb.write_u32!(0_u32)
  push_hcmd_rec!(mut csb, cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, rp_pb.to_array.as_bytes)
  cs_bytes = hcmd_finish(csb)

  mut w_sub = codec.BinWriter.create
  w_sub.write_u32!(0_u32); w_sub.write_u32!(0_u32) # qfi=0, qi=0
  w_sub.write_u64!(0_u64); w_sub.write_u64!(0_u64) # fence=0, fence_epoch=0
  w_sub.write_u32!(0_u32) # wait_semaphores len=0
  w_sub.write_u32!(1_u32); w_sub.write_u64!(sem_h); w_sub.write_u64!(10_u64); w_sub.write_u64!(0x0001_0000_u64)
  w_sub.write_u32!(1_u32); w_sub.write_bytes!(cs_bytes.as_bytes)
  assert_vk_ok("s39", call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_ctx, w_sub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Wait for timeline semaphore value 10!
  mut w_ws10 = codec.BinWriter.create; w_ws10.write_u32!(0_u32); w_ws10.write_u32!(1_u32); w_ws10.write_u64!(sem_h); w_ws10.write_u32!(1_u32); w_ws10.write_u64!(10_u64); w_ws10.write_u64!(5_000_000_000_u64)
  assert_vk_ok("s40", call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_ctx, w_ws10.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Assert real RTX A5000 compute shader output [37, 67, 97, 127] AND FillBuffer 0xCAFEBABE in COHERENT_SHM!
  v0_got = endian.read_le_u32(shm_backing.as_bytes, base_delta + shm_off + 0_u64)
  t.eq!(v0_got, 37_u32)
  t.eq!(endian.read_le_u32(shm_backing.as_bytes, base_delta + shm_off + 4_u64), 67_u32)
  t.eq!(endian.read_le_u32(shm_backing.as_bytes, base_delta + shm_off + 8_u64), 97_u32)
  t.eq!(endian.read_le_u32(shm_backing.as_bytes, base_delta + shm_off + 12_u64), 127_u32)
  t.eq!(endian.read_le_u32(shm_backing.as_bytes, base_delta + shm_off + 64_u64), 0xCAFE_BABE_u32)

  # 8. LIVE RTX A5000 WSI SWAPCHAIN + DYNAMIC RENDERING + EDS3 + PRESENT_SRC_KHR + READBACK PIXEL PROOF!
  sc_h: UInt64 = 0x19020001_00000001_u64
  sc_img0: UInt64 = 0x09020001_00000100_u64
  sc_img1: UInt64 = 0x09020001_00000101_u64
  vram_before_sc = vram.total_allocated
  mut sc_hs = Array[handle.HeliosHandle].new
  sc_hs.push!(handle.HeliosHandle.from_raw(sc_img0))
  sc_hs.push!(handle.HeliosHandle.from_raw(sc_img1))
  sc_req = present.WsiCreateSwapchainReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    old_swapchain: handle.HeliosHandle.null,
    image_handles: take sc_hs,
    width: 64_u32, height: 64_u32, vk_format: 37_i32,
    image_usage: abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT | abi.VK_IMAGE_USAGE_TRANSFER_SRC,
    present_mode_vk: 2_i32, helios_present_mode: present.PresentMode::ReadbackStream,
    view_formats: Array[Int32].new, allow_direct_export: false
  )
  mut w_sc = codec.BinWriter.create; sc_req.encode(mut w_sc)
  r_sc = call_pkt!(mut vm, op.OP_WSI_CREATE_SWAPCHAIN, dev_ctx, w_sc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s41", r_sc)
  mut r_scr = codec.BinReader.from_bytes(r_sc.reply_payload.as_bytes)
  sc_resp = match present.WsiCreateSwapchainResp.decode(mut r_scr) when Ok(v) then v when Err(_) then assert(false); return () end
  t.eq!(sc_resp.image_count, 2_u32)
  assert(!sc_resp.direct_present_capable) # Honest: no HPRS connected!
  assert(vram.total_allocated > vram_before_sc) # CRIT-6: VRAM ledger accounted!
  t.eq!(read_slot(sb_view, sc_resp.timeline_sync_slot), 0_u64)
  t.eq!(read_slot(sb_view, sc_resp.present_id_sync_slot), 0_u64)

  # Create ImageView on swapchain image 0!
  sc_iv0: UInt64 = 0x0A020001_00000100_u64
  mut w_sciv = codec.BinWriter.create
  w_sciv.write_u64!(sc_iv0); w_sciv.write_u32!(0_u32); w_sciv.write_u64!(sc_img0); w_sciv.write_i32!(1_i32); w_sciv.write_i32!(37_i32)
  w_sciv.write_i32!(0_i32); w_sciv.write_i32!(0_i32); w_sciv.write_i32!(0_i32); w_sciv.write_i32!(0_i32)
  w_sciv.write_u32!(1_u32); w_sciv.write_u32!(0_u32); w_sciv.write_u32!(1_u32); w_sciv.write_u32!(0_u32); w_sciv.write_u32!(1_u32)
  w_sciv.write_u32!(0_u32); w_sciv.write_bool!(false); w_sciv.write_u32!(0_u32)
  assert_vk_ok("s42", call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE_VIEW, dev_ctx, w_sciv.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Render solid green triangle onto swapchain image 0 via Dynamic Rendering + transition to PRESENT_SRC_KHR (1000001002)!
  mut gsb = hcmd_new
  # Barrier UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL (2)
  mut b_to_ca = codec.BinWriter.create
  b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(0_u32)
  b_to_ca.write_u32!(1_u32); b_to_ca.write_u32!(0_u32)
  b_to_ca.write_u64!(0x1_u64); b_to_ca.write_u64!(0_u64); b_to_ca.write_u64!(0x400_u64); b_to_ca.write_u64!(0x100_u64)
  b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(2_u32); b_to_ca.write_u32!(0xFFFF_FFFF_u32); b_to_ca.write_u32!(0xFFFF_FFFF_u32)
  b_to_ca.write_u64!(sc_img0); b_to_ca.write_u32!(1_u32); b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(1_u32); b_to_ca.write_u32!(0_u32); b_to_ca.write_u32!(1_u32); b_to_ca.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, b_to_ca.to_array.as_bytes)

  # BeginRendering (64x64, 1 color att = sc_iv0, CLEAR -> STORE)
  mut br_w = codec.BinWriter.create
  br_w.write_u32!(0_u32); br_w.write_u32!(1_u32); br_w.write_u32!(0_u32)
  br_w.write_u8!(0_u8); br_w.write_u8!(0_u8); br_w.write_u16!(0_u16)
  br_w.write_i32!(0_i32); br_w.write_i32!(0_i32); br_w.write_u32!(64_u32); br_w.write_u32!(64_u32)
  br_w.write_u32!(1_u32); br_w.write_u32!(0_u32)
  br_w.write_u64!(sc_iv0); br_w.write_u64!(0_u64); br_w.write_u32!(2_u32); br_w.write_u32!(0_u32)
  br_w.write_u32!(0_u32); br_w.write_u32!(1_u32); br_w.write_u32!(0_u32); br_w.write_u32!(0_u32)
  br_w.write_u32!(0_u32); br_w.write_u32!(0_u32); br_w.write_u32!(0_u32); br_w.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_BEGIN_RENDERING, 0_u16, br_w.to_array.as_bytes)

  # BindGraphicsPipeline + Viewport + Scissor + EDS3 Dynamic State (CRIT-4) + Draw(3, 1, 0, 0) + EndRendering
  mut gp_bp = codec.BinWriter.create; gp_bp.write_u64!(gp_h); gp_bp.write_u32!(0_u32); gp_bp.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_BIND_PIPELINE, 0_u16, gp_bp.to_array.as_bytes)
  mut vp_w = codec.BinWriter.create; vp_w.write_u32!(1_u32); vp_w.write_u32!(0_u32)
  vp_w.write_u32!(0_u32); vp_w.write_u32!(0_u32); vp_w.write_u32!(0x4280_0000_u32); vp_w.write_u32!(0x4280_0000_u32); vp_w.write_u32!(0_u32); vp_w.write_u32!(abi.F32_ONE_BITS)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_SET_VIEWPORT_WITH_COUNT, 0_u16, vp_w.to_array.as_bytes)
  mut sc_w = codec.BinWriter.create; sc_w.write_u32!(1_u32); sc_w.write_u32!(0_u32)
  sc_w.write_i32!(0_i32); sc_w.write_i32!(0_i32); sc_w.write_u32!(64_u32); sc_w.write_u32!(64_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_SET_SCISSOR_WITH_COUNT, 0_u16, sc_w.to_array.as_bytes)
  mut pm_w = codec.BinWriter.create; pm_w.write_u32!(0_u32); pm_w.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, 0x0050_u16, 0_u16, pm_w.to_array.as_bytes)
  mut rs_w = codec.BinWriter.create; rs_w.write_u32!(1_u32); rs_w.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, 0x0051_u16, 0_u16, rs_w.to_array.as_bytes)
  mut cwe_w = codec.BinWriter.create; cwe_w.write_u32!(1_u32); cwe_w.write_u32!(0_u32); cwe_w.write_u32!(1_u32); cwe_w.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, 0x0059_u16, 0_u16, cwe_w.to_array.as_bytes)
  mut dr_w = codec.BinWriter.create; dr_w.write_u32!(3_u32); dr_w.write_u32!(1_u32); dr_w.write_u32!(0_u32); dr_w.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_DRAW, 0_u16, dr_w.to_array.as_bytes)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_END_RENDERING, 0_u16, Array[UInt8].new.as_bytes)

  # Barrier COLOR_ATTACHMENT_OPTIMAL (2) -> PRESENT_SRC_KHR (1000001002 -> sanitized to GENERAL!)
  mut b_to_pres = codec.BinWriter.create
  b_to_pres.write_u32!(0_u32); b_to_pres.write_u32!(0_u32); b_to_pres.write_u32!(0_u32); b_to_pres.write_u32!(0_u32)
  b_to_pres.write_u32!(1_u32); b_to_pres.write_u32!(0_u32)
  b_to_pres.write_u64!(0x400_u64); b_to_pres.write_u64!(0x100_u64); b_to_pres.write_u64!(0x1000_u64); b_to_pres.write_u64!(0x800_u64)
  b_to_pres.write_u32!(2_u32); b_to_pres.write_u32!(1000001002_u32); b_to_pres.write_u32!(0xFFFF_FFFF_u32); b_to_pres.write_u32!(0xFFFF_FFFF_u32)
  b_to_pres.write_u64!(sc_img0); b_to_pres.write_u32!(1_u32); b_to_pres.write_u32!(0_u32); b_to_pres.write_u32!(1_u32); b_to_pres.write_u32!(0_u32); b_to_pres.write_u32!(1_u32); b_to_pres.write_u32!(0_u32)
  push_hcmd_rec!(mut gsb, cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, b_to_pres.to_array.as_bytes)
  gfx_bytes = hcmd_finish(gsb)

  # 8.0 OP_WSI_ACQUIRE_SYNC signals binary acquire semaphore on RTX queue (exact Frame-1 DXVK path!)
  acq_req1 = present.WsiAcquireSyncReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    image_index: 0_u32,
    semaphore_handle: handle.HeliosHandle.from_raw(acq_sem_h),
    fence_handle: handle.HeliosHandle.null,
    fence_epoch: 0_u64
  )
  mut w_acq1 = codec.BinWriter.create; acq_req1.encode(mut w_acq1)
  assert_vk_ok("s42b", call_pkt!(mut vm, op.OP_WSI_ACQUIRE_SYNC, dev_ctx, w_acq1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Submit waiting on acq_sem_h, signaling guest fence_h (epoch=1, sync_slot=10) AND timeline sem_h (val=11, sync_slot=11)!
  mut w_gsub = codec.BinWriter.create
  w_gsub.write_u32!(0_u32); w_gsub.write_u32!(0_u32) # qfi=0, qi=0
  w_gsub.write_u64!(fence_h); w_gsub.write_u64!(1_u64) # fence=fence_h, fence_epoch=1
  w_gsub.write_u32!(1_u32); w_gsub.write_u64!(acq_sem_h); w_gsub.write_u64!(0_u64); w_gsub.write_u64!(0x0000_0400_u64)
  w_gsub.write_u32!(1_u32); w_gsub.write_u64!(sem_h); w_gsub.write_u64!(11_u64); w_gsub.write_u64!(0x0001_0000_u64)
  w_gsub.write_u32!(1_u32); w_gsub.write_bytes!(gfx_bytes.as_bytes)
  assert_vk_ok("s43", call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_ctx, w_gsub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Poll HostStatusBlock.sync_slots WITHOUT OP_VK_WAIT_FOR_FENCES — proves lock-free guest polling unblocks!
  mut spins: UInt64 = 0_u64
  while spins < 5000_u64
    vm.poll_pending_sync_slots!(Some(sb_view))
    if read_slot(sb_view, 10_u16) == 1_u64 && read_slot(sb_view, 11_u16) == 11_u64
      break
    end
    spins += 1_u64
  end
  t.eq!(read_slot(sb_view, 10_u16), 1_u64)
  t.eq!(read_slot(sb_view, 11_u16), 11_u64)

  # ResetFences (DXVK ResetFencesReq vec format: u32 count=1 + u64 fence_h) resets VkFence while keeping monotonic sync_slot==1!
  mut w_rf = codec.BinWriter.create; w_rf.write_u32!(1_u32); w_rf.write_u64!(fence_h)
  assert_vk_ok("s44a", call_pkt!(mut vm, op.OP_VK_RESET_FENCES, dev_ctx, w_rf.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_gfs = codec.BinWriter.create; w_gfs.write_u64!(fence_h)
  r_gfs = call_pkt!(mut vm, op.OP_VK_GET_FENCE_STATUS, dev_ctx, w_gfs.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_gfs.reply_payload.as_bytes, 0_u64), 1_i32) # VK_NOT_READY
  t.eq!(read_slot(sb_view, 10_u16), 1_u64)

  # OP_WSI_ACQUIRE_SYNC with fence_handle advances HostStatusBlock.sync_slots[10] to epoch 2!
  acq_req2 = present.WsiAcquireSyncReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    image_index: 1_u32,
    semaphore_handle: handle.HeliosHandle.null,
    fence_handle: handle.HeliosHandle.from_raw(fence_h),
    fence_epoch: 2_u64
  )
  mut w_acq2 = codec.BinWriter.create; acq_req2.encode(mut w_acq2)
  assert_vk_ok("s44b", call_pkt!(mut vm, op.OP_WSI_ACQUIRE_SYNC, dev_ctx, w_acq2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(read_slot(sb_view, 10_u16), 2_u64)

  # 8a. WsiPresent (ReadbackStream) -> verify real rendered solid green pixels (0, 255, 0, 255)!
  pr_req = present.WsiPresentReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    image_index: 0_u32, wait_semaphores: Array[handle.HeliosHandle].new,
    present_id: 1_u64, mode: present.PresentMode::ReadbackStream,
    readback_buffer_handle: handle.HeliosHandle.null, flags: 0_u32
  )
  mut w_pr = codec.BinWriter.create; pr_req.encode(mut w_pr)
  r_pr = call_pkt!(mut vm, op.OP_WSI_PRESENT, dev_ctx, w_pr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s45", r_pr)
  mut r_prr = codec.BinReader.from_bytes(r_pr.reply_payload.as_bytes)
  _ = r_prr.read_i32!
  pr_w = match r_prr.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  pr_h = match r_prr.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  _ = r_prr.read_u32!
  pr_px = match r_prr.read_bytes_capped!(1_048_576_u64) when Ok(b) then b when Err(_) then assert(false); return () end
  t.eq!(pr_w, 64_u32); t.eq!(pr_h, 64_u32)
  t.eq!(pr_px.size, 64_u64 * 64_u64 * 4_u64)
  # Center pixel (32, 32): RGBA == (0, 255, 0, 255)!
  mid = (32_u64 * 64_u64 + 32_u64) * 4_u64
  t.eq!(pr_px[mid + 0_u64], 0_u8)
  t.eq!(pr_px[mid + 1_u64], 255_u8)
  t.eq!(pr_px[mid + 2_u64], 0_u8)
  t.eq!(pr_px[mid + 3_u64], 255_u8)
  # Present #1 advances timeline_sync_slot by 2*k -> 2, present_id_sync_slot -> 1
  t.eq!(read_slot(sb_view, sc_resp.timeline_sync_slot), 2_u64)
  t.eq!(read_slot(sb_view, sc_resp.present_id_sync_slot), 1_u64)

  # 8b. WsiPresent #2 (ReadbackShm into COHERENT_SHM rb_buf_h!) -> timeline_sync_slot == 4, present_id == 2 + green pixel in SHM!
  pr_shm = present.WsiPresentReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    image_index: 0_u32, wait_semaphores: Array[handle.HeliosHandle].new,
    present_id: 2_u64, mode: present.PresentMode::ReadbackShm,
    readback_buffer_handle: handle.HeliosHandle.from_raw(rb_buf_h), flags: 0_u32
  )
  mut w_prs = codec.BinWriter.create; pr_shm.encode(mut w_prs)
  r_prs = call_pkt!(mut vm, op.OP_WSI_PRESENT, dev_ctx, w_prs.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  assert_vk_ok("s46", r_prs)
  mut r_prsr = codec.BinReader.from_bytes(r_prs.reply_payload.as_bytes)
  _ = r_prsr.read_i32!; _ = r_prsr.read_u32!; _ = r_prsr.read_u32!; _ = r_prsr.read_u32!
  _ = r_prsr.read_bytes_capped!(1_048_576_u64); _ = r_prsr.read_u8!; _ = r_prsr.read_u32!; _ = r_prsr.read_u32!
  prs_shm_len = match r_prsr.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  t.eq!(prs_shm_len, 64_u32 * 64_u32 * 4_u32)
  shm_px_off = base_delta + shm_off + 16384_u64 + mid
  t.eq!(shm_backing[shm_px_off + 0_u64], 0_u8)
  t.eq!(shm_backing[shm_px_off + 1_u64], 255_u8)
  t.eq!(shm_backing[shm_px_off + 2_u64], 0_u8)
  t.eq!(shm_backing[shm_px_off + 3_u64], 255_u8)
  t.eq!(read_slot(sb_view, sc_resp.timeline_sync_slot), 4_u64)
  t.eq!(read_slot(sb_view, sc_resp.present_id_sync_slot), 2_u64)

  # 8c. WsiPresent #3 (ReadbackShm, present_id=7) -> proves 3 consecutive presents advance timeline_sync_slot to 2, 4, 6 AND overwrite SHM!
  shm_backing[shm_px_off + 1_u64] = 0_u8
  pr_shm3 = present.WsiPresentReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    image_index: 0_u32, wait_semaphores: Array[handle.HeliosHandle].new,
    present_id: 7_u64, mode: present.PresentMode::ReadbackShm,
    readback_buffer_handle: handle.HeliosHandle.from_raw(rb_buf_h), flags: 0_u32
  )
  mut w_prs3 = codec.BinWriter.create; pr_shm3.encode(mut w_prs3)
  assert_vk_ok("s46b", call_pkt!(mut vm, op.OP_WSI_PRESENT, dev_ctx, w_prs3.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(shm_backing[shm_px_off + 1_u64], 255_u8)

  # 9. Verify 3rd present sync_slots (timeline == 6, present_id == 7), WsiWaitForPresent, destroy + full context teardown -> assert vram == 0!
  t.eq!(read_slot(sb_view, sc_resp.timeline_sync_slot), 6_u64)
  t.eq!(read_slot(sb_view, sc_resp.present_id_sync_slot), 7_u64)
  wfp_ok = present.WsiWaitForPresentReq.new(swapchain_handle: handle.HeliosHandle.from_raw(sc_h), present_id: 7_u64, timeout_ns: 1_000_000_u64)
  mut w_wfp1 = codec.BinWriter.create; wfp_ok.encode(mut w_wfp1)
  assert_vk_ok("s47", call_pkt!(mut vm, op.OP_WSI_WAIT_FOR_PRESENT, dev_ctx, w_wfp1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  wfp_to = present.WsiWaitForPresentReq.new(swapchain_handle: handle.HeliosHandle.from_raw(sc_h), present_id: 99_u64, timeout_ns: 1_000_000_u64)
  mut w_wfp2 = codec.BinWriter.create; wfp_to.encode(mut w_wfp2)
  r_wfp2 = call_pkt!(mut vm, op.OP_WSI_WAIT_FOR_PRESENT, dev_ctx, w_wfp2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_wfp2.reply_payload.as_bytes, 0_u64), 2_i32) # VK_TIMEOUT
  assert_vk_ok("s49", call_pkt!(mut vm, op.OP_WSI_SET_CURSOR, dev_ctx, Array[UInt8].new.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_dsc = codec.BinWriter.create; w_dsc.write_u64!(sc_h)
  assert_vk_ok("s50", call_pkt!(mut vm, op.OP_WSI_DESTROY_SWAPCHAIN, dev_ctx, w_dsc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  t.eq!(vram.total_allocated, vram_before_sc)

  # Exercise explicit fence/semaphore/descriptor destroys before full context teardown
  mut w_dfn = codec.BinWriter.create; w_dfn.write_u64!(fence_h)
  assert_vk_ok("s50b", call_pkt!(mut vm, op.OP_VK_DESTROY_FENCE, dev_ctx, w_dfn.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_dsm = codec.BinWriter.create; w_dsm.write_u64!(acq_sem_h)
  assert_vk_ok("s50c", call_pkt!(mut vm, op.OP_VK_DESTROY_SEMAPHORE, dev_ctx, w_dsm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_fds = codec.BinWriter.create; w_fds.write_u64!(dp_h); w_fds.write_u32!(1_u32); w_fds.write_u64!(ds_h)
  assert_vk_ok("s51", call_pkt!(mut vm, op.OP_VK_FREE_DESC_SETS, dev_ctx, w_fds.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_rdp = codec.BinWriter.create; w_rdp.write_u64!(dp_h); w_rdp.write_u32!(0_u32)
  assert_vk_ok("s52", call_pkt!(mut vm, op.OP_VK_RESET_DESC_POOL, dev_ctx, w_rdp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  # Regression (#822): destroy pipeline + image_view then replay HCMD referencing destroyed handles (0 UAF, 0 NVIDIA fault!)
  mut w_dgp = codec.BinWriter.create; w_dgp.write_u64!(gp_h)
  assert_vk_ok("s53a", call_pkt!(mut vm, op.OP_VK_DESTROY_PIPELINE, dev_ctx, w_dgp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut w_div = codec.BinWriter.create; w_div.write_u64!(sc_iv0)
  assert_vk_ok("s53b", call_pkt!(mut vm, op.OP_VK_DESTROY_IMAGE_VIEW, dev_ctx, w_div.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))
  mut uaf_hcmd = hcmd_new
  mut br_stale = codec.BinWriter.create
  br_stale.write_u32!(0_u32); br_stale.write_u32!(1_u32); br_stale.write_u32!(0_u32); br_stale.write_u8!(0_u8); br_stale.write_u8!(0_u8); br_stale.write_u16!(0_u16)
  br_stale.write_i32!(0_i32); br_stale.write_i32!(0_i32); br_stale.write_u32!(64_u32); br_stale.write_u32!(64_u32)
  br_stale.write_u32!(1_u32)
  br_stale.write_u64!(sc_iv0); br_stale.write_u64!(0_u64); br_stale.write_u32!(2_u32); br_stale.write_u32!(0_u32); br_stale.write_u32!(0_u32); br_stale.write_u32!(1_u32); br_stale.write_u32!(0_u32); br_stale.write_u32!(0_u32)
  br_stale.write_u32!(0_u32); br_stale.write_u32!(0_u32); br_stale.write_u32!(0_u32); br_stale.write_u32!(0_u32)
  push_hcmd_rec!(mut uaf_hcmd, cmd_stream.CMD_OP_BEGIN_RENDERING, 0_u16, br_stale.to_array.as_bytes)
  mut bp_stale = codec.BinWriter.create; bp_stale.write_u64!(gp_h); bp_stale.write_u32!(0_u32); bp_stale.write_u32!(0_u32)
  push_hcmd_rec!(mut uaf_hcmd, cmd_stream.CMD_OP_BIND_PIPELINE, 0_u16, bp_stale.to_array.as_bytes)
  mut dr_stale = codec.BinWriter.create; dr_stale.write_u32!(3_u32); dr_stale.write_u32!(1_u32); dr_stale.write_u32!(0_u32); dr_stale.write_u32!(0_u32)
  push_hcmd_rec!(mut uaf_hcmd, cmd_stream.CMD_OP_DRAW, 0_u16, dr_stale.to_array.as_bytes)
  push_hcmd_rec!(mut uaf_hcmd, cmd_stream.CMD_OP_END_RENDERING, 0_u16, Array[UInt8].new.as_bytes)
  uaf_bytes = hcmd_finish(uaf_hcmd)
  mut w_uaf_sub = codec.BinWriter.create
  w_uaf_sub.write_u32!(0_u32); w_uaf_sub.write_u32!(0_u32); w_uaf_sub.write_u64!(0_u64); w_uaf_sub.write_u64!(0_u64)
  w_uaf_sub.write_u32!(0_u32); w_uaf_sub.write_u32!(0_u32); w_uaf_sub.write_u32!(1_u32); w_uaf_sub.write_bytes!(uaf_bytes.as_bytes)
  assert_vk_ok("s53c", call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_ctx, w_uaf_sub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas))

  _ = call_pkt!(mut vm, op.OP_VK_DESTROY_DEVICE, dev_ctx, Array[UInt8].new.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  _ = call_pkt!(mut vm, op.OP_CTRL_DESTROY_CONTEXT, inst_ctx, Array[UInt8].new.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(vram.total_allocated, 0_u64)
  vm.teardown!(mut vram, None)
  t.eq!(vram.total_allocated, 0_u64)
end

def main
  test_dxvk_cursor_and_layout_sanitizer
  test_live_dxvk_wire_compute_graphics_wsi_end_to_end
  puts "vk_dxvk_wire_live_test: ALL PASS"
end
