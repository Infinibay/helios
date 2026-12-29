# Helios Host Live GPU Tests — Pure-Demantoid Headless Vulkan 1.3 Execution Engine
#
# Executes genuine Vulkan 1.3 workloads on the host physical GPU (NVIDIA RTX A5000 / multi-vendor):
# 1. All 7 verified Vulkan contract functions & `VkReplayTable` handle translation
# 2. Mandatory zero-init of non-SHM `HOST_VISIBLE` allocations (`memory_requires_zero_init?`)
# 3. Live GPU Compute Shader Dispatch (`vals[i] = vals[i] * 3u + 7u` via HCMD + `vkQueueSubmit`)
#    asserting exact GPU-computed output integers for all 64 invocations!
# 4. Live GPU Buffer Fill + Buffer Copy via HCMD
# 5. Live GPU Render Pass Clear + `VkImage` Clear + real WSI `readback_image_rgba!`
#    asserting exact GPU-rendered RGBA pixel bytes!
# 6. Full fence/semaphore/sampler/renderpass/framebuffer/pipeline lifecycle + deterministic destroy!

module HeliosHostVkExecLiveTest

import std.test as t
import std.core.endian as endian
import std.os.sys as os_sys
import std.os.ffi as ffi
import gpu_backend as gpu
import cache as cache
import present_ipc as pipc
import vram_ledger as ledger
import scheduler as sched
import session as sess
import vk_exec as vke
import helios_proto.opcodes as op
import helios_proto.auth as auth
import helios_proto.present as present
import helios_proto.codec as codec
import helios_proto.handle as handle
import helios_proto.cmd_stream as cmd_stream

# `spirv-val`-verified SPIR-V 1.0 compute shader:
#   layout(local_size_x = 1) in;
#   layout(std430, binding = 0) buffer Data { uint vals[]; };
#   void main() { uint i = gl_GlobalInvocationID.x; vals[i] = vals[i] * 3u + 7u; }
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

# `spirv-val`-verified vertex shader: fullscreen triangle covering [-1,1]^2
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

# `spirv-val`-verified fragment shader: solid green RGBA=(0, 255, 0, 255)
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

def test_vk_contracts_and_replay_table
  assert(vke.vk_buffer_copy_in_bounds?(0_u64, 0_u64, 256_u64, 512_u64, 512_u64))
  assert(!vke.vk_buffer_copy_in_bounds?(0_u64, 0_u64, 0_u64, 512_u64, 512_u64))
  assert(!vke.vk_buffer_copy_in_bounds?(300_u64, 0_u64, 256_u64, 512_u64, 512_u64))
  assert(vke.vk_image_extent_valid?(64_u32, 64_u32, 1_u32))
  assert(!vke.vk_image_extent_valid?(0_u32, 64_u32, 1_u32))
  assert(vke.vk_dispatch_groups_valid?(64_u32, 1_u32, 1_u32))
  assert(!vke.vk_dispatch_groups_valid?(0_u32, 1_u32, 1_u32))
  assert(vke.vk_memory_type_matches?(1_u32, 0_u32, 7_u32, 6_u32))
  assert(!vke.vk_memory_type_matches?(1_u32, 32_u32, 7_u32, 6_u32))
  t.eq!(vke.vk_readback_buffer_bytes(64_u32, 64_u32, 4_u32), 16384_u64)
  assert(vke.vk_host_ptr_aligned?(4096_u64, 4096_u64))
  assert(!vke.vk_host_ptr_aligned?(4097_u64, 4096_u64))
  t.eq!(vke.vk_stage_mask_nonzero(0_u32), vke.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
  t.eq!(vke.vk_stage_mask_nonzero(vke.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT), vke.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
  mut m_props: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
  m_props[0] = vke.VK_MEM_PROP_DEVICE_LOCAL
  m_props[1] = vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT
  match vke.vk_select_memory_type(0x3_u32, m_props, 2_u64, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT)
    when Some(idx) then t.eq!(idx, 1_u64)
    when None      then assert(false)
  end
  assert(vke.vk_select_memory_type(0x1_u32, m_props, 2_u64, vke.VK_MEM_PROP_HOST_VISIBLE).none?)
  t.eq!(vke.vk_readback_rows_bytes(64_u32, 256_u64), 16384_u64)
  t.eq!(vke.vk_driver_id_for_vendor(0x10DE_u32), 4_i32) # NVIDIA
  t.eq!(vke.vk_driver_id_for_vendor(0x1002_u32), 3_i32) # AMD RADV
  t.eq!(vke.vk_driver_id_for_vendor(0x8086_u32), 6_i32) # Intel Mesa
  t.eq!(vke.vk_driver_id_for_vendor(0x1234_u32), 0_i32) # Unknown

  e = vke.VkHandleMapEntry.new(guest_handle: 10_u64, host_handle: 20_u64)
  ec = e.clone
  t.eq!(ec.guest_handle, 10_u64)
  t.eq!(ec.host_handle, 20_u64)

  empty_dev = vke.VkExecDevice.empty
  assert(!empty_dev.alive?)
end

def test_live_gpu_compute_shader_and_wsi_readback
  mut dev = match vke.VkExecDevice.open(None, false)
    when Ok(d)   then d
    when Err(rc)
      puts "VkExecDevice.open failed: #{rc}"
      assert(false)
      return ()
  end
  assert(dev.alive?)
  coh_idx = dev.coherent_shm_memory_type_index
  assert(coh_idx < 32_u32)
  puts "live VkExecDevice opened: #{dev.device_name} (ts=#{dev.supports_timestamps?}, ext_host=#{dev.supports_external_memory_host?}, coh_mt=#{coh_idx}, fault=#{dev.supports_device_fault?})"

  # --------------------------------------------------------------------------
  # 1. Live GPU Compute Shader Dispatch: vals[i] = vals[i] * 3u + 7u (64 elems)
  # --------------------------------------------------------------------------
  buf_bytes: UInt64 = 256_u64
  buf_usage = vke.VK_BUFFER_USAGE_STORAGE_BUFFER | vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST
  ssbo = match dev.create_buffer!(buf_bytes, buf_usage, 0_u32)
    when Ok(b)  then b
    when Err(_) then assert(false); 0_u64
  end
  reqs = dev.get_buffer_mem_reqs(ssbo)
  assert(reqs.size >= buf_bytes)
  assert(dev.find_memory_type_index(reqs.memory_type_bits, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT).some?)

  ssbo_mem = match dev.allocate_memory!(reqs.size, reqs.memory_type_bits, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.bind_buffer_memory!(ssbo, ssbo_mem, 0_u64), vke.VK_SUCCESS)

  # Verify mandatory zero-init of non-SHM HOST_VISIBLE allocation
  zero_check = match dev.read_memory_range!(ssbo_mem, 0_u64, buf_bytes)
    when Ok(b)  then b
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(zero_check.size, buf_bytes)
  t.eq!(zero_check[0], 0_u8)
  t.eq!(zero_check[255], 0_u8)

  # Write input integers [0, 1, 2, ..., 63]
  mut in_w = codec.BinWriter.create
  mut i: UInt32 = 0_u32
  while i < 64_u32
    in_w.write_u32!(i)
    i += 1_u32
  end
  t.eq!(dev.write_memory_range!(ssbo_mem, 0_u64, in_w.as_bytes), vke.VK_SUCCESS)

  # Validate SPIR-V via SpirvCas & create VkShaderModule + Compute Pipeline
  spv = build_compute_spirv
  mut cas = cache.SpirvCas.create(1048576_u64)
  z_hash: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  assert(cas.insert_and_validate!(z_hash, spv.as_bytes).ok?)

  shmod = match dev.create_shader_module!(spv.as_bytes)
    when Ok(s)  then s
    when Err(_) then assert(false); 0_u64
  end
  mut bindings = Array[vke.VkDescLayoutBinding].new
  bindings.push!(vke.VkDescLayoutBinding.new(
    binding: 0_u32,
    descriptor_type: vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    descriptor_count: 1_u32,
    stage_flags: vke.VK_SHADER_STAGE_COMPUTE_BIT
  ))
  dsl = match dev.create_descriptor_set_layout!(bindings)
    when Ok(l)  then l
    when Err(_) then assert(false); 0_u64
  end
  dpool = match dev.create_descriptor_pool!(4_u32, vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4_u32)
    when Ok(p)  then p
    when Err(_) then assert(false); 0_u64
  end
  dset = match dev.allocate_descriptor_set!(dpool, dsl)
    when Ok(ds) then ds
    when Err(_) then assert(false); 0_u64
  end
  dev.update_descriptor_set_buffer!(dset, 0_u32, vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssbo, 0_u64, buf_bytes)

  mut dsls = Array[UInt64].new
  dsls.push!(dsl)
  playout = match dev.create_pipeline_layout!(dsls, 0_u32, 0_u32)
    when Ok(pl) then pl
    when Err(_) then assert(false); 0_u64
  end
  pipe = match dev.create_compute_pipeline!(shmod, "main", playout)
    when Ok(p)  then p
    when Err(_) then assert(false); 0_u64
  end

  # Build HCMD stream with synthetic guest handles -> translated via VkReplayTable
  g_pipe: UInt64 = 1001_u64
  g_playout: UInt64 = 1002_u64
  g_dset: UInt64 = 1003_u64
  mut table = vke.VkReplayTable.create
  table.add_pipeline!(g_pipe, pipe)
  table.add_pipeline_layout!(g_playout, playout)
  table.add_desc_set!(g_dset, dset)

  mut cw = cmd_stream.CmdStreamWriter.create(0_u16)
  cw.push_bind_pipeline!(0_u16, cmd_stream.CmdBindPipelineArgs.new(
    bind_point: vke.VK_PIPELINE_BIND_POINT_COMPUTE,
    pipeline: handle.HeliosHandle.from_raw(g_pipe)
  ))
  # CMD_OP_BIND_DESCRIPTOR_SETS: u32 bp, u32 first_set, u64 layout_h, u32 set_cnt, u32 pad, u64 set0
  mut bds = codec.BinWriter.create
  bds.write_u32!(vke.VK_PIPELINE_BIND_POINT_COMPUTE)
  bds.write_u32!(0_u32)
  bds.write_u64!(g_playout)
  bds.write_u32!(1_u32)
  bds.write_u32!(0_u32)
  bds.write_u64!(g_dset)
  cw.push_raw_record!(cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, bds.as_bytes)

  cw.push_dispatch!(0_u16, cmd_stream.CmdDispatchArgs.new(group_count_x: 64_u32, group_count_y: 1_u32, group_count_z: 1_u32))

  # Global memory barrier: COMPUTE_SHADER/SHADER_WRITE -> HOST/HOST_READ
  mut bar = codec.BinWriter.create
  bar.write_u32!(vke.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
  bar.write_u32!(vke.VK_PIPELINE_STAGE_HOST_BIT)
  bar.write_u32!(vke.VK_ACCESS_SHADER_WRITE_BIT)
  bar.write_u32!(vke.VK_ACCESS_MEMORY_READ_BIT)
  cw.push_raw_record!(cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, bar.as_bytes)

  hcmd_bytes = cw.finish!
  stats = dev.replay_hcmd_and_submit!(hcmd_bytes, table)
  t.eq!(stats.vk_result, vke.VK_SUCCESS)
  t.eq!(stats.records_replayed, 4_u64)
  t.eq!(stats.dispatches_executed, 1_u64)

  # Read back and verify EVERY SINGLE GPU-computed value: vals[k] == k * 3 + 7!
  out_bytes = match dev.read_memory_range!(ssbo_mem, 0_u64, buf_bytes)
    when Ok(b)  then b
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(out_bytes.size, buf_bytes)
  mut k: UInt32 = 0_u32
  while k < 64_u32
    got = endian.read_le_u32(out_bytes.as_bytes, k.to_u64 * 4_u64)
    exp = k * 3_u32 + 7_u32
    t.eq!(got, exp)
    k += 1_u32
  end
  puts "live RTX GPU compute shader verified: 64/64 elements exact (vals[0]=7, vals[63]=196)"

  # --------------------------------------------------------------------------
  # 2. Live GPU Buffer Fill + Copy via HCMD
  # --------------------------------------------------------------------------
  dst_buf = match dev.create_buffer!(64_u64, vke.VK_BUFFER_USAGE_TRANSFER_DST | vke.VK_BUFFER_USAGE_TRANSFER_SRC, 0_u32)
    when Ok(b)  then b
    when Err(_) then assert(false); 0_u64
  end
  d_reqs = dev.get_buffer_mem_reqs(dst_buf)
  dst_mem = match dev.allocate_memory!(d_reqs.size, d_reqs.memory_type_bits, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.bind_buffer_memory!(dst_buf, dst_mem, 0_u64), vke.VK_SUCCESS)

  mut btable = vke.VkReplayTable.create
  btable.add_buffer!(2001_u64, ssbo)
  btable.add_buffer!(2002_u64, dst_buf)
  mut bw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut fill_p = codec.BinWriter.create
  fill_p.write_u64!(2002_u64); fill_p.write_u64!(0_u64); fill_p.write_u64!(64_u64); fill_p.write_u32!(0xCAFE_BABE_u32); fill_p.write_u32!(0_u32)
  bw.push_raw_record!(cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, fill_p.as_bytes)
  mut copy_p = codec.BinWriter.create
  copy_p.write_u64!(2001_u64); copy_p.write_u64!(2002_u64); copy_p.write_u64!(0_u64); copy_p.write_u64!(0_u64); copy_p.write_u64!(16_u64)
  bw.push_raw_record!(cmd_stream.CMD_OP_COPY_BUFFER2, 0_u16, copy_p.as_bytes)
  b_stats = dev.replay_hcmd_and_submit!(bw.finish!, btable)
  t.eq!(b_stats.vk_result, vke.VK_SUCCESS)
  t.eq!(b_stats.clears_executed, 1_u64)
  t.eq!(b_stats.copies_executed, 1_u64)
  copied = match dev.read_memory_range!(dst_mem, 0_u64, 32_u64)
    when Ok(b)  then b
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(endian.read_le_u32(copied.as_bytes, 0_u64), 7_u32)
  t.eq!(endian.read_le_u32(copied.as_bytes, 4_u64), 10_u32)
  t.eq!(endian.read_le_u32(copied.as_bytes, 16_u64), 0xCAFE_BABE_u32)

  # --------------------------------------------------------------------------
  # 3. Live GPU Render Pass Clear + WSI `readback_image_rgba!` (64x64 RGBA8)
  # --------------------------------------------------------------------------
  img_w: UInt32 = 64_u32
  img_h: UInt32 = 64_u32
  vk_fmt = pipc.VK_FORMAT_R8G8B8A8_UNORM.to_u32
  img_usage = vke.VK_IMAGE_USAGE_COLOR_ATTACHMENT | vke.VK_IMAGE_USAGE_TRANSFER_SRC | vke.VK_IMAGE_USAGE_TRANSFER_DST
  img = match dev.create_image_2d!(img_w, img_h, vk_fmt, img_usage, vke.VK_IMAGE_TILING_OPTIMAL)
    when Ok(im) then im
    when Err(_) then assert(false); 0_u64
  end
  ireqs = dev.get_image_mem_reqs(img)
  assert(ireqs.size >= 16384_u64)
  imem = match dev.allocate_memory!(ireqs.size, ireqs.memory_type_bits, vke.VK_MEM_PROP_DEVICE_LOCAL, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.bind_image_memory!(img, imem, 0_u64), vke.VK_SUCCESS)
  iview = match dev.create_image_view_2d!(img, vk_fmt, vke.VK_IMAGE_ASPECT_COLOR_BIT)
    when Ok(v)  then v
    when Err(_) then assert(false); 0_u64
  end
  samp = match dev.create_sampler_basic!(0_u32, 0_u32, 0_u32)
    when Ok(s)  then s
    when Err(_) then assert(false); 0_u64
  end
  rpass = match dev.create_color_render_pass!(vk_fmt, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    when Ok(rp) then rp
    when Err(_) then assert(false); 0_u64
  end
  fb = match dev.create_framebuffer!(rpass, iview, img_w, img_h)
    when Ok(f)  then f
    when Err(_) then assert(false); 0_u64
  end

  # Begin + End RenderPass clears 64x64 RGBA8 image to (1.0, 0.5, 0.25, 1.0)
  mut rtable = vke.VkReplayTable.create
  rtable.add_render_pass!(3001_u64, rpass)
  rtable.add_framebuffer!(3002_u64, fb)
  rtable.add_image!(3003_u64, img)

  mut rpw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut brp = codec.BinWriter.create
  brp.write_u64!(3001_u64); brp.write_u64!(3002_u64)
  brp.write_u32!(img_w); brp.write_u32!(img_h)
  brp.write_u32!(0x3F80_0000_u32) # r = 1.0
  brp.write_u32!(0x3F00_0000_u32) # g = 0.5
  brp.write_u32!(0x3E80_0000_u32) # b = 0.25
  brp.write_u32!(0x3F80_0000_u32) # a = 1.0
  rpw.push_raw_record!(cmd_stream.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, brp.as_bytes)
  rpw.push_raw_record!(cmd_stream.CMD_OP_END_RENDER_PASS2, 0_u16, "".as_bytes)
  rp_stats = dev.replay_hcmd_and_submit!(rpw.finish!, rtable)
  t.eq!(rp_stats.vk_result, vke.VK_SUCCESS)

  rgba = match dev.readback_image_rgba!(img, img_w, img_h, 4_u32, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    when Ok(px) then px
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(rgba.size, 16384_u64)
  t.eq!(rgba[0], 255_u8)
  assert(rgba[1] >= 127_u8 && rgba[1] <= 128_u8)
  assert(rgba[2] >= 63_u8 && rgba[2] <= 64_u8)
  t.eq!(rgba[3], 255_u8)
  # Check last pixel too
  t.eq!(rgba[16380], 255_u8)
  t.eq!(rgba[16383], 255_u8)
  puts "live RTX GPU render pass + WSI readback verified: 64x64 RGBA=(#{rgba[0]},#{rgba[1]},#{rgba[2]},#{rgba[3]})"

  # --------------------------------------------------------------------------
  # 4. Live Graphics Pipeline Draw (Green Triangle) + Timestamp Query + Dynamic Extensions
  # --------------------------------------------------------------------------
  vs_mod = match dev.create_shader_module!(build_vert_spirv.as_bytes)
    when Ok(s)  then s
    when Err(_) then assert(false); 0_u64
  end
  fs_mod = match dev.create_shader_module!(build_frag_spirv.as_bytes)
    when Ok(s)  then s
    when Err(_) then assert(false); 0_u64
  end
  g_playout = match dev.create_pipeline_layout!(Array[UInt64].new, 0_u32, 0_u32)
    when Ok(pl) then pl
    when Err(_) then assert(false); 0_u64
  end
  g_pipe = match dev.create_graphics_pipeline!(vs_mod, fs_mod, "main", g_playout, rpass)
    when Ok(p)  then p
    when Err(_) then assert(false); 0_u64
  end

  # Timestamp Query Pool (gated strictly on GRAPHICS|COMPUTE per helios-ops)
  qp = match dev.create_timestamp_query_pool!(2_u32)
    when Ok(q)  then q
    when Err(_) then assert(false); 0_u64
  end

  mut gtable = vke.VkReplayTable.create
  gtable.add_render_pass!(4001_u64, rpass)
  gtable.add_framebuffer!(4002_u64, fb)
  gtable.add_pipeline!(4003_u64, g_pipe)
  gtable.add_query_pool!(4004_u64, qp)

  mut gw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut rq_p = codec.BinWriter.create
  rq_p.write_u64!(4004_u64); rq_p.write_u32!(0_u32); rq_p.write_u32!(2_u32)
  gw.push_raw_record!(cmd_stream.CMD_OP_RESET_QUERY_POOL, 0_u16, rq_p.as_bytes)
  mut wt0 = codec.BinWriter.create
  wt0.write_u64!(4004_u64); wt0.write_u32!(vke.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); wt0.write_u32!(0_u32)
  gw.push_raw_record!(cmd_stream.CMD_OP_WRITE_TIMESTAMP2, 0_u16, wt0.as_bytes)

  # Begin render pass clearing to red (1,0,0,1), then draw fullscreen GREEN triangle (0,1,0,1)!
  mut brp2 = codec.BinWriter.create
  brp2.write_u64!(4001_u64); brp2.write_u64!(4002_u64)
  brp2.write_u32!(img_w); brp2.write_u32!(img_h)
  brp2.write_u32!(0x3F80_0000_u32); brp2.write_u32!(0_u32); brp2.write_u32!(0_u32); brp2.write_u32!(0x3F80_0000_u32)
  gw.push_raw_record!(cmd_stream.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, brp2.as_bytes)

  mut vp_p = codec.BinWriter.create
  vp_p.write_u32!(1_u32); vp_p.write_u32!(0_u32)
  vp_p.write_u32!(0_u32); vp_p.write_u32!(0_u32)         # x=0, y=0
  vp_p.write_u32!(0x4280_0000_u32); vp_p.write_u32!(0x4280_0000_u32) # w=64.0, h=64.0
  vp_p.write_u32!(0_u32); vp_p.write_u32!(0x3F80_0000_u32) # minDepth=0, maxDepth=1
  gw.push_raw_record!(cmd_stream.CMD_OP_SET_VIEWPORT_WITH_COUNT, 0_u16, vp_p.as_bytes)

  mut sc_p = codec.BinWriter.create
  sc_p.write_u32!(1_u32); sc_p.write_u32!(0_u32)
  sc_p.write_i32!(0_i32); sc_p.write_i32!(0_i32); sc_p.write_u32!(img_w); sc_p.write_u32!(img_h)
  gw.push_raw_record!(cmd_stream.CMD_OP_SET_SCISSOR_WITH_COUNT, 0_u16, sc_p.as_bytes)

  gw.push_bind_pipeline!(0_u16, cmd_stream.CmdBindPipelineArgs.new(
    bind_point: vke.VK_PIPELINE_BIND_POINT_GRAPHICS,
    pipeline: handle.HeliosHandle.from_raw(4003_u64)
  ))
  gw.push_draw!(0_u16, cmd_stream.CmdDrawArgs.new(vertex_count: 3_u32, instance_count: 1_u32, first_vertex: 0_u32, first_instance: 0_u32))
  gw.push_raw_record!(cmd_stream.CMD_OP_END_RENDER_PASS2, 0_u16, "".as_bytes)

  mut wt1 = codec.BinWriter.create
  wt1.write_u64!(4004_u64); wt1.write_u32!(vke.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); wt1.write_u32!(1_u32)
  gw.push_raw_record!(cmd_stream.CMD_OP_WRITE_TIMESTAMP2, 0_u16, wt1.as_bytes)

  g_stats = dev.replay_hcmd_and_submit!(gw.finish!, gtable)
  t.eq!(g_stats.vk_result, vke.VK_SUCCESS)
  t.eq!(g_stats.draws_executed, 1_u64)

  ts0 = match dev.read_timestamp_u64!(qp, 0_u32) when Ok(v) then v when Err(_) then 0_u64 end
  ts1 = match dev.read_timestamp_u64!(qp, 1_u32) when Ok(v) then v when Err(_) then 0_u64 end
  assert(ts1 >= ts0)

  green_px = match dev.readback_image_rgba!(img, img_w, img_h, 4_u32, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    when Ok(px) then px
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(green_px[0], 0_u8)
  t.eq!(green_px[1], 255_u8)
  t.eq!(green_px[2], 0_u8)
  t.eq!(green_px[3], 255_u8)
  puts "live RTX GPU graphics pipeline draw + timestamp verified: RGBA=(#{green_px[0]},#{green_px[1]},#{green_px[2]},#{green_px[3]}), dt_ticks=#{ts1 - ts0}"

  # Dynamic Ffi.call[Int32] extensions: VK_EXT_device_fault (2-step safe) & VK_EXT_external_memory_host (COHERENT_SHM)
  if dev.supports_device_fault?
    fault_res = dev.query_device_fault_info!
    assert(fault_res.ok?)
  end
  if dev.supports_external_memory_host?
    # Allocate a 4 KiB page-aligned anonymous mmap to test real COHERENT_SHM host-pointer import!
    mut shm_map = match os_sys.Mmap.anon_rw(4096)
      when Ok(m)  then m
      when Err(_) then assert(false); return ()
    end
    host_addr = ffi.ptr_to_u64(shm_map.as_ptr)
    assert(vke.vk_host_ptr_aligned?(host_addr, 4096_u64))
    hp_bits = match dev.query_host_pointer_memory_type_bits(host_addr)
      when Ok(bits) then bits
      when Err(_)   then assert(false); 0_u32
    end
    assert(hp_bits != 0_u32)
    shm_buf = match dev.create_buffer!(4096_u64, vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32)
      when Ok(b)  then b
      when Err(_) then assert(false); 0_u64
    end
    s_reqs = dev.get_buffer_mem_reqs(shm_buf)
    shm_mem = match dev.allocate_memory!(4096_u64, s_reqs.memory_type_bits & hp_bits, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT, host_addr)
      when Ok(m)  then m
      when Err(_) then assert(false); 0_u64
    end
    t.eq!(dev.bind_buffer_memory2!(shm_buf, shm_mem, 0_u64), vke.VK_SUCCESS)
    dev.destroy_buffer!(shm_buf)
    dev.free_memory!(shm_mem)
    shm_map.unmap!
    puts "live RTX COHERENT_SHM VK_EXT_external_memory_host import + vkBindBufferMemory2 verified!"
  end

  # Also cover bind_image_memory2! & reset_descriptor_pool!
  img2 = match dev.create_image_2d!(16_u32, 16_u32, vk_fmt, img_usage, vke.VK_IMAGE_TILING_OPTIMAL)
    when Ok(im) then im
    when Err(_) then assert(false); 0_u64
  end
  i2reqs = dev.get_image_mem_reqs(img2)
  i2mem = match dev.allocate_memory!(i2reqs.size, i2reqs.memory_type_bits, vke.VK_MEM_PROP_DEVICE_LOCAL, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.bind_image_memory2!(img2, i2mem, 0_u64), vke.VK_SUCCESS)
  dev.destroy_image!(img2)
  dev.free_memory!(i2mem)
  t.eq!(dev.reset_descriptor_pool!(dpool), vke.VK_SUCCESS)

  dev.destroy_query_pool!(qp)
  dev.destroy_pipeline!(g_pipe)
  dev.destroy_pipeline_layout!(g_playout)
  dev.destroy_shader_module!(fs_mod)
  dev.destroy_shader_module!(vs_mod)

  # --------------------------------------------------------------------------
  # 5. Sync Primitives & Full Deterministic Resource Cleanup
  # --------------------------------------------------------------------------
  fence = match dev.create_fence!(true)
    when Ok(f)  then f
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.get_fence_status(fence), vke.VK_SUCCESS)
  t.eq!(dev.wait_for_fence!(fence, 1_000_000_000_u64), vke.VK_SUCCESS)
  t.eq!(dev.reset_fence!(fence), vke.VK_SUCCESS)
  t.eq!(dev.get_fence_status(fence), vke.VK_NOT_READY)
  dev.destroy_fence!(fence)

  sem = match dev.create_semaphore!
    when Ok(s)  then s
    when Err(_) then assert(false); 0_u64
  end
  dev.destroy_semaphore!(sem)
  t.eq!(dev.queue_wait_idle!, vke.VK_SUCCESS)
  t.eq!(dev.device_wait_idle!, vke.VK_SUCCESS)

  dev.destroy_framebuffer!(fb)
  dev.destroy_render_pass!(rpass)
  dev.destroy_sampler!(samp)
  dev.destroy_image_view!(iview)
  dev.destroy_image!(img)
  dev.free_memory!(imem)
  dev.destroy_buffer!(dst_buf)
  dev.free_memory!(dst_mem)
  dev.destroy_pipeline!(pipe)
  dev.destroy_pipeline_layout!(playout)
  dev.destroy_descriptor_pool!(dpool)
  dev.destroy_descriptor_set_layout!(dsl)
  dev.destroy_shader_module!(shmod)
  dev.destroy_buffer!(ssbo)
  dev.free_memory!(ssbo_mem)
  dev.destroy!
  assert(!dev.alive?)
end

def test_live_vm_session_end_to_end_vulkan_and_wsi
  mut svc = sess.HostServices.create("", 1_073_741_824_u64, 0_u64)
  svc.vram_ledger.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-vk-live",
    hard_limit_bytes: 67_108_864_u64,
    soft_limit_bytes: 33_554_432_u64,
    overcommit_allowed: false
  ))
  mut s = sess.VmSession.create("vm-vk-live", false, true, false)
  s.set_shm_hypervisor_bound!(true)
  assert(s.enable_real_vulkan!(None).ok?)
  assert(s.has_real_vulkan?)

  # Create context
  mut cc_w = codec.BinWriter.create
  _ = auth.CreateContextReq.new(app_name: "live-e2e", api_version: gpu.VK_API_VERSION_1_3).encode(mut cc_w)
  c_out = s.dispatch_with_services!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 1_u64, true, cc_w.as_bytes, 100_u64, 100_u64, mut svc, None)
  t.eq!(c_out.reply_flags, 0_u16)
  ctx_id = endian.read_le_u64(c_out.reply_payload.as_bytes, 0_u64)

  # Create SSBO buffer + HOST_VISIBLE memory + bind + write [0..15]
  mut b_w = codec.BinWriter.create
  b_w.write_u64!(64_u64)
  b_w.write_u32!(vke.VK_BUFFER_USAGE_STORAGE_BUFFER | vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST)
  b_w.write_u32!(0_u32)
  b_out = s.dispatch_with_services!(op.OP_VK_CREATE_BUFFER, ctx_id, 1_u64, true, b_w.as_bytes, 100_u64, 110_u64, mut svc, None)
  t.eq!(b_out.reply_flags, 0_u16)
  buf_h = endian.read_le_u64(b_out.reply_payload.as_bytes, 0_u64)

  mut req_w = codec.BinWriter.create; req_w.write_u64!(buf_h)
  mr_out = s.dispatch_with_services!(op.OP_VK_GET_BUFFER_MEM_REQS, ctx_id, 1_u64, true, req_w.as_bytes, 100_u64, 115_u64, mut svc, None)
  t.eq!(mr_out.reply_flags, 0_u16)
  req_sz = endian.read_le_u64(mr_out.reply_payload.as_bytes, 0_u64)

  mut m_w = codec.BinWriter.create
  m_w.write_u64!(req_sz); m_w.write_u32!(gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
  m_out = s.dispatch_with_services!(op.OP_VK_ALLOCATE_MEMORY, ctx_id, 1_u64, true, m_w.as_bytes, 100_u64, 120_u64, mut svc, None)
  t.eq!(m_out.reply_flags, 0_u16)
  mem_h = endian.read_le_u64(m_out.reply_payload.as_bytes, 0_u64)

  mut bm_w = codec.BinWriter.create
  bm_w.write_u64!(buf_h); bm_w.write_u64!(mem_h); bm_w.write_u64!(0_u64)
  t.eq!(s.dispatch_with_services!(op.OP_VK_BIND_BUFFER_MEMORY2, ctx_id, 1_u64, true, bm_w.as_bytes, 100_u64, 125_u64, mut svc, None).reply_flags, 0_u16)

  mut in_data = codec.BinWriter.create
  mut i: UInt32 = 0_u32
  while i < 16_u32; in_data.write_u32!(i); i += 1_u32; end
  mut wr_w = codec.BinWriter.create
  wr_w.write_u64!(mem_h); wr_w.write_u64!(0_u64); _ = wr_w.write_bytes!(in_data.as_bytes)
  t.eq!(s.dispatch_with_services!(op.OP_VK_WRITE_MEMORY_RANGE, ctx_id, 1_u64, true, wr_w.as_bytes, 100_u64, 130_u64, mut svc, None).reply_flags, 0_u16)

  # Shader + DescriptorSetLayout + DescriptorPool + DescriptorSet + PipelineLayout + ComputePipeline
  mut sh_w = codec.BinWriter.create; _ = sh_w.write_bytes!(build_compute_spirv.as_bytes)
  sh_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_SHADER_MODULE, ctx_id, 1_u64, true, sh_w.as_bytes, 100_u64, 140_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  mut dsl_w = codec.BinWriter.create
  dsl_w.write_u32!(1_u32); dsl_w.write_u32!(0_u32); dsl_w.write_u32!(vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); dsl_w.write_u32!(1_u32); dsl_w.write_u32!(vke.VK_SHADER_STAGE_COMPUTE_BIT)
  dsl_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_DESC_SET_LAYOUT, ctx_id, 1_u64, true, dsl_w.as_bytes, 100_u64, 145_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  mut dp_w = codec.BinWriter.create; dp_w.write_u32!(4_u32); dp_w.write_u32!(vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); dp_w.write_u32!(4_u32)
  dp_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_DESC_POOL, ctx_id, 1_u64, true, dp_w.as_bytes, 100_u64, 150_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  mut ds_w = codec.BinWriter.create; ds_w.write_u64!(dp_h); ds_w.write_u64!(dsl_h)
  ds_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_ALLOCATE_DESC_SETS, ctx_id, 1_u64, true, ds_w.as_bytes, 100_u64, 155_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  mut uds_w = codec.BinWriter.create
  uds_w.write_u64!(ds_h); uds_w.write_u32!(0_u32); uds_w.write_u32!(vke.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); uds_w.write_u64!(buf_h); uds_w.write_u64!(0_u64); uds_w.write_u64!(64_u64)
  t.eq!(s.dispatch_with_services!(op.OP_VK_UPDATE_DESC_SETS, ctx_id, 1_u64, true, uds_w.as_bytes, 100_u64, 160_u64, mut svc, None).reply_flags, 0_u16)

  mut pl_w = codec.BinWriter.create; pl_w.write_u32!(1_u32); pl_w.write_u64!(dsl_h); pl_w.write_u32!(0_u32); pl_w.write_u32!(0_u32)
  pl_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_PIPELINE_LAYOUT, ctx_id, 1_u64, true, pl_w.as_bytes, 100_u64, 165_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  mut cp_w = codec.BinWriter.create; cp_w.write_u64!(sh_h); cp_w.write_u64!(pl_h); _ = cp_w.write_str!("main")
  pipe_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_COMPUTE_PIPELINES, ctx_id, 1_u64, true, cp_w.as_bytes, 100_u64, 170_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  # Submit HCMD compute dispatch through VmSession using guest HeliosHandles!
  mut cw = cmd_stream.CmdStreamWriter.create(0_u16)
  cw.push_bind_pipeline!(0_u16, cmd_stream.CmdBindPipelineArgs.new(bind_point: vke.VK_PIPELINE_BIND_POINT_COMPUTE, pipeline: handle.HeliosHandle.from_raw(pipe_h)))
  mut bds = codec.BinWriter.create
  bds.write_u32!(vke.VK_PIPELINE_BIND_POINT_COMPUTE); bds.write_u32!(0_u32); bds.write_u64!(pl_h); bds.write_u32!(1_u32); bds.write_u32!(0_u32); bds.write_u64!(ds_h)
  cw.push_raw_record!(cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, bds.as_bytes)
  cw.push_dispatch!(0_u16, cmd_stream.CmdDispatchArgs.new(group_count_x: 16_u32, group_count_y: 1_u32, group_count_z: 1_u32))
  sub_out = s.dispatch_with_services!(op.OP_VK_QUEUE_SUBMIT2, ctx_id, 1_u64, true, cw.finish!, 100_u64, 180_u64, mut svc, None)
  t.eq!(sub_out.reply_flags, 0_u16)

  # Read back via OP_VK_READ_MEMORY_RANGE and assert vals[k] == k * 3 + 7!
  mut rd_w = codec.BinWriter.create; rd_w.write_u64!(mem_h); rd_w.write_u64!(0_u64); rd_w.write_u64!(64_u64)
  rd_out = s.dispatch_with_services!(op.OP_VK_READ_MEMORY_RANGE, ctx_id, 1_u64, true, rd_w.as_bytes, 100_u64, 190_u64, mut svc, None)
  t.eq!(rd_out.reply_flags, 0_u16)
  t.eq!(endian.read_le_u32(rd_out.reply_payload.as_bytes, 0_u64), 7_u32)
  t.eq!(endian.read_le_u32(rd_out.reply_payload.as_bytes, 60_u64), 52_u32)

  # Real WSI Present readback via VmSession: create 16x16 image -> clear via renderpass -> OP_WSI_PRESENT -> assert real RGBA stream_pixels!
  mut im_w = codec.BinWriter.create
  im_w.write_u32!(16_u32); im_w.write_u32!(16_u32); im_w.write_u32!(pipc.VK_FORMAT_R8G8B8A8_UNORM.to_u32)
  im_w.write_u32!(vke.VK_IMAGE_USAGE_COLOR_ATTACHMENT | vke.VK_IMAGE_USAGE_TRANSFER_SRC)
  img_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_IMAGE, ctx_id, 1_u64, true, im_w.as_bytes, 100_u64, 200_u64, mut svc, None).reply_payload.as_bytes, 0_u64)
  mut imr_w = codec.BinWriter.create; imr_w.write_u64!(img_h)
  imr_sz = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_GET_IMAGE_MEM_REQS, ctx_id, 1_u64, true, imr_w.as_bytes, 100_u64, 205_u64, mut svc, None).reply_payload.as_bytes, 0_u64)
  mut imem_w = codec.BinWriter.create; imem_w.write_u64!(imr_sz); imem_w.write_u32!(gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
  imem_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_ALLOCATE_MEMORY, ctx_id, 1_u64, true, imem_w.as_bytes, 100_u64, 210_u64, mut svc, None).reply_payload.as_bytes, 0_u64)
  mut bi_w = codec.BinWriter.create; bi_w.write_u64!(img_h); bi_w.write_u64!(imem_h); bi_w.write_u64!(0_u64)
  t.eq!(s.dispatch_with_services!(op.OP_VK_BIND_IMAGE_MEMORY2, ctx_id, 1_u64, true, bi_w.as_bytes, 100_u64, 215_u64, mut svc, None).reply_flags, 0_u16)
  mut iv_w = codec.BinWriter.create; iv_w.write_u64!(img_h); iv_w.write_u32!(pipc.VK_FORMAT_R8G8B8A8_UNORM.to_u32); iv_w.write_u32!(vke.VK_IMAGE_ASPECT_COLOR_BIT)
  iv_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_IMAGE_VIEW, ctx_id, 1_u64, true, iv_w.as_bytes, 100_u64, 220_u64, mut svc, None).reply_payload.as_bytes, 0_u64)
  mut rp_w = codec.BinWriter.create; rp_w.write_u32!(pipc.VK_FORMAT_R8G8B8A8_UNORM.to_u32); rp_w.write_u32!(vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
  rp_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_RENDER_PASS2, ctx_id, 1_u64, true, rp_w.as_bytes, 100_u64, 225_u64, mut svc, None).reply_payload.as_bytes, 0_u64)
  mut fb_w = codec.BinWriter.create; fb_w.write_u64!(rp_h); fb_w.write_u64!(iv_h); fb_w.write_u32!(16_u32); fb_w.write_u32!(16_u32)
  fb_h = endian.read_le_u64(s.dispatch_with_services!(op.OP_VK_CREATE_FRAMEBUFFER, ctx_id, 1_u64, true, fb_w.as_bytes, 100_u64, 230_u64, mut svc, None).reply_payload.as_bytes, 0_u64)

  # Render clear to blue (0.0, 0.0, 1.0, 1.0)
  mut rw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut rbp = codec.BinWriter.create
  rbp.write_u64!(rp_h); rbp.write_u64!(fb_h); rbp.write_u32!(16_u32); rbp.write_u32!(16_u32)
  rbp.write_u32!(0_u32); rbp.write_u32!(0_u32); rbp.write_u32!(0x3F80_0000_u32); rbp.write_u32!(0x3F80_0000_u32)
  rw.push_raw_record!(cmd_stream.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, rbp.as_bytes)
  rw.push_raw_record!(cmd_stream.CMD_OP_END_RENDER_PASS2, 0_u16, "".as_bytes)
  t.eq!(s.dispatch_with_services!(op.OP_VK_QUEUE_SUBMIT2, ctx_id, 1_u64, true, rw.finish!, 100_u64, 235_u64, mut svc, None).reply_flags, 0_u16)

  mut sc_imgs = Array[handle.HeliosHandle].new; sc_imgs.push!(handle.HeliosHandle.from_raw(img_h))
  mut sc_w = codec.BinWriter.create
  _ = present.WsiCreateSwapchainReq.new(
    swapchain_handle: handle.HeliosHandle.null, old_swapchain: handle.HeliosHandle.null,
    image_handles: take sc_imgs, width: 16_u32, height: 16_u32, vk_format: pipc.VK_FORMAT_R8G8B8A8_UNORM,
    image_usage: 16_u32, present_mode_vk: 2_i32, helios_present_mode: present.PresentMode::ReadbackStream,
    view_formats: Array[Int32].new, allow_direct_export: false
  ).encode(mut sc_w)
  sc_out = s.dispatch_with_services!(op.OP_WSI_CREATE_SWAPCHAIN, ctx_id, 1_u64, true, sc_w.as_bytes, 100_u64, 240_u64, mut svc, None)
  t.eq!(sc_out.reply_flags, 0_u16)
  sc_h = endian.read_le_u64(sc_out.reply_payload.as_bytes, sc_out.reply_payload.size - 8_u64)

  mut pr_w = codec.BinWriter.create
  _ = present.WsiPresentReq.new(
    swapchain_handle: handle.HeliosHandle.from_raw(sc_h),
    queue_family_index: 0_u32,
    queue_index: 0_u32,
    image_index: 0_u32,
    mode: present.PresentMode::ReadbackStream,
    flags: 0_u16,
    present_id: 1_u64,
    guest_submit_ns: 0_u64,
    readback_buffer_handle: handle.HeliosHandle.null,
    wait_semaphores: Array[handle.HeliosHandle].new
  ).encode(mut pr_w)
  pr_out = s.dispatch_with_services!(op.OP_WSI_PRESENT, ctx_id, 1_u64, true, pr_w.as_bytes, 100_u64, 250_u64, mut svc, None)
  t.eq!(pr_out.reply_flags, 0_u16)
  mut pr_r = codec.BinReader.from_bytes(pr_out.reply_payload.as_bytes)
  pr_resp = match present.WsiPresentResp.decode_view(mut pr_r)
    when Ok(v)  then v
    when Err(_) then assert(false); return ()
  end
  t.eq!(pr_resp.stream_pixels.size, 1024_u64)
  t.eq!(pr_resp.stream_pixels[0], 0_u8)
  t.eq!(pr_resp.stream_pixels[1], 0_u8)
  t.eq!(pr_resp.stream_pixels[2], 255_u8)
  t.eq!(pr_resp.stream_pixels[3], 255_u8)
  puts "live VmSession E2E Vulkan compute + WSI Present stream_pixels verified: 16x16 RGBA=(0,0,255,255)"

  s.teardown!(mut svc.vram_ledger, None)
  t.eq!(svc.vram_ledger.total_allocated, 0_u64)
end

def verify_create_context_snapshot_payload(payload: Bytes, expect_ctx_id: UInt64) -> UInt32
  mut r = codec.BinReader.from_bytes(payload)
  ctx_id = match r.read_u64! when Ok(v) then v when Err(_) then assert(false); 0_u64 end
  t.eq!(ctx_id, expect_ctx_id)
  api_ver = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  assert(api_ver >= 0x0040_0000_u32)
  _drv_ver = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  _vid = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  _did = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  _dtype = match r.read_i32! when Ok(v) then v when Err(_) then assert(false); 0_i32 end
  dev_name = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then assert(false); "" end
  assert(dev_name.size > 0)
  _uuids = match r.read_exact!(32_u64) when Ok(b) then b when Err(_) then assert(false); "".as_bytes end
  _drv_id = match r.read_i32! when Ok(v) then v when Err(_) then assert(false); 0_i32 end
  drv_name = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then assert(false); "" end
  assert(drv_name.size > 0)
  _drv_info = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then assert(false); "" end
  _limits = match r.read_exact!(64_u64) when Ok(b) then b when Err(_) then assert(false); "".as_bytes end
  _coh_en = match r.read_bool! when Ok(v) then v when Err(_) then assert(false); false end
  _coh_idx = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  _bda = match r.read_bool! when Ok(v) then v when Err(_) then assert(false); false end
  _rob2 = match r.read_bool! when Ok(v) then v when Err(_) then assert(false); false end
  qf_len = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  assert(qf_len >= 1_u32 && qf_len <= 64_u32)
  _qf_body = match r.read_exact!(qf_len.to_u64 * 24_u64) when Ok(b) then b when Err(_) then assert(false); "".as_bytes end
  mt_len = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
  assert(mt_len >= 1_u32 && mt_len <= 32_u32)
  mut hv_idx: UInt32 = 0_u32
  mut found_hv = false
  want = vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT
  for mi in 0_u32...mt_len
    pflags = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
    _heap = match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
    if !found_hv && (pflags & want) == want
      hv_idx = mi
      found_hv = true
    end
  end
  assert(found_hv)
  hv_idx
end

def test_physical_device_snapshot_and_icd_wire_interop
  # 1. Offline fallback snapshot + memory_type_flags coverage
  empty_dev = vke.VkExecDevice.empty
  t.eq!(empty_dev.memory_type_flags(0_u32), vke.VK_MEM_PROP_DEVICE_LOCAL)
  t.eq!(empty_dev.memory_type_flags(1_u32), vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT)
  mut snap_w = codec.BinWriter.create
  snap_w.write_u64!(99_u64)
  empty_dev.encode_physical_device_snapshot(mut snap_w, false)
  hv_offline = verify_create_context_snapshot_payload(snap_w.as_bytes, 99_u64)
  t.eq!(hv_offline, 1_u32)

  # 2. Direct VkExecDevice.allocate_memory_by_type! + replay_hcmd_and_submit_with_fence! on live GPU
  mut dev = match vke.VkExecDevice.open(None, false)
    when Ok(d)  then d
    when Err(_) then return ()
  end
  mut live_snap_w = codec.BinWriter.create
  live_snap_w.write_u64!(7_u64)
  dev.encode_physical_device_snapshot(mut live_snap_w, false)
  hv_live = verify_create_context_snapshot_payload(live_snap_w.as_bytes, 7_u64)
  assert((dev.memory_type_flags(hv_live) & vke.VK_MEM_PROP_HOST_VISIBLE) != 0_u32)

  mem_h = match dev.allocate_memory_by_type!(4096_u64, hv_live)
    when Ok(m)  then m
    when Err(_) then assert(false); 0_u64
  end
  buf_h = match dev.create_buffer!(4096_u64, vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32)
    when Ok(b)  then b
    when Err(_) then assert(false); 0_u64
  end
  t.eq!(dev.bind_buffer_memory2!(buf_h, mem_h, 0_u64), vke.VK_SUCCESS)
  fence_h = match dev.create_fence!(false)
    when Ok(f)  then f
    when Err(_) then assert(false); 0_u64
  end
  mut rt = vke.VkReplayTable.create
  rt.add_buffer!(101_u64, buf_h)
  mut hw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut fill_p = codec.BinWriter.create
  fill_p.write_u64!(101_u64); fill_p.write_u64!(0_u64); fill_p.write_u64!(256_u64); fill_p.write_u32!(0xCAFEBABE_u32); fill_p.write_u32!(0_u32)
  hw.push_raw_record!(cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, fill_p.as_bytes)
  mut copy48 = codec.BinWriter.create
  copy48.write_u64!(101_u64); copy48.write_u64!(101_u64); copy48.write_u32!(1_u32); copy48.write_u32!(0_u32)
  copy48.write_u64!(0_u64); copy48.write_u64!(256_u64); copy48.write_u64!(256_u64)
  hw.push_raw_record!(cmd_stream.CMD_OP_COPY_BUFFER2, 0_u16, copy48.as_bytes)
  st = dev.replay_hcmd_and_submit_with_fence!(hw.finish!, rt, fence_h)
  t.eq!(st.vk_result, vke.VK_SUCCESS)
  t.eq!(st.clears_executed, 1_u64)
  t.eq!(st.copies_executed, 1_u64)
  t.eq!(dev.wait_for_fence!(fence_h, 5_000_000_000_u64), vke.VK_SUCCESS)
  rb = match dev.read_memory_range!(mem_h, 0_u64, 512_u64)
    when Ok(b)  then b
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(endian.read_le_u32(rb.as_bytes, 0_u64), 0xCAFEBABE_u32)
  t.eq!(endian.read_le_u32(rb.as_bytes, 256_u64), 0xCAFEBABE_u32)
  dev.destroy_fence!(fence_h)
  dev.destroy_buffer!(buf_h)
  dev.free_memory!(mem_h)
  dev.destroy!

  # 3. Full VmSession OP_CTRL_CREATE_CONTEXT + ICD wire interop round-trip on live GPU
  mut svc = sess.HostServices.create("", 268_435_456_u64, 16_777_216_u64)
  svc.vram_ledger.register_vm!(ledger.VmVramPolicy.new(
    vm_id: "vm-icd-interop",
    hard_limit_bytes: 67_108_864_u64,
    soft_limit_bytes: 33_554_432_u64,
    overcommit_allowed: false
  ))
  mut s = sess.VmSession.create("vm-icd-interop", false, false, false)
  s.set_shm_hypervisor_bound!(true)
  assert(s.enable_real_vulkan!(None).ok?)

  # Verify OP_CTRL_CREATE_CONTEXT returns valid decodable PhysicalDeviceSnapshot
  mut cc_w = codec.BinWriter.create
  _ = auth.CreateContextReq.new(app_name: "ctrl-snap-test", api_version: gpu.VK_API_VERSION_1_3).encode(mut cc_w)
  cc_out = s.dispatch_with_services!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 1_u64, false, cc_w.as_bytes, 100_u64, 100_u64, mut svc, None)
  t.eq!(cc_out.reply_flags, 0_u16)
  _ = verify_create_context_snapshot_payload(cc_out.reply_payload.as_bytes, 1_u64)

  # Verify OP_VK_CREATE_INSTANCE -> OP_VK_CREATE_DEVICE -> full ICD FillBuffer + CopyBuffer + Readback
  inst_out = s.dispatch_with_services!(op.OP_VK_CREATE_INSTANCE, 0_u64, 2_u64, false, cc_w.as_bytes, 100_u64, 110_u64, mut svc, None)
  t.eq!(inst_out.reply_flags, 0_u16)
  hv_mt = verify_create_context_snapshot_payload(inst_out.reply_payload.as_bytes, 2_u64)

  # C1 negative test: device_slot == 0 must be rejected
  mut bad_dev_w = codec.BinWriter.create
  bad_dev_w.write_u64!(0_u64); bad_dev_w.write_u32!(0_u32); bad_dev_w.write_u32!(0_u32); bad_dev_w.write_u32!(0_u32); bad_dev_w.write_bool!(false)
  bad_dev_out = s.dispatch_with_services!(op.OP_VK_CREATE_DEVICE, 512_u64, 2_u64, false, bad_dev_w.as_bytes, 100_u64, 115_u64, mut svc, None)
  t.eq!(bad_dev_out.reply_flags, op.FLAG_ERROR)

  dev_ctx_id: UInt64 = 2_u64 * 256_u64 + 1_u64
  dev_h = match handle.HeliosHandle.pack(handle.HandleType::Device, 1_u8, 1_u16, 0_u32)
    when Some(hh) then hh.raw
    when None     then assert(false); 0_u64
  end
  mut cd_w = codec.BinWriter.create
  cd_w.write_u64!(dev_h); cd_w.write_u32!(0_u32); cd_w.write_u32!(0_u32); cd_w.write_u32!(1_u32); cd_w.write_u32!(0_u32); cd_w.write_u32!(1_u32); cd_w.write_bool!(false)
  cd_out = s.dispatch_with_services!(op.OP_VK_CREATE_DEVICE, dev_ctx_id, 2_u64, false, cd_w.as_bytes, 100_u64, 120_u64, mut svc, None)
  t.eq!(cd_out.reply_flags, 0_u16)
  t.eq!(endian.read_le_i32(cd_out.reply_payload.as_bytes, 0_u64), 0_i32)

  g_mem = match handle.HeliosHandle.pack(handle.HandleType::DeviceMemory, 1_u8, 1_u16, 1_u32) when Some(hh) then hh.raw when None then 0_u64 end
  g_buf = match handle.HeliosHandle.pack(handle.HandleType::Buffer, 1_u8, 1_u16, 1_u32) when Some(hh) then hh.raw when None then 0_u64 end
  g_fen = match handle.HeliosHandle.pack(handle.HandleType::Fence, 1_u8, 1_u16, 1_u32) when Some(hh) then hh.raw when None then 0_u64 end

  mut am_w = codec.BinWriter.create
  am_w.write_u64!(g_mem); am_w.write_u64!(4096_u64); am_w.write_u32!(hv_mt); am_w.write_u32!(0_u32); am_w.write_u64!(0_u64); am_w.write_u64!(0_u64)
  am_out = s.dispatch_with_services!(op.OP_VK_ALLOCATE_MEMORY, dev_ctx_id, 2_u64, false, am_w.as_bytes, 100_u64, 125_u64, mut svc, None)
  t.eq!(endian.read_le_i32(am_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut cb_w = codec.BinWriter.create
  cb_w.write_u64!(g_buf); cb_w.write_u32!(0_u32); cb_w.write_u64!(4096_u64); cb_w.write_u32!(vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST)
  cb_w.write_u32!(0_u32); cb_w.write_u32!(0_u32); cb_w.write_u64!(0_u64)
  cb_out = s.dispatch_with_services!(op.OP_VK_CREATE_BUFFER, dev_ctx_id, 2_u64, false, cb_w.as_bytes, 100_u64, 130_u64, mut svc, None)
  t.eq!(endian.read_le_i32(cb_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut bind_w = codec.BinWriter.create
  bind_w.write_u32!(1_u32); bind_w.write_u64!(g_buf); bind_w.write_u64!(g_mem); bind_w.write_u64!(0_u64)
  bind_out = s.dispatch_with_services!(op.OP_VK_BIND_BUFFER_MEMORY2, dev_ctx_id, 2_u64, false, bind_w.as_bytes, 100_u64, 135_u64, mut svc, None)
  t.eq!(endian.read_le_i32(bind_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut cf_w = codec.BinWriter.create
  cf_w.write_u64!(g_fen); cf_w.write_bool!(false); cf_w.write_u16!(0xFFFF_u16)
  cf_out = s.dispatch_with_services!(op.OP_VK_CREATE_FENCE, dev_ctx_id, 2_u64, false, cf_w.as_bytes, 100_u64, 140_u64, mut svc, None)
  t.eq!(endian.read_le_i32(cf_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut seed = Array[UInt8].filled(256_u64, 0x11_u8)
  mut wm_w = codec.BinWriter.create
  wm_w.write_u64!(g_mem); wm_w.write_u64!(0_u64); _ = wm_w.write_bytes!(seed.as_bytes)
  wm_out = s.dispatch_with_services!(op.OP_VK_WRITE_MEMORY_RANGE, dev_ctx_id, 2_u64, false, wm_w.as_bytes, 100_u64, 145_u64, mut svc, None)
  t.eq!(endian.read_le_i32(wm_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut ihw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut fp1 = codec.BinWriter.create
  fp1.write_u64!(g_buf); fp1.write_u64!(0_u64); fp1.write_u64!(256_u64); fp1.write_u32!(0xCAFEBABE_u32); fp1.write_u32!(0_u32)
  ihw.push_raw_record!(cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, fp1.as_bytes)
  mut fp2 = codec.BinWriter.create
  fp2.write_u64!(g_buf); fp2.write_u64!(256_u64); fp2.write_u64!(256_u64); fp2.write_u32!(0xCAFEBABE_u32); fp2.write_u32!(0_u32)
  ihw.push_raw_record!(cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, fp2.as_bytes)
  mut qs_w = codec.BinWriter.create
  qs_w.write_u32!(0_u32); qs_w.write_u32!(0_u32); qs_w.write_u64!(g_fen); qs_w.write_u64!(1_u64)
  qs_w.write_u32!(0_u32); qs_w.write_u32!(0_u32); qs_w.write_u32!(1_u32); _ = qs_w.write_bytes!(ihw.finish!)
  qs_out = s.dispatch_with_services!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx_id, 2_u64, false, qs_w.as_bytes, 100_u64, 150_u64, mut svc, None)
  t.eq!(endian.read_le_i32(qs_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut wf_w = codec.BinWriter.create
  wf_w.write_u32!(1_u32); wf_w.write_u64!(g_fen); wf_w.write_bool!(true); wf_w.write_u64!(5_000_000_000_u64)
  wf_out = s.dispatch_with_services!(op.OP_VK_WAIT_FOR_FENCES, dev_ctx_id, 2_u64, false, wf_w.as_bytes, 100_u64, 155_u64, mut svc, None)
  t.eq!(endian.read_le_i32(wf_out.reply_payload.as_bytes, 0_u64), 0_i32)

  mut rm_w = codec.BinWriter.create
  rm_w.write_u64!(g_mem); rm_w.write_u64!(0_u64); rm_w.write_u64!(768_u64)
  rm_out = s.dispatch_with_services!(op.OP_VK_READ_MEMORY_RANGE, dev_ctx_id, 2_u64, false, rm_w.as_bytes, 100_u64, 160_u64, mut svc, None)
  mut rm_r = codec.BinReader.from_bytes(rm_out.reply_payload.as_bytes)
  rm_rc = match rm_r.read_i32! when Ok(v) then v when Err(_) then -1_i32 end
  t.eq!(rm_rc, 0_i32)
  rm_data = match rm_r.read_bytes! when Ok(b) then b when Err(_) then "".as_bytes end
  t.eq!(rm_data.size, 768_u64)
  t.eq!(endian.read_le_u32(rm_data, 0_u64), 0xCAFEBABE_u32)
  t.eq!(endian.read_le_u32(rm_data, 256_u64), 0xCAFEBABE_u32)
  t.eq!(rm_data[512_u64], 0_u8)

  mut df_w = codec.BinWriter.create; df_w.write_u64!(g_fen)
  t.eq!(endian.read_le_i32(s.dispatch_with_services!(op.OP_VK_DESTROY_FENCE, dev_ctx_id, 2_u64, false, df_w.as_bytes, 100_u64, 165_u64, mut svc, None).reply_payload.as_bytes, 0_u64), 0_i32)
  mut db_w = codec.BinWriter.create; db_w.write_u64!(g_buf)
  t.eq!(endian.read_le_i32(s.dispatch_with_services!(op.OP_VK_DESTROY_BUFFER, dev_ctx_id, 2_u64, false, db_w.as_bytes, 100_u64, 170_u64, mut svc, None).reply_payload.as_bytes, 0_u64), 0_i32)
  mut fm_w = codec.BinWriter.create; fm_w.write_u64!(g_mem)
  t.eq!(endian.read_le_i32(s.dispatch_with_services!(op.OP_VK_FREE_MEMORY, dev_ctx_id, 2_u64, false, fm_w.as_bytes, 100_u64, 175_u64, mut svc, None).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_i32(s.dispatch_with_services!(op.OP_VK_DESTROY_DEVICE, dev_ctx_id, 2_u64, false, "".as_bytes, 100_u64, 180_u64, mut svc, None).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_i32(s.dispatch_with_services!(op.OP_VK_DESTROY_INSTANCE, 2_u64, 2_u64, false, "".as_bytes, 100_u64, 185_u64, mut svc, None).reply_payload.as_bytes, 0_u64), 0_i32)
  s.teardown!(mut svc.vram_ledger, None)
  t.eq!(svc.vram_ledger.total_allocated, 0_u64)
  puts "live PhysicalDeviceSnapshot + ICD wire interop verified (0xCAFEBABE + zero-init)"
end

def test_live_async_submit_ring_persistent_map_and_hprs_export
  # 1. Verified ring cursor wrap
  t.eq!(vke.vk_submit_ring_next(0_u64), 1_u64)
  t.eq!(vke.vk_submit_ring_next(15_u64), 0_u64)
  t.eq!(vke.vk_submit_ring_next(31_u64), 0_u64)

  mut dev = match vke.VkExecDevice.open(None, false)
    when Ok(d)  then d
    when Err(_) then assert(false); return ()
  end
  uuid = dev.device_uuid
  mut uuid_nonzero = false
  for ui in 0...16
    if uuid[ui] != 0_u8 then uuid_nonzero = true end
  end
  assert(uuid_nonzero)

  # 2. Persistent vkMapMemory + write_memory_range_raw! (200 writes with 0 map/unmap syscalls)
  buf = match dev.create_buffer!(65536_u64, vke.VK_BUFFER_USAGE_TRANSFER_SRC | vke.VK_BUFFER_USAGE_TRANSFER_DST | vke.VK_BUFFER_USAGE_STORAGE_BUFFER, 0_u32)
    when Ok(b)  then b
    when Err(_) then assert(false); dev.destroy!; return ()
  end
  reqs = dev.get_buffer_mem_reqs(buf)
  mem = match dev.allocate_memory!(reqs.size, reqs.memory_type_bits, vke.VK_MEM_PROP_HOST_VISIBLE | vke.VK_MEM_PROP_HOST_COHERENT, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  t.eq!(dev.bind_buffer_memory!(buf, mem, 0_u64), vke.VK_SUCCESS)

  mut src_buf = Array[UInt8].filled(65536_u64, 0x5A_u8)
  t0_wr = Clock.monotonic_ns
  for _wi in 0...200
    t.eq!(dev.write_memory_range_raw!(mem, 0_u64, src_buf.as_ptr, 65536_u64), vke.VK_SUCCESS)
  end
  dt_wr_us = (Clock.monotonic_ns - t0_wr) / 1000

  # 3. 16-slot async batched vkQueueSubmit2 ring (20 pipelined batches > ring depth 16)
  mut tbl = vke.VkReplayTable.create
  tbl.add_buffer!(100_u64, buf)
  fen = match dev.create_fence!(false)
    when Ok(f)  then f
    when Err(_) then assert(false); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  mut cw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut fp = codec.BinWriter.create
  fp.write_u64!(100_u64); fp.write_u64!(0_u64); fp.write_u64!(256_u64); fp.write_u32!(0x1234_5678_u32); fp.write_u32!(0_u32)
  cw.push_raw_record!(cmd_stream.CMD_OP_FILL_BUFFER, 0_u16, fp.as_bytes)
  hcmd_bytes = cw.finish!

  t0_sub = Clock.monotonic_ns
  for bi in 0...20
    mut streams = Array[Bytes].with_capacity(1_u64)
    streams.push!(hcmd_bytes)
    pass_f = if bi == 19 then fen else 0_u64 end
    st = dev.replay_hcmd_batch_async!(streams, tbl, pass_f)
    t.eq!(st.vk_result, vke.VK_SUCCESS)
    t.eq!(st.records_replayed, 1_u64)
  end
  t.eq!(dev.wait_for_fence!(fen, 5_000_000_000_u64), vke.VK_SUCCESS)
  dt_sub_us = (Clock.monotonic_ns - t0_sub) / 1000
  retired = dev.retire_completed_submits!
  assert(retired <= 16_u64)

  rd_check = match dev.read_memory_range!(mem, 0_u64, 16_u64)
    when Ok(b)  then b
    when Err(_) then assert(false); Array[UInt8].new
  end
  t.eq!(endian.read_le_u32(rd_check.as_bytes, 0_u64), 0x1234_5678_u32)
  dev.destroy_fence!(fen)

  # 4. Double-buffered async WSI readback (slots 0 & 1) + VK_KHR_external_memory_fd HPRS export
  img = match dev.create_image_2d!(32_u32, 32_u32, vke.VK_FORMAT_R8G8B8A8_UNORM, vke.VK_IMAGE_USAGE_COLOR_ATTACHMENT | vke.VK_IMAGE_USAGE_TRANSFER_SRC | vke.VK_IMAGE_USAGE_TRANSFER_DST, vke.VK_IMAGE_TILING_OPTIMAL)
    when Ok(im) then im
    when Err(_) then assert(false); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  im_reqs = dev.get_image_mem_reqs(img)
  im_mem = match dev.allocate_memory!(im_reqs.size, im_reqs.memory_type_bits, vke.VK_MEM_PROP_DEVICE_LOCAL, 0_u64)
    when Ok(m)  then m
    when Err(_) then assert(false); dev.destroy_image!(img); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  t.eq!(dev.bind_image_memory!(img, im_mem, 0_u64), vke.VK_SUCCESS)

  iv = match dev.create_image_view_2d!(img, vke.VK_FORMAT_R8G8B8A8_UNORM, vke.VK_IMAGE_ASPECT_COLOR_BIT)
    when Ok(v)  then v
    when Err(_) then assert(false); dev.free_memory!(im_mem); dev.destroy_image!(img); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  rp = match dev.create_color_render_pass!(vke.VK_FORMAT_R8G8B8A8_UNORM, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    when Ok(r)  then r
    when Err(_) then assert(false); dev.destroy_image_view!(iv); dev.free_memory!(im_mem); dev.destroy_image!(img); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  fb = match dev.create_framebuffer!(rp, iv, 32_u32, 32_u32)
    when Ok(f)  then f
    when Err(_) then assert(false); dev.destroy_render_pass!(rp); dev.destroy_image_view!(iv); dev.free_memory!(im_mem); dev.destroy_image!(img); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
  end
  tbl.add_render_pass!(200_u64, rp)
  tbl.add_framebuffer!(201_u64, fb)
  mut rcw = cmd_stream.CmdStreamWriter.create(0_u16)
  mut rbp = codec.BinWriter.create
  rbp.write_u64!(200_u64); rbp.write_u64!(201_u64); rbp.write_u32!(32_u32); rbp.write_u32!(32_u32)
  rbp.write_u32!(0_u32); rbp.write_u32!(0x3F80_0000_u32); rbp.write_u32!(0_u32); rbp.write_u32!(0x3F80_0000_u32)
  rcw.push_raw_record!(cmd_stream.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, rbp.as_bytes)
  rcw.push_raw_record!(cmd_stream.CMD_OP_END_RENDER_PASS2, 0_u16, "".as_bytes)
  st_r = dev.replay_hcmd_and_submit!(rcw.finish!, tbl)
  t.eq!(st_r.vk_result, vke.VK_SUCCESS)

  t.eq!(dev.kick_readback_image_async!(0, img, 32_u32, 32_u32, 4_u32, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), vke.VK_SUCCESS)
  t.eq!(dev.kick_readback_image_async!(1, img, 32_u32, 32_u32, 4_u32, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), vke.VK_SUCCESS)
  px0 = match dev.collect_readback_image!(0, 4096_u64) when Ok(p) then p when Err(_) then assert(false); Array[UInt8].new end
  px1 = match dev.collect_readback_image!(1, 4096_u64) when Ok(p) then p when Err(_) then assert(false); Array[UInt8].new end
  t.eq!(px0.size, 4096_u64); t.eq!(px0[1], 255_u8); t.eq!(px0[3], 255_u8)
  t.eq!(px1.size, 4096_u64); t.eq!(px1[1], 255_u8); t.eq!(px1[3], 255_u8)

  if dev.supports_external_memory_fd?
    exp = match dev.create_exported_linear_surface!(32_u32, 32_u32, 4_u32)
      when Ok(e)  then e
      when Err(_) then assert(false); dev.destroy_framebuffer!(fb); dev.destroy_render_pass!(rp); dev.destroy_image_view!(iv); dev.free_memory!(im_mem); dev.destroy_image!(img); dev.free_memory!(mem); dev.destroy_buffer!(buf); dev.destroy!; return ()
    end
    assert(exp.fd >= 0_i32)
    t.eq!(exp.stride, 128_u32)
    assert(exp.allocation_size >= 4096_u64)
    t.eq!(dev.copy_image_to_exported_surface!(img, exp.buf, 32_u32, 32_u32, vke.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), vke.VK_SUCCESS)
    pipc.close_exported_fd!(exp.fd)
    dev.destroy_exported_linear_surface!(exp.buf, exp.mem)
  end

  dev.destroy_framebuffer!(fb)
  dev.destroy_render_pass!(rp)
  dev.destroy_image_view!(iv)
  dev.free_memory!(im_mem)
  dev.destroy_image!(img)
  dev.free_memory!(mem)
  dev.destroy_buffer!(buf)
  dev.destroy!
  puts "live RTX Vulkan async-ring (20 batches in #{dt_sub_us} us) + persistent-map (200x64KiB in #{dt_wr_us} us) + double-buffered readback + OPAQUE_FD export PASS"
end

def main -> Int32
  test_vk_contracts_and_replay_table
  test_live_gpu_compute_shader_and_wsi_readback
  test_live_vm_session_end_to_end_vulkan_and_wsi
  test_physical_device_snapshot_and_icd_wire_interop
  test_live_async_submit_ring_persistent_map_and_hprs_export
  0_i32
end
