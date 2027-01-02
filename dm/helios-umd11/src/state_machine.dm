# Helios UMD11 — Adapter, Device, Context State Machine & Real Vulkan 1.3 GPU Bridge (`no_alloc`)
# Owns:    Umd11Adapter, Umd11Device (with live VkGpuClient + HcmdRecorder + VkPipeline cache),
#          Umd11ContextState, Umd11Resource (real VkBuffer/VkImage/VkDeviceMemory), Umd11View,
#          Umd11Shader, Umd11InputLayout, Umd11Query, Umd11CommandList, Umd11DeviceContextState,
#          UmdAllowList matcher, negative-viewport Y-flip, DXBC <=3-set binding map
# Flow:    ddi_adapter / ddi_device_* / ddi_dxgi -> state_machine -> VkGpuClient -> helios-host -> RTX GPU
# Safety:  100% no_alloc; ZERO CPU rasterizers/shadow buffers; freestanding Win x64+x86 & Linux dm test

module HeliosUmd11StateMachine
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import helios_client_core.win_heap as cc_heap
import helios_client_core.win_shm_transport as cc_tr
import helios_client_core.vk_wire_client as cc_vk
import helios_client_core.vk_gpu_wire as cc_gw
import helios_client_core.vk_gpu_client as cc_gpu

# ============================================================================
# 1. Pipeline Stage, Binding Limits & Descriptor Set ABI (Matches helios-shader-compiler!)
# ============================================================================

pub const STAGE_PS: UInt32 = 0_u32
pub const STAGE_VS: UInt32 = 1_u32
pub const STAGE_GS: UInt32 = 2_u32
pub const STAGE_HS: UInt32 = 3_u32
pub const STAGE_DS: UInt32 = 4_u32
pub const STAGE_CS: UInt32 = 5_u32

pub const MAX_CB_SLOTS: UInt32 = 14_u32
pub const MAX_SAMPLER_SLOTS: UInt32 = 16_u32
pub const MAX_SRV_SLOTS: UInt32 = 128_u32
pub const MAX_UAV_SLOTS: UInt32 = 64_u32
pub const MAX_RTV_SLOTS: UInt32 = 8_u32
pub const MAX_VB_SLOTS: UInt32 = 32_u32
pub const MAX_SO_SLOTS: UInt32 = 4_u32
pub const MAX_VIEWPORTS: UInt32 = 16_u32
pub const MAX_SCISSORS: UInt32 = 16_u32

pub const HCMD_STREAM_CAP: UInt64 = 65536_u64
pub const GPU_FENCE_TIMEOUT_NS: UInt64 = 5_000_000_000_u64
pub const PIPE_CACHE_CAP: UInt32 = 64_u32

# Vulkan 1.3 Synchronization2 stage & access bitmasks
pub const VK_STAGE2_DRAW_INDIRECT: UInt64 = 0x0000_0002_u64
pub const VK_STAGE2_VERTEX_SHADER: UInt64 = 0x0000_0008_u64
pub const VK_STAGE2_FRAGMENT_SHADER: UInt64 = 0x0000_0080_u64
pub const VK_STAGE2_EARLY_FRAGMENT_TESTS: UInt64 = 0x0000_0100_u64
pub const VK_STAGE2_LATE_FRAGMENT_TESTS: UInt64 = 0x0000_0200_u64
pub const VK_STAGE2_COLOR_ATTACHMENT_OUTPUT: UInt64 = 0x0000_0400_u64
pub const VK_STAGE2_COMPUTE_SHADER: UInt64 = 0x0000_0800_u64
pub const VK_STAGE2_TRANSFER: UInt64 = 0x0000_1000_u64
pub const VK_STAGE2_HOST: UInt64 = 0x0000_4000_u64
pub const VK_STAGE2_ALL_COMMANDS: UInt64 = 0x0001_0000_u64

pub const VK_ACCESS2_INDIRECT_COMMAND_READ: UInt64 = 0x0000_0001_u64
pub const VK_ACCESS2_SHADER_READ: UInt64 = 0x0000_0020_u64
pub const VK_ACCESS2_SHADER_WRITE: UInt64 = 0x0000_0040_u64
pub const VK_ACCESS2_COLOR_ATTACHMENT_READ: UInt64 = 0x0000_0080_u64
pub const VK_ACCESS2_COLOR_ATTACHMENT_WRITE: UInt64 = 0x0000_0100_u64
pub const VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_READ: UInt64 = 0x0000_0200_u64
pub const VK_ACCESS2_DEPTH_STENCIL_ATTACHMENT_WRITE: UInt64 = 0x0000_0400_u64
pub const VK_ACCESS2_TRANSFER_READ: UInt64 = 0x0000_0800_u64
pub const VK_ACCESS2_TRANSFER_WRITE: UInt64 = 0x0000_1000_u64
pub const VK_ACCESS2_HOST_READ: UInt64 = 0x0000_2000_u64
pub const VK_ACCESS2_MEMORY_READ: UInt64 = 0x0000_8000_u64
pub const VK_ACCESS2_MEMORY_WRITE: UInt64 = 0x0001_0000_u64

# Canonical per-stage DXBC descriptor layout (matches helios-shader-compiler/src/binding_abi.dm):
#   Graphics: Set 0 = PS, Set 1 = VS
#     Binding  0..13 (14): VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER (6)  [cb0..cb13]
#     Binding 14..29 (16): VK_DESCRIPTOR_TYPE_SAMPLER        (0)  [s0..s15]
#     Binding 30..45 (16): VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE  (2)  [t0..t15]
#   Compute (ABI_DXBC_CS): Set 0 = CS (62 bindings total)
#     Binding   0..13 (14): UBO  [cb0..cb13]
#     Binding  14..29 (16): Sampler [s0..s15]
#     Binding  30..45 (16): SampledImage / UniformTexelBuffer / StorageBuffer [t0..t15]
#     Binding 158..165 (8): StorageBuffer / StorageImage [u0..u7]
#     Binding 222..229 (8): StorageBuffer [u_cnt 0..7]
pub const STAGE_DESC_BINDINGS: UInt32 = 46_u32
pub const CS_DESC_BINDINGS: UInt32 = 62_u32
pub const DXBC_UAV_BASE: UInt32 = 158_u32
pub const DXBC_UAV_CNT_BASE: UInt32 = 222_u32
pub const CS_MAX_UAV_SLOTS: UInt32 = 8_u32
pub const CS_VARIANT_CAP: UInt32 = 8_u32
pub const VK_DESC_TYPE_SAMPLER: Int32 = 0_i32
pub const VK_DESC_TYPE_SAMPLED_IMAGE: Int32 = 2_i32
pub const VK_DESC_TYPE_STORAGE_IMAGE: Int32 = 3_i32
pub const VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER: Int32 = 4_i32
pub const VK_DESC_TYPE_UNIFORM_BUFFER: Int32 = 6_i32
pub const VK_DESC_TYPE_STORAGE_BUFFER: Int32 = 7_i32
pub const VIEW_FLAG_BUFFER_VIEW: UInt32 = 0x0000_0100_u32
pub const VIEW_FLAG_UAV_BUFFER: UInt32 = 0x0000_0200_u32
pub const TBUF_VARIANT_CAP: UInt32 = 4_u32
pub const TBUF_PL_CAP: UInt32 = 4_u32
pub const VK_SHADER_STAGE_ALL_GRAPHICS: UInt32 = 0x1F_u32
pub const VK_SHADER_STAGE_COMPUTE: UInt32 = 0x20_u32
pub const VK_PIPELINE_BIND_POINT_COMPUTE: UInt32 = 1_u32
pub const VK_FILTER_LINEAR: UInt32 = 1_u32
pub const VK_WHOLE_SIZE: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const VK_MAX_UBO_RANGE: UInt64 = 65536_u64
pub const DUMMY_UBO_BYTES: UInt64 = 256_u64

pub def stage_desc_binding_type_masked(binding: UInt32, tbuf_mask: UInt32) -> Int32
  if binding < 14_u32
    VK_DESC_TYPE_UNIFORM_BUFFER
  elsif binding < 30_u32
    VK_DESC_TYPE_SAMPLER
  else
    slot = binding - 30_u32
    if slot < 16_u32 && (tbuf_mask & (1_u32 << slot)) != 0_u32
      VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER
    else
      VK_DESC_TYPE_SAMPLED_IMAGE
    end
  end
end

pub verified total def stage_desc_binding_type(binding: UInt32) -> res: Int32
  requires binding < 46_u32
  ensures  (binding < 14_u32 ==> res == 6_i32)
  ensures  (binding >= 14_u32 && binding < 30_u32 ==> res == 0_i32)
  ensures  (binding >= 30_u32 ==> res == 2_i32)

  if binding < 14_u32
    VK_DESC_TYPE_UNIFORM_BUFFER
  elsif binding < 30_u32
    VK_DESC_TYPE_SAMPLER
  else
    VK_DESC_TYPE_SAMPLED_IMAGE
  end
end

pub verified total def clamp_ubo_bind_range(buf_sz: UInt64, off: UInt64, req_rng: UInt64) -> res: UInt64
  requires buf_sz > 0_u64 && buf_sz <= 1073741824_u64
  requires off < buf_sz
  ensures  res > 0_u64
  ensures  res <= buf_sz - off
  ensures  res <= 65536_u64

  rem = buf_sz - off
  capped_rem = if rem > VK_MAX_UBO_RANGE then VK_MAX_UBO_RANGE else rem end
  if req_rng > 0_u64 && req_rng <= capped_rem then req_rng else capped_rem end
end

# Proves Compute Shader Dispatch(gx, gy, gz) obeys D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION (65535).
pub verified total def cs_dispatch_groups_valid?(gx: UInt32, gy: UInt32, gz: UInt32) -> res: Bool
  ensures (gx == 0_u32 || gy == 0_u32 || gz == 0_u32 ==> res == false)
  ensures (gx > 65535_u32 || gy > 65535_u32 || gz > 65535_u32 ==> res == false)
  ensures (gx >= 1_u32 && gx <= 65535_u32 && gy >= 1_u32 && gy <= 65535_u32 && gz >= 1_u32 && gz <= 65535_u32 ==> res == true)

  gx >= 1_u32 && gx <= 65535_u32 && gy >= 1_u32 && gy <= 65535_u32 && gz >= 1_u32 && gz <= 65535_u32
end

# Proves indirect draw byte offset obeys D3D11/Vulkan 4-byte alignment (VUID-vkCmdDrawIndirect-offset-02710).
pub verified total def indirect_draw_offset_aligned?(offset: UInt32) -> res: Bool
  ensures res == ((offset % 4_u32) == 0_u32)

  (offset % 4_u32) == 0_u32
end

# Maps D3D11_PRIMITIVE_TOPOLOGY_1..32_CONTROL_POINT_PATCHLIST (33..64) -> patch control point count (1..32), else 0.
pub verified total def d3d11_topology_patch_control_points(topo: UInt32) -> res: UInt32
  ensures (topo >= 33_u32 && topo <= 64_u32 ==> res == topo - 32_u32)
  ensures (topo < 33_u32 || topo > 64_u32 ==> res == 0_u32)
  ensures res <= 32_u32

  if topo >= 33_u32 && topo <= 64_u32
    topo - 32_u32
  else
    0_u32
  end
end

# Computes VkBufferUsageFlags for a UMD11 buffer/staging resource; guarantees VK_BUFFER_USAGE_INDIRECT_BUFFER
# for all D3D11 buffers and any resource carrying D3D10/D3D11 DRAWINDIRECT_ARGS (0x10 / 0x40).
pub def umd11_buffer_usage_flags(is_buf: Bool, misc_flags: UInt32) -> UInt32
  base = cc_gw.VK_BUFFER_USAGE_TRANSFER_SRC | cc_gw.VK_BUFFER_USAGE_TRANSFER_DST
  is_indirect = (misc_flags & (u_ddi.D3D11_DDI_RESOURCE_MISC_DRAWINDIRECT_ARGS | 0x0010_u32)) != 0_u32
  if is_buf
    base | cc_gw.VK_BUFFER_USAGE_VERTEX_BUFFER | cc_gw.VK_BUFFER_USAGE_INDEX_BUFFER |
    cc_gw.VK_BUFFER_USAGE_UNIFORM_BUFFER | cc_gw.VK_BUFFER_USAGE_STORAGE_BUFFER |
    cc_gw.VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER | cc_gw.VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER |
    cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER
  elsif is_indirect
    base | cc_gw.VK_BUFFER_USAGE_INDIRECT_BUFFER
  else
    base
  end
end

# Proves exact Vulkan/D3D11 mip level dimension halving: max(1, base_dim / 2^mip_level).
pub verified total def gen_mips_level_dim(base_dim: UInt32, mip_level: UInt32) -> res: UInt32
  requires base_dim >= 1_u32 && base_dim <= 16384_u32
  requires mip_level <= 14_u32
  ensures  res >= 1_u32
  ensures  res <= base_dim
  ensures  (mip_level == 0_u32 ==> res == base_dim)

  div: UInt32 = if mip_level == 0_u32
    1_u32
  else
    if mip_level == 1_u32
      2_u32
    else
      if mip_level == 2_u32
        4_u32
      else
        if mip_level == 3_u32
          8_u32
        else
          if mip_level == 4_u32
            16_u32
          else
            if mip_level == 5_u32
              32_u32
            else
              if mip_level == 6_u32
                64_u32
              else
                if mip_level == 7_u32
                  128_u32
                else
                  if mip_level == 8_u32
                    256_u32
                  else
                    if mip_level == 9_u32
                      512_u32
                    else
                      if mip_level == 10_u32
                        1024_u32
                      else
                        if mip_level == 11_u32
                          2048_u32
                        else
                          if mip_level == 12_u32
                            4096_u32
                          else
                            if mip_level == 13_u32
                              8192_u32
                            else
                              16384_u32
                            end
                          end
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
  q = base_dim / div
  if q == 0_u32 then 1_u32 else q end
end

# Canonical ABI_DXBC_CS UAV binding number: u0..u63 -> bindings 158..221 (matches binding_abi.dm!).
pub verified total def uav_binding_slot(uav_reg: UInt32) -> res: UInt32
  requires uav_reg < 64_u32
  ensures  res == 158_u32 + uav_reg
  ensures  res >= 158_u32 && res <= 221_u32

  DXBC_UAV_BASE + uav_reg
end

# Canonical ABI_DXBC_CS UAV counter binding number: u_cnt 0..63 -> bindings 222..285.
pub verified total def uav_counter_binding_slot(uav_reg: UInt32) -> res: UInt32
  requires uav_reg < 64_u32
  ensures  res == 222_u32 + uav_reg
  ensures  res >= 222_u32 && res <= 285_u32

  DXBC_UAV_CNT_BASE + uav_reg
end

# Maps dense CS descriptor slot index 0..61 to canonical SPIR-V binding number.
pub verified total def cs_desc_slot_binding(idx: UInt32) -> res: UInt32
  requires idx < 62_u32
  ensures  (idx < 46_u32 ==> res == idx)
  ensures  (idx >= 46_u32 && idx < 54_u32 ==> res == 112_u32 + idx)
  ensures  (idx >= 54_u32 ==> res == 168_u32 + idx)

  if idx < 46_u32
    idx
  else
    if idx < 54_u32
      uav_binding_slot(idx - 46_u32)
    else
      uav_counter_binding_slot(idx - 54_u32)
    end
  end
end

# Proves a batched OP_VK_UPDATE_DESC_SETS request (up to `write_count` 68B buffer writes + 8B hdr/trl)
# strictly fits inside the 4064-byte SHM inline CmdRing payload limit (4096 - 32B packet header).
pub verified total def desc_update_batch_fits_shm?(write_count: UInt32) -> res: Bool
  requires write_count <= 64_u32
  ensures  (write_count <= 59_u32 ==> res == true)
  ensures  (write_count >= 60_u32 ==> res == false)

  4_u32 + write_count * 68_u32 + 4_u32 <= 4064_u32
end

static mut G_SHADER_COMPILER_HOOK: RawPtr = Ffi.null
static mut G_SHADER_COMPILER_TYPED_HOOK: RawPtr = Ffi.null

pub trusted def register_shader_compiler_hook!(pfn_compile_sm4: RawPtr)
  trusted(reason: "register freestanding DXBC SM4/SM5 -> SPIR-V compiler callback") do
    G_SHADER_COMPILER_HOOK = pfn_compile_sm4
  end
end

pub trusted def register_shader_compiler_typed_hook!(pfn_compile_typed: RawPtr)
  trusted(reason: "register freestanding typed DXBC SM4/SM5 -> SPIR-V compiler callback") do
    G_SHADER_COMPILER_TYPED_HOOK = pfn_compile_typed
  end
end

pub trusted def invoke_shader_compiler_hook(
  p_code: RawPtr,
  p_sigs: RawPtr,
  stage: UInt32,
  p_out_spv_ptr: RawPtr,
  p_out_spv_len: RawPtr,
  p_out_hash32: RawPtr
) -> Int32
  fp = trusted(reason: "read registered DXBC SM4/SM5 -> SPIR-V compiler hook") do
    G_SHADER_COMPILER_HOOK
  end
  return 0_i32 if Ffi.null?(fp)
  trusted(reason: "invoke registered DXBC SM4/SM5 -> SPIR-V compiler hook") do
    Ffi.call_system[Int32](fp, p_code, p_sigs, stage, p_out_spv_ptr, p_out_spv_len, p_out_hash32)
  end
end

pub trusted def invoke_shader_compiler_typed_hook(
  p_code: RawPtr,
  p_sigs: RawPtr,
  stage: UInt32,
  sint_in_mask: UInt32,
  uint_in_mask: UInt32,
  p_out_spv_ptr: RawPtr,
  p_out_spv_len: RawPtr,
  p_out_hash32: RawPtr
) -> Int32
  tfp = trusted(reason: "read registered typed DXBC SM4/SM5 -> SPIR-V compiler hook") do
    G_SHADER_COMPILER_TYPED_HOOK
  end
  if !Ffi.null?(tfp)
    mut req = u_hcmd.ShaderCompileTypedReq.new(
      p_code: p_code, p_sigs: p_sigs, stage: stage,
      sint_in_mask: sint_in_mask, uint_in_mask: uint_in_mask, _pad: 0_u32,
      p_out_spv_ptr: p_out_spv_ptr, p_out_spv_len: p_out_spv_len, p_out_hash32: p_out_hash32
    )
    return trusted(reason: "invoke registered typed DXBC SM4/SM5 -> SPIR-V compiler hook") do
      Ffi.call_system[Int32](tfp, Mem.addr_of(req))
    end
  end
  return 0_i32 if sint_in_mask != 0_u32 || uint_in_mask != 0_u32
  invoke_shader_compiler_hook(p_code, p_sigs, stage, p_out_spv_ptr, p_out_spv_len, p_out_hash32)
end

# Query lifecycle states
pub const QUERY_IDLE: UInt32 = 0_u32
pub const QUERY_ACTIVE: UInt32 = 1_u32
pub const QUERY_ENDED: UInt32 = 2_u32
pub const QUERY_AVAILABLE: UInt32 = 3_u32

# D3D11 primitive topology constants (incl. 1..32 control point patchlists)
pub const TOPO_UNDEFINED: UInt32 = 0_u32
pub const TOPO_POINTLIST: UInt32 = 1_u32
pub const TOPO_LINELIST: UInt32 = 2_u32
pub const TOPO_LINESTRIP: UInt32 = 3_u32
pub const TOPO_TRIANGLELIST: UInt32 = 4_u32
pub const TOPO_TRIANGLESTRIP: UInt32 = 5_u32
pub const TOPO_1_CONTROL_POINT_PATCHLIST: UInt32 = 33_u32
pub const TOPO_32_CONTROL_POINT_PATCHLIST: UInt32 = 64_u32

# ============================================================================
# 2. Formally Verified Pipeline, Descriptor, Query & Rotation Invariants
# ============================================================================

# Matches RFC-0003 §1.2 DxbcGfx (<= 3 sets) / DxbcCs (1 set) strictly!
pub verified total def umd11_stage_descriptor_set(stage: UInt32) -> res: UInt32
  requires stage <= 5_u32
  ensures  res < 4_u32
  ensures  (stage == 0_u32 || stage == 5_u32 ==> res == 0_u32)
  ensures  (stage == 1_u32 ==> res == 1_u32)
  ensures  (stage >= 2_u32 && stage <= 4_u32 ==> res == 2_u32)

  if stage == STAGE_PS || stage == STAGE_CS
    0_u32
  elsif stage == STAGE_VS
    1_u32
  else
    2_u32
  end
end

pub verified total def binding_range_clamp(start_slot: UInt32, count: UInt32, max_slots: UInt32) -> res: UInt32
  requires max_slots <= 128_u32
  requires start_slot <= 256_u32 && count <= 256_u32
  ensures  (start_slot >= max_slots ==> res == 0_u32)
  ensures  (start_slot < max_slots ==> start_slot + res <= max_slots)
  ensures  res <= count

  return 0_u32 if start_slot >= max_slots
  avail = max_slots - start_slot
  if count <= avail then count else avail end
end

pub verified total def query_transition_valid?(from_st: UInt32, to_st: UInt32) -> res: Bool
  ensures (from_st > 3_u32 || to_st > 3_u32 ==> res == false)
  ensures (from_st == 0_u32 && to_st == 3_u32 ==> res == false)

  return false if from_st > 3_u32 || to_st > 3_u32
  if from_st == QUERY_IDLE
    to_st == QUERY_ACTIVE || to_st == QUERY_ENDED
  elsif from_st == QUERY_ACTIVE
    to_st == QUERY_ENDED
  elsif from_st == QUERY_ENDED
    to_st == QUERY_AVAILABLE || to_st == QUERY_ACTIVE
  else
    to_st == QUERY_ACTIVE || to_st == QUERY_ENDED || to_st == QUERY_AVAILABLE
  end
end

# Patch topology -> control point count (0 if non-patch, 1..32 for PATCHLIST).
pub verified total def topology_patch_control_points(topo: UInt32) -> res: UInt32
  ensures (topo < 33_u32 || topo > 64_u32 ==> res == 0_u32)
  ensures (topo >= 33_u32 && topo <= 64_u32 ==> res >= 1_u32 && res <= 32_u32)

  if topo >= TOPO_1_CONTROL_POINT_PATCHLIST && topo <= TOPO_32_CONTROL_POINT_PATCHLIST
    topo - 32_u32
  else
    0_u32
  end
end

# Cyclic rotation index for DXGI RotateResourceIdentities: (i + 1) % n is a bijection on [0, n).
pub verified total def rotate_next_index(idx: UInt32, count: UInt32) -> res: UInt32
  requires count >= 2_u32 && count <= 16_u32
  requires idx < count
  ensures  res < count
  ensures  res != idx

  if idx + 1_u32 == count then 0_u32 else idx + 1_u32 end
end

# Verifies ForcedSampleCount legal values (0 = disabled, or 1, 4, 8, 16 for UAV-only rendering).
pub verified total def forced_sample_count_valid?(n: UInt32) -> res: Bool
  ensures (n == 0_u32 || n == 1_u32 || n == 4_u32 || n == 8_u32 || n == 16_u32 ==> res == true)

  n == 0_u32 || n == 1_u32 || n == 4_u32 || n == 8_u32 || n == 16_u32
end

# Verifies ASCII case-insensitive byte equality for UmdAllowList matching.
pub verified total def ascii_lower_byte(b: UInt8) -> res: UInt8
  ensures (b >= 65_u8 && b <= 90_u8 ==> res == b + 32_u8)
  ensures ((b < 65_u8 || b > 90_u8) ==> res == b)

  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

# Maps D3D11 primitive topology -> Vulkan VkPrimitiveTopology.
pub verified total def d3d11_topology_to_vk(topo: UInt32) -> res: Int32
  ensures res >= 0_i32 && res <= 4_i32

  if topo == TOPO_POINTLIST
    cc_gw.VK_PRIMITIVE_TOPOLOGY_POINT_LIST
  elsif topo == TOPO_LINELIST
    cc_gw.VK_PRIMITIVE_TOPOLOGY_LINE_LIST
  elsif topo == TOPO_LINESTRIP
    cc_gw.VK_PRIMITIVE_TOPOLOGY_LINE_STRIP
  elsif topo == TOPO_TRIANGLESTRIP
    cc_gw.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP
  else
    cc_gw.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
  end
end

# Maps D3D10_DDI_BLEND (1..19) -> VkBlendFactor (0..18).
pub verified total def d3d11_blend_factor_to_vk(bf: UInt32) -> res: UInt32
  ensures res <= 18_u32

  if bf == 1_u32
    0_u32
  else
    if bf == 2_u32
      1_u32
    else
      if bf == 3_u32
        2_u32
      else
        if bf == 4_u32
          3_u32
        else
          if bf == 5_u32
            6_u32
          else
            if bf == 6_u32
              7_u32
            else
              if bf == 7_u32
                8_u32
              else
                if bf == 8_u32
                  9_u32
                else
                  if bf == 9_u32
                    4_u32
                  else
                    if bf == 10_u32
                      5_u32
                    else
                      if bf == 11_u32
                        14_u32
                      else
                        if bf == 14_u32
                          10_u32
                        else
                          if bf == 15_u32
                            11_u32
                          else
                            if bf == 16_u32
                              15_u32
                            else
                              if bf == 17_u32
                                16_u32
                              else
                                if bf == 18_u32
                                  17_u32
                                else
                                  if bf == 19_u32
                                    18_u32
                                  else
                                    1_u32
                                  end
                                end
                              end
                            end
                          end
                        end
                      end
                    end
                  end
                end
              end
            end
          end
        end
      end
    end
  end
end

# Maps D3D10_DDI_BLEND_OP (1..5) -> VkBlendOp (0..4).
pub verified total def d3d11_blend_op_to_vk(op: UInt32) -> res: UInt32
  ensures res <= 4_u32

  if op >= 1_u32 && op <= 5_u32
    op - 1_u32
  else
    0_u32
  end
end

# Clamps an MRT render target count to D3D11's architectural maximum (8 simultaneous RTVs).
pub verified total def mrt_clamp_rt_count(raw_cnt: UInt32) -> res: UInt32
  ensures res <= 8_u32
  ensures raw_cnt <= 8_u32 ==> res == raw_cnt
  ensures raw_cnt > 8_u32 ==> res == 8_u32

  if raw_cnt <= 8_u32
    raw_cnt
  else
    8_u32
  end
end

# Resolves which RenderTarget[slot] blend descriptor governs attachment `rt_idx` under D3D11 rules:
# when IndependentBlendEnable == 0, RenderTarget[0] governs all 8 attachments; otherwise RenderTarget[rt_idx].
pub verified total def mrt_effective_blend_slot(rt_idx: UInt32, independent_blend: UInt32) -> res: UInt32
  requires rt_idx < 8_u32
  ensures res < 8_u32
  ensures independent_blend == 0_u32 ==> res == 0_u32
  ensures independent_blend != 0_u32 ==> res == rt_idx

  if independent_blend != 0_u32
    rt_idx
  else
    0_u32
  end
end

# Byte offset of `D3D11_1_DDI_BLEND_DESC.RenderTarget[rt_idx]` (8B header + 8 * 40B entries = 328B).
pub verified total def ddi_blend_rt_desc_offset(rt_idx: UInt32) -> res: UInt64
  requires rt_idx < 8_u32
  ensures res >= 8_u64
  ensures res + 40_u64 <= 328_u64

  8_u64 + rt_idx.to_u64 * 40_u64
end

# Returns true if `img_h` matches any bound render target image in `rt_imgs[0..rt_cnt]`.
pub def img_in_rt_list?(img_h: UInt64, rt_imgs: FixedArray[UInt64, 8], rt_cnt: UInt32) -> Bool
  return false if img_h == 0_u64
  n = mrt_clamp_rt_count(rt_cnt)
  mut i: UInt32 = 0_u32
  while i < n
    return true if rt_imgs[i.to_i64] == img_h
    i += 1_u32
  end
  false
end

# Maps D3D10_DDI_CULL_MODE (1=NONE, 2=FRONT, 3=BACK) -> VkCullModeFlags (0=NONE, 1=FRONT, 2=BACK).
pub verified total def d3d11_cull_mode_to_vk(cull: UInt32) -> res: UInt32
  ensures res <= 2_u32

  if cull == 2_u32
    1_u32
  elsif cull == 3_u32
    2_u32
  else
    0_u32
  end
end

# Maps D3D10_DDI_COMPARISON_FUNC (1=NEVER..8=ALWAYS) -> VkCompareOp (0=NEVER..7=ALWAYS).
pub def d3d11_comparison_func_to_vk(func: UInt32) -> Int32
  if func >= 1_u32 && func <= 8_u32
    (func - 1_u32).to_i32
  else
    1_i32 # VK_COMPARE_OP_LESS
  end
end

# Maps D3D10_DDI_STENCIL_OP (1=KEEP..8=DECR) -> VkStencilOp (0=KEEP..7=DECREMENT_AND_WRAP).
pub def d3d11_stencil_op_to_vk(op: UInt32) -> UInt32
  if op >= 1_u32 && op <= 8_u32
    op - 1_u32
  else
    0_u32 # VK_STENCIL_OP_KEEP
  end
end

pub def dxgi_format_has_stencil?(fmt: UInt32) -> Bool
  fmt == u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT ||
  fmt == u_fmts.DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
  fmt == u_fmts.DXGI_FORMAT_R24G8_TYPELESS ||
  fmt == u_fmts.DXGI_FORMAT_R32G8X24_TYPELESS
end

pub def vk_format_has_stencil?(vk_fmt: UInt32) -> Bool
  vk_fmt == u_fmts.VK_FORMAT_D24_UNORM_S8_UINT ||
  vk_fmt == u_fmts.VK_FORMAT_D32_SFLOAT_S8_UINT
end

# ============================================================================
# 3. UmdAllowList Safe M3->M4 DWM Cutover Gate (`no_alloc`)
# ============================================================================

pub trusted def umd_allowlist_permits_raw?(
  allow_ptr: RawPtr,
  allow_len: UInt64,
  proc_ptr: RawPtr,
  proc_len: UInt64
) -> Bool
  return true if allow_len == 0_u64 || Ffi.null?(allow_ptr)
  return false if proc_len == 0_u64 || Ffi.null?(proc_ptr)
  trusted(reason: "compare ASCII allowlist buffer against current process basename") do
    mut base_start: UInt64 = 0_u64
    mut p: UInt64 = 0_u64
    while p < proc_len
      c = Mem.volatile_read_u8(Ffi.ptr_add(proc_ptr, p))
      if c == 92_u8 || c == 47_u8
        base_start = p + 1_u64
      end
      p += 1_u64
    end
    base_len = proc_len - base_start
    return false if base_len == 0_u64

    mut i: UInt64 = 0_u64
    while i < allow_len
      while i < allow_len
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, i))
        break if ch != 44_u8 && ch != 59_u8 && ch != 32_u8 && ch != 9_u8
        i += 1_u64
      end
      break if i >= allow_len
      tok_start = i
      while i < allow_len
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, i))
        break if ch == 44_u8 || ch == 59_u8
        i += 1_u64
      end
      mut tok_end = i
      while tok_end > tok_start
        ch = Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_end - 1_u64))
        break if ch != 32_u8 && ch != 9_u8
        tok_end -= 1_u64
      end
      tok_len = tok_end - tok_start
      if tok_len == 1_u64 && Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_start)) == 42_u8
        return true
      end
      if tok_len == base_len
        mut eq = true
        mut k: UInt64 = 0_u64
        while k < tok_len
          a = ascii_lower_byte(Mem.volatile_read_u8(Ffi.ptr_add(allow_ptr, tok_start + k)))
          b = ascii_lower_byte(Mem.volatile_read_u8(Ffi.ptr_add(proc_ptr, base_start + k)))
          if a != b
            eq = false
            break
          end
          k += 1_u64
        end
        return true if eq
      end
    end
    false
  end
end

pub def umd_allowlist_permits?(allowlist: StrView, proc_path: StrView) -> Bool
  alen = allowlist.size
  return true if alen == 0_u64
  plen = proc_path.size
  mut base_start: UInt64 = 0_u64
  mut p: UInt64 = 0_u64
  while p < plen
    c = proc_path.byte_at(p)
    if c == 92_u8 || c == 47_u8
      base_start = p + 1_u64
    end
    p += 1_u64
  end
  base_len = plen - base_start
  return false if base_len == 0_u64

  mut i: UInt64 = 0_u64
  while i < alen
    while i < alen
      ch = allowlist.byte_at(i)
      break if ch != 44_u8 && ch != 59_u8 && ch != 32_u8 && ch != 9_u8
      i += 1_u64
    end
    break if i >= alen
    tok_start = i
    while i < alen
      ch = allowlist.byte_at(i)
      break if ch == 44_u8 || ch == 59_u8
      i += 1_u64
    end
    mut tok_end = i
    while tok_end > tok_start
      ch = allowlist.byte_at(tok_end - 1_u64)
      break if ch != 32_u8 && ch != 9_u8
      tok_end -= 1_u64
    end
    tok_len = tok_end - tok_start
    if tok_len == 1_u64 && allowlist.byte_at(tok_start) == 42_u8
      return true
    end
    if tok_len == base_len
      mut eq = true
      mut k: UInt64 = 0_u64
      while k < tok_len
        a = ascii_lower_byte(allowlist.byte_at(tok_start + k))
        b = ascii_lower_byte(proc_path.byte_at(base_start + k))
        if a != b
          eq = false
          break
        end
        k += 1_u64
      end
      return true if eq
    end
  end
  false
end

# ============================================================================
# 4. Negative-Height Viewport Y-Flip Conversion (D3D11 -> Vulkan 1.3 Parity)
# ============================================================================

#[repr(C)]
pub struct VkViewportC
  x: Float32
  y: Float32
  width: Float32
  height: Float32
  min_depth: Float32
  max_depth: Float32
end

# Applies VK_KHR_maintenance1 / Vulkan 1.1+ negative viewport height so VS never negates Y!
pub def d3d11_viewport_to_vk(vp: u_ddi.D3d10DdiViewport) -> VkViewportC
  VkViewportC.new(
    x: vp.TopLeftX,
    y: vp.TopLeftY + vp.Height,
    width: vp.Width,
    height: 0.0_f32 - vp.Height,
    min_depth: vp.MinDepth,
    max_depth: vp.MaxDepth
  )
end

# ============================================================================
# 5. Core Driver Objects (`#[repr(C)]`, `no_alloc`, Real Vulkan GPU Handles!)
# ============================================================================

pub const UMD11_ADAPTER_MAGIC: UInt32 = 0x31414C48_u32  # 'HLA1'
pub const UMD11_DEVICE_MAGIC: UInt32 = 0x31444C48_u32   # 'HLD1'
pub const UMD11_RESOURCE_MAGIC: UInt32 = 0x31524C48_u32 # 'HLR1'
pub const UMD11_VIEW_MAGIC: UInt32 = 0x31564C48_u32     # 'HLV1'
pub const UMD11_SHADER_MAGIC: UInt32 = 0x31534C48_u32   # 'HLS1'
pub const UMD11_QUERY_MAGIC: UInt32 = 0x31514C48_u32    # 'HLQ1'
pub const UMD11_CMDLIST_MAGIC: UInt32 = 0x31434C48_u32  # 'HLC1'
pub const UMD11_CTXSTATE_MAGIC: UInt32 = 0x31584C48_u32 # 'HLX1'

#[repr(C)]
pub struct Umd11Adapter
  magic: UInt32
  iface_version: UInt32
  build_version: UInt32
  flags: UInt32
  h_rt_adapter: RawPtr
  p_adapter_callbacks: RawPtr
  shm_total_size: UInt64
  next_context_id: UInt32
  active_devices: UInt32
end

#[repr(C)]
pub struct Umd11Resource
  magic: UInt32
  dimension: UInt32
  usage: UInt32
  bind_flags: UInt32
  map_flags: UInt32
  misc_flags: UInt32
  dxgi_format: UInt32
  vk_format: UInt32
  width: UInt32
  height: UInt32
  depth_or_layers: UInt32
  mip_levels: UInt32
  sample_count: UInt32
  row_pitch: UInt32
  slice_pitch: UInt32
  min_lod_bits: UInt32
  priority: UInt32
  offered: UInt32
  staging_busy: UInt32
  a8_swizzle: UInt32
  is_buffer: UInt32         # 1 if host Vulkan object is VkBuffer (Buffer OR STAGING texture)
  is_staging: UInt32        # 1 if D3D10_DDI_USAGE_STAGING
  is_host_visible: UInt32   # 1 if VkDeviceMemory is HOST_VISIBLE
  vk_layout: UInt32         # Current VkImageLayout on host GPU
  vk_buf_h: UInt64          # Real host VkBuffer handle
  vk_img_h: UInt64          # Real host VkImage handle
  vk_mem_h: UInt64          # Real host VkDeviceMemory handle
  host_handle: UInt64
  global_surf_id: UInt64
  h_rt_resource: RawPtr     # D3D11 runtime resource handle (for pfnAllocateCb / pfnDeallocateCb)
  d3dkmt_alloc_handle: UInt32
  h_km_resource: UInt32     # Kernel-mode resource handle from pfnAllocateCb / OpenResource
  has_kmd_alloc: UInt32     # 1 iff d3dkmt_alloc_handle is a real dxgkrnl D3DKMT_HANDLE
  is_opened_res: UInt32     # 1 iff opened via ddi_open_resource
  keyed_mutex_sync_id_lo: UInt32
  keyed_mutex_sync_id_hi: UInt32
  dynamic_ring_off_lo: UInt32
  dynamic_ring_off_hi: UInt32
  allocation_size: UInt64
  vk_mem_size: UInt64
  map_cpu_ptr: RawPtr       # Temporary Map() bounce buffer (NULL when unmapped; ZERO shadow FB!)
  map_cpu_size: UInt64
  map_mode: UInt32
  byte_stride: UInt32       # StructuredBuffer / RWStructuredBuffer element byte stride
  dyn_shadow_ptr: RawPtr    # Bug H1: persistent CPU shadow for USAGE_DYNAMIC buffers (eliminates NOOVERWRITE readbacks!)
  dyn_clean_ptr: RawPtr     # Bug H1: last-uploaded snapshot for dirty-span diff on Unmap
  dyn_shadow_size: UInt64
  dyn_shadow_valid: UInt32
  _pad_dyn: UInt32
end

#[repr(C)]
pub struct Umd11View
  magic: UInt32
  view_kind: UInt32        # 1=RTV, 2=SRV, 3=DSV, 4=UAV
  dxgi_format: UInt32
  vk_format: UInt32
  first_mip: UInt32
  mip_count: UInt32
  first_slice: UInt32
  slice_count: UInt32
  plane_slice: UInt32      # 0=Y/color, 1=UV (NV12/P010 planar views!)
  uav_flags: UInt32        # bit0=RAW, bit1=APPEND, bit2=COUNTER
  host_view_handle: UInt64 # Real host VkImageView handle when GPU-backed
  bound_vk_img_h: UInt64   # Resource vk_img_h this VkImageView was created for (detects RotateResourceIdentities!)
  counter_buf_handle: UInt64
  resource_ptr: RawPtr
end

#[repr(C)]
pub struct Umd11Shader
  magic: UInt32
  stage: UInt32            # STAGE_PS..STAGE_CS
  spirv_len: UInt32
  has_stream_out: UInt32
  patch_control_points: UInt32
  used_set_mask: UInt32
  host_module_handle: UInt64 # Real host VkShaderModule handle (0x0181 CAS / 0x0180 upload)
  blake3_hash: FixedArray[UInt8, 32]
  raw_code_ptr: RawPtr       # Cloned VS SM4/SM5 bytecode for InputLayout-typed integer ISGN recompilation
  raw_in_sigs_ptr: RawPtr    # Cloned D3D11_1DDIARG_SIGNATURE_ENTRY2[raw_in_sigs_cnt] (20B/entry)
  raw_out_sigs_ptr: RawPtr   # Cloned D3D11_1DDIARG_SIGNATURE_ENTRY2[raw_out_sigs_cnt] (20B/entry)
  raw_code_bytes: UInt32
  raw_in_sigs_cnt: UInt32
  raw_out_sigs_cnt: UInt32
  alt_sint_mask: UInt32      # SINT32 input register mask baked into alt_module_handle
  alt_uint_mask: UInt32      # UINT32 input register mask baked into alt_module_handle
  texel_buf_srv_mask: UInt32 # Bitmask of SRV slots t0..t15 declared as Buffer<T> (UNIFORM_TEXEL_BUFFER)
  ssbo_srv_mask: UInt32      # Bitmask of SRV slots t0..t15 declared as ByteAddressBuffer/StructuredBuffer (STORAGE_BUFFER)
  uav_img_mask: UInt32       # Bitmask of UAV slots u0..u7 declared as RWTexture* (STORAGE_IMAGE; 0=STORAGE_BUFFER)
  _pad_cs_sh: UInt32
  alt_module_handle: UInt64  # Cached typed VkShaderModule for Direct2D/DirectWrite integer vertex attributes
  compute_pipe_h: UInt64     # Cached VkPipeline for STAGE_CS
  compute_pl_h: UInt64       # Matching VkPipelineLayout for compute_pipe_h
end

#[repr(C)]
pub struct Umd11VertexElem
  input_slot: UInt32
  byte_offset: UInt32
  vk_format: UInt32
  input_slot_class: UInt32 # 0=PER_VERTEX, 1=PER_INSTANCE
  step_rate: UInt32
  input_register: UInt32   # SPIR-V input Location
end

#[repr(C)]
pub struct Umd11InputLayout
  magic: UInt32
  elem_count: UInt32
  stride_hint: UInt32
  layout_hash: UInt32
  elems: FixedArray[Umd11VertexElem, 16]
end

#[repr(C)]
pub struct Umd11RtBlendDesc
  blend_enable: UInt32
  logic_op_enable: UInt32
  src_color: UInt32
  dst_color: UInt32
  color_op: UInt32
  src_alpha: UInt32
  dst_alpha: UInt32
  alpha_op: UInt32
  write_mask: UInt32
end

#[repr(C)]
pub struct Umd11BlendState
  magic: UInt32
  alpha_to_coverage: UInt32
  independent_blend: UInt32
  logic_op_enable: UInt32
  rt0_blend_enable: UInt32
  rt0_write_mask: UInt32
  rt0_src_color: UInt32
  rt0_dst_color: UInt32
  rt0_color_op: UInt32
  rt0_src_alpha: UInt32
  rt0_dst_alpha: UInt32
  rt0_alpha_op: UInt32
  rts: FixedArray[Umd11RtBlendDesc, 8]
end

#[repr(C)]
pub struct Umd11DepthStencilState
  magic: UInt32
  depth_enable: UInt32
  depth_write_mask: UInt32
  depth_func: UInt32
  stencil_enable: UInt32
  front_enable: UInt32
  back_enable: UInt32
  stencil_read_mask: UInt32
  stencil_write_mask: UInt32
  front_fail_op: UInt32
  front_depth_fail_op: UInt32
  front_pass_op: UInt32
  front_func: UInt32
  back_fail_op: UInt32
  back_depth_fail_op: UInt32
  back_pass_op: UInt32
  back_func: UInt32
  state_hash: UInt32
end

#[repr(C)]
pub struct Umd11RasterizerState
  magic: UInt32
  fill_mode: UInt32
  cull_mode: UInt32
  front_ccw: UInt32
  depth_clip_enable: UInt32
  scissor_enable: UInt32
  multisample_enable: UInt32
  forced_sample_count: UInt32
  conservative_raster_mode: UInt32
end

#[repr(C)]
pub struct Umd11SamplerState
  magic: UInt32
  filter: UInt32
  addr_u: UInt32
  addr_v: UInt32
  addr_w: UInt32
  max_anisotropy: UInt32
  comparison_func: UInt32
  host_sampler_handle: UInt64
end

#[repr(C)]
pub struct Umd11Query
  magic: UInt32
  query_type: UInt32
  state: UInt32
  misc_flags: UInt32
  submit_fence: UInt64
  result_u64_0: UInt64
  result_u64_1: UInt64
  host_pool_handle: UInt64
  query_index: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct Umd11CommandList
  magic: UInt32
  abandoned: UInt32
  executed_count: UInt32
  _pad: UInt32
  batch: u_hcmd.InlineHcmdBatch
end

#[repr(C)]
pub struct Umd11PipeCacheEntry
  vs_h: UInt64
  ps_h: UInt64
  gs_h: UInt64
  hs_h: UInt64
  ds_h: UInt64
  pl_h: UInt64
  il_hash: UInt32
  rt_count: UInt32
  rt_fmts: FixedArray[UInt32, 8]
  dsv_vk_fmt: UInt32
  topology: UInt32
  vb0_stride: UInt32
  rast_key: UInt32
  blend_keys: FixedArray[UInt32, 8]
  ds_key: UInt32
  a8_mask: UInt32
  vk_pipe_h: UInt64
end

#[repr(C)]
pub struct TbufDescVariant
  tbuf_mask: UInt32
  _pad: UInt32
  dsl_h: UInt64
  ds_ps_h: UInt64
  ds_vs_h: UInt64
  ds_ps_handles: FixedArray[UInt64, 46]
  ds_vs_handles: FixedArray[UInt64, 46]
  ds_ps_cb_off: FixedArray[UInt64, 14]
  ds_vs_cb_off: FixedArray[UInt64, 14]
  ds_ps_cb_rng: FixedArray[UInt64, 14]
  ds_vs_cb_rng: FixedArray[UInt64, 14]
end

#[repr(C)]
pub struct TbufPipeLayoutEntry
  ps_tbuf_mask: UInt32
  vs_tbuf_mask: UInt32
  pl_h: UInt64
end

#[repr(C)]
pub struct CsDescVariant
  tbuf_mask: UInt32
  ssbo_srv_mask: UInt32
  uav_img_mask: UInt32
  _pad: UInt32
  dsl_h: UInt64
  pl_h: UInt64
  ds_h: UInt64
end

#[repr(C)]
pub struct StageBindings
  shader: RawPtr
  cb_handles: FixedArray[RawPtr, 14]
  cb_first_const: FixedArray[UInt32, 14]
  cb_num_const: FixedArray[UInt32, 14]
  samplers: FixedArray[RawPtr, 16]
  srvs: FixedArray[RawPtr, 16]
  srv_bound_count: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct Umd11ContextState
  magic: UInt32
  is_deferred: UInt32
  topology: UInt32
  index_format: UInt32
  index_offset: UInt32
  viewport_count: UInt32
  scissor_count: UInt32
  rtv_count: UInt32
  uav_start_slot: UInt32
  uav_count: UInt32
  so_target_count: UInt32
  stencil_ref: UInt32
  sample_mask: UInt32
  predicate_value: UInt32
  text_filter_w: UInt32
  text_filter_h: UInt32
  blend_factor: FixedArray[Float32, 4]
  input_layout: RawPtr
  index_buffer: RawPtr
  blend_state: RawPtr
  ds_state: RawPtr
  rast_state: RawPtr
  dsv: RawPtr
  predicate_query: RawPtr
  rtvs: FixedArray[RawPtr, 8]
  uavs: FixedArray[RawPtr, 8]
  so_targets: FixedArray[RawPtr, 4]
  so_offsets: FixedArray[UInt32, 4]
  vb_handles: FixedArray[RawPtr, 16]
  vb_strides: FixedArray[UInt32, 16]
  vb_offsets: FixedArray[UInt32, 16]
  viewports: FixedArray[VkViewportC, 16]
  scissors: FixedArray[u_ddi.RectC, 16]
  vs: StageBindings
  ps: StageBindings
  gs: StageBindings
  hs: StageBindings
  ds: StageBindings
  cs: StageBindings
end

#[repr(C)]
pub struct Umd11DeviceContextState
  magic: UInt32
  feature_level: UInt32
  saved_topology: UInt32
  saved_stencil_ref: UInt32
  saved_sample_mask: UInt32
  _pad: UInt32
  saved_vs: RawPtr
  saved_ps: RawPtr
  saved_gs: RawPtr
  saved_hs: RawPtr
  saved_ds: RawPtr
  saved_cs: RawPtr
  saved_input_layout: RawPtr
  saved_blend: RawPtr
  saved_ds_state: RawPtr
  saved_rast: RawPtr
end

#[repr(C)]
pub struct Umd11Device
  magic: UInt32
  iface_version: UInt32
  build_version: UInt32
  create_flags: UInt32
  context_id: UInt32
  sync_slot: UInt32
  last_hr: Int32
  marker_mode: UInt32
  adapter_ptr: RawPtr
  h_rt_device: RawPtr
  h_rt_core_layer: RawPtr
  p_kt_callbacks: RawPtr
  p_um_callbacks: RawPtr
  p_dxgi_callbacks: RawPtr
  h_kmd_context: RawPtr
  host_timeline_sem_id: UInt64
  timeline_value: UInt64
  completed_fence: UInt64
  next_host_handle: UInt64
  next_global_surf_id: UInt64
  draw_count: UInt64
  dispatch_count: UInt64
  present_count: UInt64
  flush_count: UInt64
  shm_attached: UInt32
  shm_packets_pushed: UInt32
  gpu_ready: UInt32
  pipe_cache_count: UInt32
  vk_pipe_layout: UInt64
  vk_dsl_stage: UInt64
  vk_desc_pool: UInt64
  vk_ds_ps: UInt64
  vk_ds_vs: UInt64
  vk_ds_ps_ring: FixedArray[UInt64, 8]
  vk_ds_vs_ring: FixedArray[UInt64, 8]
  ds_ps_ring_idx: UInt32
  ds_vs_ring_idx: UInt32
  ds_ps_ring_used: UInt32
  ds_vs_ring_used: UInt32
  vk_dummy_ubo_buf: UInt64
  vk_dummy_ubo_mem: UInt64
  vk_dummy_img: UInt64
  vk_dummy_img_mem: UInt64
  vk_dummy_iv: UInt64
  vk_dummy_bv: UInt64
  vk_dummy_sampler: UInt64
  vk_submit_fence: UInt64
  vk_fence_epoch: UInt64
  hcmd_buf_ptr: RawPtr
  hcmd_buf_cap: UInt64
  rpc_lock: Int32
  hcmd_lock: Int32
  tbuf_variant_count: UInt32
  tbuf_pl_count: UInt32
  ds_ps_handles: FixedArray[UInt64, 46]
  ds_vs_handles: FixedArray[UInt64, 46]
  ds_ps_cb_off: FixedArray[UInt64, 14]
  ds_vs_cb_off: FixedArray[UInt64, 14]
  ds_ps_cb_rng: FixedArray[UInt64, 14]
  ds_vs_cb_rng: FixedArray[UInt64, 14]
  tbuf_variants: FixedArray[TbufDescVariant, 4]
  tbuf_pipe_layouts: FixedArray[TbufPipeLayoutEntry, 4]
  vk_cs_desc_pool: UInt64
  vk_dummy_stor_img: UInt64
  vk_dummy_stor_img_mem: UInt64
  vk_dummy_stor_iv: UInt64
  cs_variant_count: UInt32
  _pad_cs_dev: UInt32
  cs_variants: FixedArray[CsDescVariant, 8]
  shm_tr: cc_tr.WinShmTransport
  gpu_cli: cc_gpu.VkGpuClient
  hcmd_rec: cc_vk.HcmdRecorder
  pipe_cache: FixedArray[Umd11PipeCacheEntry, 64]
  last_dma_token: u_ddi.HeliosDmaPrivateData
  dyn_ring: u_ring.DynamicStagingRing
  hcmd_batch: u_hcmd.InlineHcmdBatch
  ctx: Umd11ContextState
end

pub def empty_stage_bindings -> StageBindings
  StageBindings.new(
    shader: Ffi.null,
    cb_handles: FixedArray.filled(Ffi.null),
    cb_first_const: FixedArray.filled(0_u32),
    cb_num_const: FixedArray.filled(0_u32),
    samplers: FixedArray.filled(Ffi.null),
    srvs: FixedArray.filled(Ffi.null),
    srv_bound_count: 0_u32,
    _pad: 0_u32
  )
end

pub def empty_context_state(is_deferred: Bool) -> Umd11ContextState
  zero_vp = VkViewportC.new(x: 0.0_f32, y: 0.0_f32, width: 0.0_f32, height: 0.0_f32, min_depth: 0.0_f32, max_depth: 1.0_f32)
  zero_rc = u_ddi.RectC.new(left: 0_i32, top: 0_i32, right: 0_i32, bottom: 0_i32)
  Umd11ContextState.new(
    magic: UMD11_CTXSTATE_MAGIC,
    is_deferred: if is_deferred then 1_u32 else 0_u32 end,
    topology: TOPO_UNDEFINED,
    index_format: 0_u32,
    index_offset: 0_u32,
    viewport_count: 0_u32,
    scissor_count: 0_u32,
    rtv_count: 0_u32,
    uav_start_slot: 0_u32,
    uav_count: 0_u32,
    so_target_count: 0_u32,
    stencil_ref: 0_u32,
    sample_mask: 0xFFFF_FFFF_u32,
    predicate_value: 0_u32,
    text_filter_w: 1_u32,
    text_filter_h: 1_u32,
    blend_factor: FixedArray.filled(0.0_f32),
    input_layout: Ffi.null,
    index_buffer: Ffi.null,
    blend_state: Ffi.null,
    ds_state: Ffi.null,
    rast_state: Ffi.null,
    dsv: Ffi.null,
    predicate_query: Ffi.null,
    rtvs: FixedArray.filled(Ffi.null),
    uavs: FixedArray.filled(Ffi.null),
    so_targets: FixedArray.filled(Ffi.null),
    so_offsets: FixedArray.filled(0_u32),
    vb_handles: FixedArray.filled(Ffi.null),
    vb_strides: FixedArray.filled(0_u32),
    vb_offsets: FixedArray.filled(0_u32),
    viewports: FixedArray.filled(zero_vp),
    scissors: FixedArray.filled(zero_rc),
    vs: empty_stage_bindings,
    ps: empty_stage_bindings,
    gs: empty_stage_bindings,
    hs: empty_stage_bindings,
    ds: empty_stage_bindings,
    cs: empty_stage_bindings
  )
end

# ============================================================================
# 6. Real Host-GPU VkGpuClient & HcmdRecorder Helpers (`no_alloc`)
# ============================================================================

pub trusted def device_gpu_ready?(dev_ptr: RawPtr) -> Bool
  return false if Ffi.null?(dev_ptr)
  u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :gpu_ready]()) != 0_u32
end

def empty_win_shm_transport -> cc_tr.WinShmTransport
  cc_tr.WinShmTransport.empty
end

pub trusted def device_rpc_lock_addr(dev_ptr: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr)
  cc_heap.fs_ptr_to_u64(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :rpc_lock]()))
end

trusted def device_hcmd_lock_acquire!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  addr = cc_heap.fs_ptr_to_u64(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_lock]()))
  mut spins: UInt32 = 0_u32
  while true
    if Atomic.load_i32_relaxed(addr) == 0_i32 && Atomic.cas_i32(addr, 0_i32, 1_i32)
      return
    end
    spins += 1_u32
    if spins < 64_u32
      Cpu.spin_hint
    else
      cc_heap.win_thread_yield!
    end
  end
end

trusted def device_hcmd_lock_release!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  addr = cc_heap.fs_ptr_to_u64(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_lock]()))
  Atomic.store_i32_release(addr, 0_i32)
end

pub trusted def device_load_gpu_cli(dev_ptr: RawPtr) -> cc_gpu.VkGpuClient
  mut cli = cc_gpu.VkGpuClient.create(empty_win_shm_transport, 1_u8)
  u_hcmd.mem_copy!(
    Mem.addr_of(cli),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :gpu_cli]()),
    Mem.size_of[cc_gpu.VkGpuClient]()
  )
  cli
end

pub trusted def device_store_gpu_cli!(dev_ptr: RawPtr, cli: cc_gpu.VkGpuClient)
  mut c = cli
  u_hcmd.mem_copy!(
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :gpu_cli]()),
    Mem.addr_of(c),
    Mem.size_of[cc_gpu.VkGpuClient]()
  )
end

# Inline-safe chunk size (3 KiB) when WoW64 SHM views lack mapped G2H/H2G BulkArena (`cap == 0`).
pub const WOW64_INLINE_IO_CHUNK: UInt64 = 3072_u64
# BulkArena-safe max single RPC chunk (256 KiB) so payload + 20B G2H / 8B H2G RPC header
# NEVER exceeds 1 MiB BulkArena slots (fixes `BulkArena H2G spill failed len=1048584; quarantining q=14`!).
pub const BULK_SAFE_IO_CHUNK: UInt64 = 262_144_u64

pub verified total def gpu_io_chunk_len(remaining: UInt64, max_chunk: UInt64) -> res: UInt64
  requires remaining > 0_u64
  requires max_chunk > 0_u64
  ensures  res > 0_u64
  ensures  res <= remaining
  ensures  res <= max_chunk

  if remaining > max_chunk then max_chunk else remaining end
end

pub verified total def effective_gpu_io_chunk_limit(arena_cap: UInt64) -> res: UInt64
  ensures res >= 3072_u64
  ensures res <= 262_144_u64
  ensures (arena_cap > 65536_u64 ==> res + 64_u64 <= arena_cap / 2_u64)

  if arena_cap > 65536_u64
    half = arena_cap / 2_u64 - 64_u64
    if half > BULK_SAFE_IO_CHUNK then BULK_SAFE_IO_CHUNK else half end
  else
    WOW64_INLINE_IO_CHUNK
  end
end

pub trusted def gpu_write_memory_chunked!(
  mut cli: cc_gpu.VkGpuClient,
  mem_h: UInt64,
  offset: UInt64,
  data_ptr: RawPtr,
  byte_len: UInt64
) -> Int32
  return cc_gw.VK_SUCCESS if byte_len == 0_u64
  return cc_gw.VK_ERROR_UNKNOWN if mem_h == 0_u64 || Ffi.null?(data_ptr)
  max_chunk = effective_gpu_io_chunk_limit(cli.tr.g2h_cap)
  if byte_len <= max_chunk
    return cli.write_memory_range!(mem_h, offset, data_ptr, byte_len)
  end
  mut pos: UInt64 = 0_u64
  mut rc = cc_gw.VK_SUCCESS
  while pos < byte_len
    chunk = gpu_io_chunk_len(byte_len - pos, max_chunk)
    rc = cli.write_memory_range!(mem_h, offset + pos, Ffi.ptr_add(data_ptr, pos.to_i64), chunk)
    break if rc != cc_gw.VK_SUCCESS
    pos += chunk
  end
  rc
end

pub trusted def gpu_read_memory_chunked!(
  mut cli: cc_gpu.VkGpuClient,
  mem_h: UInt64,
  offset: UInt64,
  out_ptr: RawPtr,
  byte_len: UInt64
) -> Int32
  return cc_gw.VK_SUCCESS if byte_len == 0_u64
  return cc_gw.VK_ERROR_UNKNOWN if mem_h == 0_u64 || Ffi.null?(out_ptr)
  max_chunk = effective_gpu_io_chunk_limit(cli.tr.h2g_cap)
  if byte_len <= max_chunk
    return cli.read_memory_range!(mem_h, offset, out_ptr, byte_len)
  end
  mut pos: UInt64 = 0_u64
  mut rc = cc_gw.VK_SUCCESS
  while pos < byte_len
    chunk = gpu_io_chunk_len(byte_len - pos, max_chunk)
    rc = cli.read_memory_range!(mem_h, offset + pos, Ffi.ptr_add(out_ptr, pos.to_i64), chunk)
    break if rc != cc_gw.VK_SUCCESS
    pos += chunk
  end
  rc
end

pub trusted def device_load_hcmd_rec(dev_ptr: RawPtr) -> cc_vk.HcmdRecorder
  mut rec = cc_vk.HcmdRecorder.create(Ffi.null, 0_u64, false)
  u_hcmd.mem_copy!(
    Mem.addr_of(rec),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_rec]()),
    Mem.size_of[cc_vk.HcmdRecorder]()
  )
  rec
end

pub trusted def device_store_hcmd_rec!(dev_ptr: RawPtr, rec: cc_vk.HcmdRecorder)
  mut r = rec
  u_hcmd.mem_copy!(
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_rec]()),
    Mem.addr_of(r),
    Mem.size_of[cc_vk.HcmdRecorder]()
  )
end

trusted def write_desc_buf_entry!(
  mut w: cc_gw.WireBuf,
  dst_set: UInt64,
  binding: UInt32,
  buf_h: UInt64,
  off: UInt64,
  rng: UInt64
)
  w.write_u64!(dst_set)
  w.write_u32!(binding)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_i32!(VK_DESC_TYPE_UNIFORM_BUFFER)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_u64!(buf_h)
  w.write_u64!(off)
  w.write_u64!(rng)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
end

trusted def write_desc_buf_typed_entry!(
  mut w: cc_gw.WireBuf,
  dst_set: UInt64,
  binding: UInt32,
  desc_type: Int32,
  buf_h: UInt64,
  off: UInt64,
  rng: UInt64
)
  w.write_u64!(dst_set)
  w.write_u32!(binding)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_i32!(desc_type)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_u64!(buf_h)
  w.write_u64!(off)
  w.write_u64!(rng)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
end

trusted def write_desc_img_entry!(
  mut w: cc_gw.WireBuf,
  dst_set: UInt64,
  binding: UInt32,
  desc_type: Int32,
  sampler_h: UInt64,
  iv_h: UInt64,
  img_layout: Int32
)
  w.write_u64!(dst_set)
  w.write_u32!(binding)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_i32!(desc_type)
  w.write_u32!(1_u32)
  w.write_u64!(sampler_h)
  w.write_u64!(iv_h)
  w.write_i32!(img_layout)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
  w.write_u32!(0_u32)
end

trusted def write_desc_texel_buf_entry!(
  mut w: cc_gw.WireBuf,
  dst_set: UInt64,
  binding: UInt32,
  bv_h: UInt64
)
  w.write_u64!(dst_set)
  w.write_u32!(binding)
  w.write_u32!(0_u32)
  w.write_u32!(1_u32)
  w.write_i32!(VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER)
  w.write_u32!(0_u32) # 0 images
  w.write_u32!(0_u32) # 0 buffers
  w.write_u32!(1_u32) # 1 texel buffer view
  w.write_u64!(bv_h)
  w.write_u32!(0_u32) # iub_len
  w.write_u32!(0_u32) # ascnt
end

trusted def prepopulate_stage_desc_set_masked!(
  mut cli: cc_gpu.VkGpuClient,
  ds_h: UInt64,
  tbuf_mask: UInt32,
  dummy_ubo: UInt64,
  dummy_samp: UInt64,
  dummy_iv: UInt64,
  dummy_bv: UInt64
) -> Bool
  req_buf = cc_heap.win_heap_alloc(3072_u64, 16_u64)
  return false if Ffi.null?(req_buf)
  mut w = cc_gw.WireBuf.create(req_buf, 3072_u64)
  w.write_u32!(STAGE_DESC_BINDINGS)
  mut b: UInt32 = 0_u32
  while b < 14_u32
    write_desc_buf_entry!(mut w, ds_h, b, dummy_ubo, 0_u64, DUMMY_UBO_BYTES)
    b += 1_u32
  end
  while b < 30_u32
    write_desc_img_entry!(mut w, ds_h, b, VK_DESC_TYPE_SAMPLER, dummy_samp, 0_u64, 0_i32)
    b += 1_u32
  end
  while b < STAGE_DESC_BINDINGS
    slot = b - 30_u32
    if (tbuf_mask & (1_u32 << slot)) != 0_u32
      write_desc_texel_buf_entry!(mut w, ds_h, b, dummy_bv)
    else
      write_desc_img_entry!(mut w, ds_h, b, VK_DESC_TYPE_SAMPLED_IMAGE, 0_u64, dummy_iv, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_i32)
    end
    b += 1_u32
  end
  w.write_u32!(0_u32)
  ok = w.ok? && cli.update_desc_sets!(req_buf, w.byte_len) == cc_gw.VK_SUCCESS
  cc_heap.win_heap_free(req_buf, 3072_u64, 16_u64)
  ok
end

trusted def init_stage_cache_arrays_masked!(
  ps_h: RawPtr, vs_h: RawPtr,
  ps_o: RawPtr, vs_o: RawPtr,
  ps_r: RawPtr, vs_r: RawPtr,
  tbuf_mask: UInt32,
  dummy_ubo: UInt64, dummy_samp: UInt64, dummy_iv: UInt64, dummy_bv: UInt64
)
  mut b: UInt32 = 0_u32
  while b < 14_u32
    off8 = b.to_u64 * 8_u64
    u_hcmd.write_u64_at!(ps_h, off8, dummy_ubo)
    u_hcmd.write_u64_at!(vs_h, off8, dummy_ubo)
    u_hcmd.write_u64_at!(ps_o, off8, 0_u64)
    u_hcmd.write_u64_at!(vs_o, off8, 0_u64)
    u_hcmd.write_u64_at!(ps_r, off8, DUMMY_UBO_BYTES)
    u_hcmd.write_u64_at!(vs_r, off8, DUMMY_UBO_BYTES)
    b += 1_u32
  end
  while b < 30_u32
    off8 = b.to_u64 * 8_u64
    u_hcmd.write_u64_at!(ps_h, off8, dummy_samp)
    u_hcmd.write_u64_at!(vs_h, off8, dummy_samp)
    b += 1_u32
  end
  while b < STAGE_DESC_BINDINGS
    off8 = b.to_u64 * 8_u64
    slot = b - 30_u32
    def_h = if (tbuf_mask & (1_u32 << slot)) != 0_u32 then dummy_bv else dummy_iv end
    u_hcmd.write_u64_at!(ps_h, off8, def_h)
    u_hcmd.write_u64_at!(vs_h, off8, def_h)
    b += 1_u32
  end
end

trusted def init_cached_desc_handles!(dev_ptr: RawPtr, dummy_ubo: UInt64, dummy_samp: UInt64, dummy_iv: UInt64, dummy_bv: UInt64)
  init_stage_cache_arrays_masked!(
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_handles]()),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_handles]()),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_cb_off]()),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_cb_off]()),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_cb_rng]()),
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_cb_rng]()),
    0_u32, dummy_ubo, dummy_samp, dummy_iv, dummy_bv
  )
end

# Initializes a real DXVK-wire Vulkan 1.3 session (`0x0004` + `0x0105`), canonical 2-set
# (Set 0 = PS, Set 1 = VS, 46 bindings/set) VkDescriptorSetLayout + VkPipelineLayout,
# pre-populated fallback dummy UBO/Image/Sampler descriptor sets, submit fence, and 64 KiB HcmdRecorder.
pub trusted def device_init_gpu_session!(dev_ptr: RawPtr) -> Bool
  return false if Ffi.null?(dev_ptr)
  return true if device_gpu_ready?(dev_ptr)
  return false if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) == 0_u32

  tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
  mut tr = empty_win_shm_transport
  u_hcmd.mem_copy!(Mem.addr_of(tr), tr_ptr, Mem.size_of[cc_tr.WinShmTransport]())

  mut cli = cc_gpu.VkGpuClient.create(tr, 1_u8)
  cli.set_rpc_max_spins!(5000_u32)
  rc = cli.init_vk_session!(1_u32)
  if rc != cc_gw.VK_SUCCESS
    _ = cli.destroy_vk_session!
    return false
  end

  # 1. Create canonical 46-binding per-stage VkDescriptorSetLayout matching helios-shader-compiler
  mut dsl_bindings: FixedArray[UInt32, 184] = FixedArray.filled(0_u32)
  mut bi: UInt32 = 0_u32
  while bi < STAGE_DESC_BINDINGS
    base = (bi * 4_u32).to_i64
    dsl_bindings[base] = bi
    dsl_bindings[base + 1] = stage_desc_binding_type(bi).to_u32
    dsl_bindings[base + 2] = 1_u32
    dsl_bindings[base + 3] = VK_SHADER_STAGE_ALL_GRAPHICS
    bi += 1_u32
  end
  mut dsl_h: UInt64 = 0_u64
  rc_dsl = cli.create_desc_set_layout!(0_u32, Mem.addr_of(dsl_bindings), STAGE_DESC_BINDINGS, mut dsl_h)

  # 2. Create 2-set VkPipelineLayout [Set 0 = PS, Set 1 = VS]
  mut set_layouts: FixedArray[UInt64, 2] = FixedArray.filled(dsl_h)
  mut pl_h: UInt64 = 0_u64
  rc_pl = if rc_dsl == cc_gw.VK_SUCCESS && dsl_h != 0_u64
    cli.create_pipeline_layout!(0_u32, Mem.addr_of(set_layouts), 2_u32, Ffi.null, 0_u32, mut pl_h)
  else
    cc_gw.VK_ERROR_UNKNOWN
  end

  # 3. Create submit fence + HCMD stream scratch buffer
  mut fence_h: UInt64 = 0_u64
  rc_fn = if rc_pl == cc_gw.VK_SUCCESS
    cli.create_fence!(false, cc_gw.VK_SYNC_SLOT_NONE, mut fence_h)
  else
    cc_gw.VK_ERROR_UNKNOWN
  end
  hbuf = if rc_fn == cc_gw.VK_SUCCESS then cc_heap.win_heap_alloc_zeroed(HCMD_STREAM_CAP, 64_u64) else Ffi.null end

  # 4. Create fallback dummy UBO (256B zeroed) + R8_UINT BufferView, 1x1 RGBA8 Image + ImageView, and Sampler
  mut dummy_ubo_buf: UInt64 = 0_u64
  mut dummy_ubo_mem: UInt64 = 0_u64
  mut dummy_bv: UInt64 = 0_u64
  mut dummy_img: UInt64 = 0_u64
  mut dummy_img_mem: UInt64 = 0_u64
  mut dummy_iv: UInt64 = 0_u64
  mut dummy_samp: UInt64 = 0_u64
  mut dp_h: UInt64 = 0_u64
  mut ds_ps_h: UInt64 = 0_u64
  mut ds_vs_h: UInt64 = 0_u64
  mut ok = rc_dsl == cc_gw.VK_SUCCESS && rc_pl == cc_gw.VK_SUCCESS && rc_fn == cc_gw.VK_SUCCESS && !Ffi.null?(hbuf)

  mut reqs = cc_gw.VkMemReqs.empty
  if ok
    ok = cli.create_buffer!(DUMMY_UBO_BYTES, cc_gw.VK_BUFFER_USAGE_UNIFORM_BUFFER | cc_gw.VK_BUFFER_USAGE_STORAGE_BUFFER | cc_gw.VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER | cc_gw.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32, mut dummy_ubo_buf) == cc_gw.VK_SUCCESS && dummy_ubo_buf != 0_u64
  end
  if ok
    ok = cli.get_buffer_mem_reqs!(dummy_ubo_buf, mut reqs) == cc_gw.VK_SUCCESS
  end
  if ok
    mt_hv = cli.find_host_visible_mt(reqs.memory_type_bits)
    sz_ubo = if reqs.size >= DUMMY_UBO_BYTES then reqs.size else DUMMY_UBO_BYTES end
    ok = cli.allocate_memory!(sz_ubo, mt_hv, 0_u32, 0_u64, dummy_ubo_buf, mut dummy_ubo_mem) == cc_gw.VK_SUCCESS && dummy_ubo_mem != 0_u64
  end
  if ok
    ok = cli.bind_buffer_memory2!(dummy_ubo_buf, dummy_ubo_mem, 0_u64) == cc_gw.VK_SUCCESS
  end
  if ok
    mut zeros: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
    _ = gpu_write_memory_chunked!(mut cli, dummy_ubo_mem, 0_u64, Mem.addr_of(zeros), DUMMY_UBO_BYTES)
    ok = cli.create_buffer_view!(dummy_ubo_buf, u_fmts.VK_FORMAT_R8_UINT.to_i32, 0_u64, DUMMY_UBO_BYTES, mut dummy_bv) == cc_gw.VK_SUCCESS && dummy_bv != 0_u64
  end

  if ok
    ok = cli.create_image!(0_u32, 1_i32, u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_i32, cc_gw.VK_IMAGE_USAGE_SAMPLED | cc_gw.VK_IMAGE_USAGE_TRANSFER_DST, 0_i32, mut dummy_img) == cc_gw.VK_SUCCESS && dummy_img != 0_u64
  end
  if ok
    ok = cli.get_image_mem_reqs!(dummy_img, mut reqs) == cc_gw.VK_SUCCESS
  end
  if ok
    mt_dl = cli.find_device_local_mt(reqs.memory_type_bits)
    sz_img = if reqs.size > 0_u64 then reqs.size else 256_u64 end
    ok = cli.allocate_memory!(sz_img, mt_dl, 0_u32, dummy_img, 0_u64, mut dummy_img_mem) == cc_gw.VK_SUCCESS && dummy_img_mem != 0_u64
  end
  if ok
    ok = cli.bind_image_memory2!(dummy_img, dummy_img_mem, 0_u64) == cc_gw.VK_SUCCESS
  end
  if ok
    ok = cli.create_image_view!(dummy_img, 1_i32, u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32, mut dummy_iv) == cc_gw.VK_SUCCESS && dummy_iv != 0_u64
  end
  if ok
    ok = cli.create_sampler!(1_i32, 1_i32, 1_i32, 0_i32, 0_i32, 0_i32, false, cc_gw.VK_F32_ONE_BITS, false, 0_i32, 0_u32, 0x447A_0000_u32, 0_i32, mut dummy_samp) == cc_gw.VK_SUCCESS && dummy_samp != 0_u64
  end

  # 5. Create VkDescriptorPool (max_sets = 32 for 8-slot PS/VS descriptor ring + texel-buffer DSL variants)
  mut ps_ring: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
  mut vs_ring: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
  if ok
    mut pool_sizes: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
    pool_sizes[0] = VK_DESC_TYPE_UNIFORM_BUFFER.to_u32;       pool_sizes[1] = 448_u32
    pool_sizes[2] = VK_DESC_TYPE_SAMPLER.to_u32;              pool_sizes[3] = 512_u32
    pool_sizes[4] = VK_DESC_TYPE_SAMPLED_IMAGE.to_u32;        pool_sizes[5] = 512_u32
    pool_sizes[6] = VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER.to_u32; pool_sizes[7] = 128_u32
    ok = cli.create_desc_pool!(0_u32, 32_u32, Mem.addr_of(pool_sizes), 4_u32, mut dp_h) == cc_gw.VK_SUCCESS && dp_h != 0_u64
  end
  if ok
    mut ri: Int64 = 0
    while ri < 8 && ok
      mut p_h: UInt64 = 0_u64
      mut v_h: UInt64 = 0_u64
      ok = cli.allocate_desc_set!(dp_h, dsl_h, mut p_h) == cc_gw.VK_SUCCESS && p_h != 0_u64
      if ok
        ok = cli.allocate_desc_set!(dp_h, dsl_h, mut v_h) == cc_gw.VK_SUCCESS && v_h != 0_u64
      end
      if ok && ri == 0
        ok = prepopulate_stage_desc_set_masked!(mut cli, p_h, 0_u32, dummy_ubo_buf, dummy_samp, dummy_iv, dummy_bv)
      end
      if ok && ri == 0
        ok = prepopulate_stage_desc_set_masked!(mut cli, v_h, 0_u32, dummy_ubo_buf, dummy_samp, dummy_iv, dummy_bv)
      end
      ps_ring[ri] = p_h
      vs_ring[ri] = v_h
      ri += 1
    end
    ds_ps_h = ps_ring[0]
    ds_vs_h = vs_ring[0]
  end

  if !ok
    if !Ffi.null?(hbuf) then cc_heap.win_heap_free(hbuf, HCMD_STREAM_CAP, 64_u64) end
    if dp_h != 0_u64 then _ = cli.destroy_desc_pool!(dp_h) end
    if dummy_samp != 0_u64 then _ = cli.destroy_sampler!(dummy_samp) end
    if dummy_iv != 0_u64 then _ = cli.destroy_image_view!(dummy_iv) end
    if dummy_img != 0_u64 then _ = cli.destroy_image!(dummy_img) end
    if dummy_img_mem != 0_u64 then _ = cli.free_memory!(dummy_img_mem) end
    if dummy_bv != 0_u64 then _ = cli.destroy_buffer_view!(dummy_bv) end
    if dummy_ubo_buf != 0_u64 then _ = cli.destroy_buffer!(dummy_ubo_buf) end
    if dummy_ubo_mem != 0_u64 then _ = cli.free_memory!(dummy_ubo_mem) end
    if fence_h != 0_u64 then _ = cli.destroy_fence!(fence_h) end
    if pl_h != 0_u64 then _ = cli.destroy_pipeline_layout!(pl_h) end
    if dsl_h != 0_u64 then _ = cli.destroy_desc_set_layout!(dsl_h) end
    _ = cli.destroy_vk_session!
    return false
  end

  mut rec = cc_vk.HcmdRecorder.create(hbuf, HCMD_STREAM_CAP, false)
  _ = rec.begin!
  # Transition 1x1 dummy image once to TRANSFER_DST -> clear(0) -> SHADER_READ_ONLY_OPTIMAL
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_ALL_COMMANDS, 0_u64,
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
    dummy_img, cc_gw.VK_IMAGE_LAYOUT_UNDEFINED, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = rec.cmd_clear_color_image!(
    dummy_img, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    0_u32, 0_u32, 0_u32, 0_u32,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
    VK_STAGE2_VERTEX_SHADER | VK_STAGE2_FRAGMENT_SHADER, VK_ACCESS2_SHADER_READ,
    dummy_img, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
  )

  device_store_gpu_cli!(dev_ptr, cli)
  device_store_hcmd_rec!(dev_ptr, rec)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_pipe_layout](), pl_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dsl_stage](), dsl_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_desc_pool](), dp_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps](), ds_ps_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs](), ds_vs_h)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps_ring]()), Mem.addr_of(ps_ring), 64_u64)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs_ring]()), Mem.addr_of(vs_ring), 64_u64)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_ring_idx](), 0_u32)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_ring_idx](), 0_u32)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_ring_used](), 0_u32)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_ring_used](), 0_u32)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf](), dummy_ubo_buf)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_mem](), dummy_ubo_mem)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img](), dummy_img)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img_mem](), dummy_img_mem)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv](), dummy_iv)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv](), dummy_bv)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler](), dummy_samp)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_submit_fence](), fence_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_fence_epoch](), 0_u64)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_ptr](), hbuf)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_cap](), HCMD_STREAM_CAP)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache_count](), 0_u32)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count](), 0_u32)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pl_count](), 0_u32)
  init_cached_desc_handles!(dev_ptr, dummy_ubo_buf, dummy_samp, dummy_iv, dummy_bv)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :gpu_ready](), 1_u32)
  _ = device_submit_hcmd_and_wait!(dev_ptr, true)
  true
end

# Lazily creates & caches a per-tbuf_mask (VkDescriptorSetLayout, ds_ps, ds_vs) variant so
# DirectWrite Buffer<uint> (UNIFORM_TEXEL_BUFFER) SRVs bind cleanly at canonical bindings 30..45!
trusted def device_get_or_create_tbuf_variant!(dev_ptr: RawPtr, raw_tbuf_mask: UInt32) -> RawPtr
  tbuf_mask = raw_tbuf_mask & 0xFFFF_u32
  return Ffi.null if Ffi.null?(dev_ptr) || tbuf_mask == 0_u32 || !device_gpu_ready?(dev_ptr)
  vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variants]())
  vsz = Mem.size_of[TbufDescVariant]()
  cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count]())
  n = if cnt <= TBUF_VARIANT_CAP then cnt else TBUF_VARIANT_CAP end
  mut i: UInt32 = 0_u32
  while i < n
    vp = Ffi.ptr_add(vbase, i.to_u64 * vsz)
    if u_hcmd.read_u32_at(vp, Mem.offset_of[TbufDescVariant, :tbuf_mask]()) == tbuf_mask
      return vp
    end
    i += 1_u32
  end
  return Ffi.null if n >= TBUF_VARIANT_CAP

  mut dsl_bindings: FixedArray[UInt32, 184] = FixedArray.filled(0_u32)
  mut bi: UInt32 = 0_u32
  while bi < STAGE_DESC_BINDINGS
    base = (bi * 4_u32).to_i64
    dsl_bindings[base] = bi
    dsl_bindings[base + 1] = stage_desc_binding_type_masked(bi, tbuf_mask).to_u32
    dsl_bindings[base + 2] = 1_u32
    dsl_bindings[base + 3] = VK_SHADER_STAGE_ALL_GRAPHICS
    bi += 1_u32
  end
  dp_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_desc_pool]())
  dummy_ubo = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf]())
  dummy_samp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler]())
  dummy_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv]())
  dummy_bv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv]())

  mut cli = device_load_gpu_cli(dev_ptr)
  mut dsl_h: UInt64 = 0_u64
  mut ds_ps_h: UInt64 = 0_u64
  mut ds_vs_h: UInt64 = 0_u64
  mut ok = cli.create_desc_set_layout!(0_u32, Mem.addr_of(dsl_bindings), STAGE_DESC_BINDINGS, mut dsl_h) == cc_gw.VK_SUCCESS && dsl_h != 0_u64
  if ok
    ok = cli.allocate_desc_set!(dp_h, dsl_h, mut ds_ps_h) == cc_gw.VK_SUCCESS && ds_ps_h != 0_u64
  end
  if ok
    ok = cli.allocate_desc_set!(dp_h, dsl_h, mut ds_vs_h) == cc_gw.VK_SUCCESS && ds_vs_h != 0_u64
  end
  if ok
    ok = prepopulate_stage_desc_set_masked!(mut cli, ds_ps_h, tbuf_mask, dummy_ubo, dummy_samp, dummy_iv, dummy_bv)
  end
  if ok
    ok = prepopulate_stage_desc_set_masked!(mut cli, ds_vs_h, tbuf_mask, dummy_ubo, dummy_samp, dummy_iv, dummy_bv)
  end
  if !ok
    if dsl_h != 0_u64 then _ = cli.destroy_desc_set_layout!(dsl_h) end
    device_store_gpu_cli!(dev_ptr, cli)
    return Ffi.null
  end
  device_store_gpu_cli!(dev_ptr, cli)

  vp = Ffi.ptr_add(vbase, n.to_u64 * vsz)
  u_hcmd.write_u32_at!(vp, Mem.offset_of[TbufDescVariant, :tbuf_mask](), tbuf_mask)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[TbufDescVariant, :dsl_h](), dsl_h)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[TbufDescVariant, :ds_ps_h](), ds_ps_h)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[TbufDescVariant, :ds_vs_h](), ds_vs_h)
  init_stage_cache_arrays_masked!(
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_handles]()),
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_handles]()),
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_cb_off]()),
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_cb_off]()),
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_cb_rng]()),
    Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_cb_rng]()),
    tbuf_mask, dummy_ubo, dummy_samp, dummy_iv, dummy_bv
  )
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count](), n + 1_u32)
  vp
end

# Resolves exact (VkPipelineLayout, ds_ps, ds_vs) for the active PS/VS texel-buffer SRV masks.
pub trusted def device_resolve_desc_layout_and_sets!(
  dev_ptr: RawPtr,
  raw_ps_mask: UInt32,
  raw_vs_mask: UInt32,
  mut out_pl: UInt64,
  mut out_ds_ps: UInt64,
  mut out_ds_vs: UInt64
) -> Bool
  out_pl = 0_u64; out_ds_ps = 0_u64; out_ds_vs = 0_u64
  return false if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr)
  ps_mask = raw_ps_mask & 0xFFFF_u32
  vs_mask = raw_vs_mask & 0xFFFF_u32
  def_pl = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_pipe_layout]())
  def_dsl = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dsl_stage]())
  def_ds_ps = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps]())
  def_ds_vs = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs]())
  if ps_mask == 0_u32 && vs_mask == 0_u32
    out_pl = def_pl; out_ds_ps = def_ds_ps; out_ds_vs = def_ds_vs
    return out_pl != 0_u64
  end

  mut ps_dsl = def_dsl
  mut ds_ps = def_ds_ps
  if ps_mask != 0_u32
    vp_ps = device_get_or_create_tbuf_variant!(dev_ptr, ps_mask)
    return false if Ffi.null?(vp_ps)
    ps_dsl = u_hcmd.read_u64_at(vp_ps, Mem.offset_of[TbufDescVariant, :dsl_h]())
    ds_ps = u_hcmd.read_u64_at(vp_ps, Mem.offset_of[TbufDescVariant, :ds_ps_h]())
  end
  mut vs_dsl = def_dsl
  mut ds_vs = def_ds_vs
  if vs_mask != 0_u32
    vp_vs = device_get_or_create_tbuf_variant!(dev_ptr, vs_mask)
    return false if Ffi.null?(vp_vs)
    vs_dsl = u_hcmd.read_u64_at(vp_vs, Mem.offset_of[TbufDescVariant, :dsl_h]())
    ds_vs = u_hcmd.read_u64_at(vp_vs, Mem.offset_of[TbufDescVariant, :ds_vs_h]())
  end

  pl_base = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pipe_layouts]())
  pl_sz = Mem.size_of[TbufPipeLayoutEntry]()
  pl_cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pl_count]())
  pl_n = if pl_cnt <= TBUF_PL_CAP then pl_cnt else TBUF_PL_CAP end
  mut i: UInt32 = 0_u32
  while i < pl_n
    ep = Ffi.ptr_add(pl_base, i.to_u64 * pl_sz)
    if u_hcmd.read_u32_at(ep, Mem.offset_of[TbufPipeLayoutEntry, :ps_tbuf_mask]()) == ps_mask &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[TbufPipeLayoutEntry, :vs_tbuf_mask]()) == vs_mask
      out_pl = u_hcmd.read_u64_at(ep, Mem.offset_of[TbufPipeLayoutEntry, :pl_h]())
      out_ds_ps = ds_ps; out_ds_vs = ds_vs
      return out_pl != 0_u64
    end
    i += 1_u32
  end
  return false if pl_n >= TBUF_PL_CAP

  mut set_layouts: FixedArray[UInt64, 2] = FixedArray.filled(0_u64)
  set_layouts[0] = ps_dsl
  set_layouts[1] = vs_dsl
  mut new_pl: UInt64 = 0_u64
  mut cli = device_load_gpu_cli(dev_ptr)
  rc = cli.create_pipeline_layout!(0_u32, Mem.addr_of(set_layouts), 2_u32, Ffi.null, 0_u32, mut new_pl)
  device_store_gpu_cli!(dev_ptr, cli)
  return false if rc != cc_gw.VK_SUCCESS || new_pl == 0_u64

  ep = Ffi.ptr_add(pl_base, pl_n.to_u64 * pl_sz)
  u_hcmd.write_u32_at!(ep, Mem.offset_of[TbufPipeLayoutEntry, :ps_tbuf_mask](), ps_mask)
  u_hcmd.write_u32_at!(ep, Mem.offset_of[TbufPipeLayoutEntry, :vs_tbuf_mask](), vs_mask)
  u_hcmd.write_u64_at!(ep, Mem.offset_of[TbufPipeLayoutEntry, :pl_h](), new_pl)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pl_count](), pl_n + 1_u32)
  out_pl = new_pl; out_ds_ps = ds_ps; out_ds_vs = ds_vs
  true
end

trusted def sync_one_stage_descriptors!(
  dev_ptr: RawPtr,
  is_vs: Bool,
  raw_tbuf_mask: UInt32,
  rt_imgs: FixedArray[UInt64, 8],
  rt_cnt: UInt32,
  dsv_img_h: UInt64,
  mut flushed: Bool
) -> Bool
  tbuf_mask = raw_tbuf_mask & 0xFFFF_u32
  mut ds_h: UInt64 = 0_u64
  mut cache_h = Ffi.null
  mut cache_o = Ffi.null
  mut cache_r = Ffi.null
  if tbuf_mask == 0_u32
    ds_h = if is_vs
      u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs]())
    else
      u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps]())
    end
    cache_h = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_handles]() else Mem.offset_of[Umd11Device, :ds_ps_handles]() end)
    cache_o = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_cb_off]() else Mem.offset_of[Umd11Device, :ds_ps_cb_off]() end)
    cache_r = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_cb_rng]() else Mem.offset_of[Umd11Device, :ds_ps_cb_rng]() end)
  else
    vp = device_get_or_create_tbuf_variant!(dev_ptr, tbuf_mask)
    return false if Ffi.null?(vp)
    ds_h = if is_vs
      u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_vs_h]())
    else
      u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_ps_h]())
    end
    cache_h = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_handles]() else Mem.offset_of[TbufDescVariant, :ds_ps_handles]() end)
    cache_o = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_cb_off]() else Mem.offset_of[TbufDescVariant, :ds_ps_cb_off]() end)
    cache_r = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_cb_rng]() else Mem.offset_of[TbufDescVariant, :ds_ps_cb_rng]() end)
  end
  return false if ds_h == 0_u64

  dummy_ubo = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf]())
  dummy_samp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler]())
  dummy_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv]())
  dummy_bv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv]())
  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  sp = Ffi.ptr_add(cp, if is_vs then Mem.offset_of[Umd11ContextState, :vs]() else Mem.offset_of[Umd11ContextState, :ps]() end)
  cb_h_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_handles]())
  cb_f_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_first_const]())
  cb_n_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_num_const]())
  samp_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :samplers]())
  srv_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :srvs]())

  mut want_h: FixedArray[UInt64, 46] = FixedArray.filled(0_u64)
  mut want_o: FixedArray[UInt64, 14] = FixedArray.filled(0_u64)
  mut want_r: FixedArray[UInt64, 14] = FixedArray.filled(DUMMY_UBO_BYTES)
  mut dirty: FixedArray[UInt8, 46] = FixedArray.filled(0_u8)
  mut dirty_cnt: UInt32 = 0_u32

  # 0..13: Constant buffers (UNIFORM_BUFFER)
  mut i: UInt32 = 0_u32
  while i < 14_u32
    cb_res = u_hcmd.read_vtable_slot(cb_h_base, i)
    mut bh = dummy_ubo
    mut bo: UInt64 = 0_u64
    mut br: UInt64 = DUMMY_UBO_BYTES
    if !Ffi.null?(cb_res) && u_hcmd.read_u32_at(cb_res, Mem.offset_of[Umd11Resource, :magic]()) == UMD11_RESOURCE_MAGIC
      cand_b = u_hcmd.read_u64_at(cb_res, Mem.offset_of[Umd11Resource, :vk_buf_h]())
      if cand_b != 0_u64 && u_hcmd.read_u32_at(cb_res, Mem.offset_of[Umd11Resource, :is_buffer]()) != 0_u32
        bh = cand_b
        bsz = u_hcmd.read_u64_at(cb_res, Mem.offset_of[Umd11Resource, :allocation_size]())
        fc = u_hcmd.read_u32_at(cb_f_base, i.to_u64 * 4_u64)
        nc = u_hcmd.read_u32_at(cb_n_base, i.to_u64 * 4_u64)
        if bsz > 0_u64 && bsz <= 1073741824_u64
          raw_o = fc.to_u64 * 16_u64
          bo = if (raw_o & 255_u64) == 0_u64 && raw_o < bsz then raw_o else 0_u64 end
          req_r = if nc > 0_u32 && nc < 4096_u32 then nc.to_u64 * 16_u64 else 0_u64 end
          br = clamp_ubo_bind_range(bsz, bo, req_r)
        else
          bo = 0_u64
          br = VK_WHOLE_SIZE
        end
      end
    end
    idx = i.to_i64
    want_h[idx] = bh
    want_o[idx] = bo
    want_r[idx] = br
    off8 = i.to_u64 * 8_u64
    if u_hcmd.read_u64_at(cache_h, off8) != bh || u_hcmd.read_u64_at(cache_o, off8) != bo || u_hcmd.read_u64_at(cache_r, off8) != br
      dirty[idx] = 1_u8
      dirty_cnt += 1_u32
    end
    i += 1_u32
  end

  # 14..29: Samplers (SAMPLER)
  mut s: UInt32 = 0_u32
  while s < 16_u32
    sp_obj = u_hcmd.read_vtable_slot(samp_base, s)
    mut sh = dummy_samp
    if !Ffi.null?(sp_obj) && u_hcmd.read_u32_at(sp_obj, Mem.offset_of[Umd11SamplerState, :magic]()) == UMD11_DEVICE_MAGIC
      cand_s = u_hcmd.read_u64_at(sp_obj, Mem.offset_of[Umd11SamplerState, :host_sampler_handle]())
      if cand_s != 0_u64 then sh = cand_s end
    end
    b = 14_u32 + s
    want_h[b.to_i64] = sh
    if u_hcmd.read_u64_at(cache_h, b.to_u64 * 8_u64) != sh
      dirty[b.to_i64] = 1_u8
      dirty_cnt += 1_u32
    end
    s += 1_u32
  end

  # 30..45: Shader Resource Views (SAMPLED_IMAGE or UNIFORM_TEXEL_BUFFER per tbuf_mask)
  mut t: UInt32 = 0_u32
  while t < 16_u32
    srv_obj = u_hcmd.read_vtable_slot(srv_base, t)
    is_tbuf_slot = (tbuf_mask & (1_u32 << t)) != 0_u32
    mut h_srv = if is_tbuf_slot then dummy_bv else dummy_iv end
    if !Ffi.null?(srv_obj) && u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC
      vflags = u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :uav_flags]())
      is_bv = (vflags & VIEW_FLAG_BUFFER_VIEW) != 0_u32
      if is_tbuf_slot
        if is_bv
          cand_bv = u_hcmd.read_u64_at(srv_obj, Mem.offset_of[Umd11View, :host_view_handle]())
          if cand_bv != 0_u64 then h_srv = cand_bv end
        end
      elsif !is_bv
        sres = u_hcmd.read_ptr_at(srv_obj, Mem.offset_of[Umd11View, :resource_ptr]())
        if !Ffi.null?(sres) && u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :magic]()) == UMD11_RESOURCE_MAGIC
          simg = u_hcmd.read_u64_at(sres, Mem.offset_of[Umd11Resource, :vk_img_h]())
          if simg != 0_u64 && !img_in_rt_list?(simg, rt_imgs, rt_cnt) && simg != dsv_img_h
            cand_iv = device_ensure_view_vk_handle!(dev_ptr, srv_obj)
            if cand_iv != 0_u64
              h_srv = cand_iv
            end
          end
        end
      end
    end
    b = 30_u32 + t
    want_h[b.to_i64] = h_srv
    if u_hcmd.read_u64_at(cache_h, b.to_u64 * 8_u64) != h_srv
      dirty[b.to_i64] = 1_u8
      dirty_cnt += 1_u32
    end
    t += 1_u32
  end

  return true if dirty_cnt == 0_u32

  # Bug H2: Rotate into the next unused descriptor set in our 8-slot ring instead of stalling the GPU!
  # Only flush & wait when all 8 ring slots are in use or when mutating a tbuf variant set.
  if !flushed
    rec_check = device_load_hcmd_rec(dev_ptr)
    if rec_check.cmd_count > 0_u32
      mut rotated = false
      if tbuf_mask == 0_u32
        used_off = if is_vs then Mem.offset_of[Umd11Device, :ds_vs_ring_used]() else Mem.offset_of[Umd11Device, :ds_ps_ring_used]() end
        idx_off = if is_vs then Mem.offset_of[Umd11Device, :ds_vs_ring_idx]() else Mem.offset_of[Umd11Device, :ds_ps_ring_idx]() end
        used = u_hcmd.read_u32_at(dev_ptr, used_off)
        if desc_ring_can_rotate?(used, 8_u32)
          cur_idx = u_hcmd.read_u32_at(dev_ptr, idx_off)
          nxt_idx = desc_ring_next_slot(cur_idx, 8_u32)
          ring_off = if is_vs then Mem.offset_of[Umd11Device, :vk_ds_vs_ring]() else Mem.offset_of[Umd11Device, :vk_ds_ps_ring]() end
          nxt_ds = u_hcmd.read_u64_at(dev_ptr, ring_off + nxt_idx.to_u64 * 8_u64)
          if nxt_ds != 0_u64
            ds_h = nxt_ds
            u_hcmd.write_u64_at!(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :vk_ds_vs]() else Mem.offset_of[Umd11Device, :vk_ds_ps]() end, nxt_ds)
            u_hcmd.write_u32_at!(dev_ptr, idx_off, nxt_idx)
            u_hcmd.write_u32_at!(dev_ptr, used_off, used + 1_u32)
            # Populate all 46 bindings of the fresh ring slot in one batch (0 GPU stall!)
            mut rbi: UInt32 = 0_u32
            while rbi < STAGE_DESC_BINDINGS
              dirty[rbi.to_i64] = 1_u8
              rbi += 1_u32
            end
            dirty_cnt = STAGE_DESC_BINDINGS
            rotated = true
          end
        end
      end
      if !rotated
        _ = device_submit_hcmd_and_wait!(dev_ptr, true)
        flushed = true
      end
    end
  end

  req_buf = cc_heap.win_heap_alloc(3072_u64, 16_u64)
  return false if Ffi.null?(req_buf)
  mut w = cc_gw.WireBuf.create(req_buf, 3072_u64)
  w.write_u32!(dirty_cnt)
  mut b: UInt32 = 0_u32
  while b < STAGE_DESC_BINDINGS
    bi = b.to_i64
    if dirty[bi] != 0_u8
      if b < 14_u32
        write_desc_buf_entry!(mut w, ds_h, b, want_h[bi], want_o[bi], want_r[bi])
      elsif b < 30_u32
        write_desc_img_entry!(mut w, ds_h, b, VK_DESC_TYPE_SAMPLER, want_h[bi], 0_u64, 0_i32)
      elsif (tbuf_mask & (1_u32 << (b - 30_u32))) != 0_u32
        write_desc_texel_buf_entry!(mut w, ds_h, b, want_h[bi])
      else
        write_desc_img_entry!(mut w, ds_h, b, VK_DESC_TYPE_SAMPLED_IMAGE, 0_u64, want_h[bi], cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_i32)
      end
    end
    b += 1_u32
  end
  w.write_u32!(0_u32)

  mut cli = device_load_gpu_cli(dev_ptr)
  ok = w.ok? && cli.update_desc_sets!(req_buf, w.byte_len) == cc_gw.VK_SUCCESS
  device_store_gpu_cli!(dev_ptr, cli)
  cc_heap.win_heap_free(req_buf, 3072_u64, 16_u64)

  if ok
    mut k: UInt32 = 0_u32
    while k < STAGE_DESC_BINDINGS
      ki = k.to_i64
      if dirty[ki] != 0_u8
        off8 = k.to_u64 * 8_u64
        u_hcmd.write_u64_at!(cache_h, off8, want_h[ki])
        if k < 14_u32
          u_hcmd.write_u64_at!(cache_o, off8, want_o[ki])
          u_hcmd.write_u64_at!(cache_r, off8, want_r[ki])
        end
      end
      k += 1_u32
    end
  end
  ok
end

# Synchronizes bound PS (Set 0) and VS (Set 1) CBVs/Samplers/SRVs into live Vulkan descriptor sets (MRT-aware).
pub trusted def device_sync_stage_descriptors_mrt!(
  dev_ptr: RawPtr, ps_tbuf_mask: UInt32, vs_tbuf_mask: UInt32,
  rt_imgs: FixedArray[UInt64, 8], rt_cnt: UInt32, dsv_img_h: UInt64
) -> Bool
  return false if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr)
  mut flushed = false
  ok_ps = sync_one_stage_descriptors!(dev_ptr, false, ps_tbuf_mask, rt_imgs, rt_cnt, dsv_img_h, mut flushed)
  ok_vs = sync_one_stage_descriptors!(dev_ptr, true, vs_tbuf_mask, rt_imgs, rt_cnt, dsv_img_h, mut flushed)
  ok_ps && ok_vs
end

# Convenience single-RT wrapper for descriptor synchronization.
pub trusted def device_sync_stage_descriptors!(
  dev_ptr: RawPtr, ps_tbuf_mask: UInt32, vs_tbuf_mask: UInt32, rt_img_h: UInt64, dsv_img_h: UInt64
) -> Bool
  mut rts: FixedArray[UInt64, 8] = FixedArray.filled(0_u64)
  rts[0] = rt_img_h
  rt_cnt = if rt_img_h != 0_u64 then 1_u32 else 0_u32 end
  device_sync_stage_descriptors_mrt!(dev_ptr, ps_tbuf_mask, vs_tbuf_mask, rts, rt_cnt, dsv_img_h)
end

trusted def reset_desc_slot_in_set!(
  dev_ptr: RawPtr,
  ds_h: UInt64,
  cache_h: RawPtr,
  cache_o: RawPtr,
  cache_r: RawPtr,
  tbuf_mask: UInt32,
  binding: UInt32,
  mut flushed: Bool
)
  return if ds_h == 0_u64
  if !flushed
    _ = device_submit_hcmd_and_wait!(dev_ptr, true)
    flushed = true
  end
  off8 = binding.to_u64 * 8_u64
  mut cli = device_load_gpu_cli(dev_ptr)
  if binding < 14_u32
    dummy_ubo = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf]())
    _ = cli.update_desc_set_buffer!(ds_h, binding, 0_u32, VK_DESC_TYPE_UNIFORM_BUFFER, dummy_ubo, 0_u64, DUMMY_UBO_BYTES)
    u_hcmd.write_u64_at!(cache_h, off8, dummy_ubo)
    u_hcmd.write_u64_at!(cache_o, off8, 0_u64)
    u_hcmd.write_u64_at!(cache_r, off8, DUMMY_UBO_BYTES)
  elsif binding < 30_u32
    dummy_samp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler]())
    _ = cli.update_desc_set_image!(ds_h, binding, 0_u32, VK_DESC_TYPE_SAMPLER, dummy_samp, 0_u64, 0_i32)
    u_hcmd.write_u64_at!(cache_h, off8, dummy_samp)
  elsif (tbuf_mask & (1_u32 << (binding - 30_u32))) != 0_u32
    dummy_bv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv]())
    _ = cli.update_desc_set_texel_buf!(ds_h, binding, 0_u32, VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER, dummy_bv)
    u_hcmd.write_u64_at!(cache_h, off8, dummy_bv)
  else
    dummy_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv]())
    _ = cli.update_desc_set_image!(ds_h, binding, 0_u32, VK_DESC_TYPE_SAMPLED_IMAGE, 0_u64, dummy_iv, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_i32)
    u_hcmd.write_u64_at!(cache_h, off8, dummy_iv)
  end
  device_store_gpu_cli!(dev_ptr, cli)
end

trusted def reset_desc_slot_to_dummy!(
  dev_ptr: RawPtr,
  is_vs: Bool,
  binding: UInt32,
  mut flushed: Bool
)
  ds_h = if is_vs
    u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs]())
  else
    u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps]())
  end
  cache_h = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_handles]() else Mem.offset_of[Umd11Device, :ds_ps_handles]() end)
  cache_o = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_cb_off]() else Mem.offset_of[Umd11Device, :ds_ps_cb_off]() end)
  cache_r = Ffi.ptr_add(dev_ptr, if is_vs then Mem.offset_of[Umd11Device, :ds_vs_cb_rng]() else Mem.offset_of[Umd11Device, :ds_ps_cb_rng]() end)
  ring_base_off = if is_vs then Mem.offset_of[Umd11Device, :vk_ds_vs_ring]() else Mem.offset_of[Umd11Device, :vk_ds_ps_ring]() end
  mut rj: UInt64 = 0_u64
  while rj < 8_u64
    rds = u_hcmd.read_u64_at(dev_ptr, ring_base_off + rj * 8_u64)
    if rds != 0_u64
      reset_desc_slot_in_set!(dev_ptr, rds, cache_h, cache_o, cache_r, 0_u32, binding, mut flushed)
    end
    rj += 1_u64
  end
  if ds_h != 0_u64 && u_hcmd.read_u64_at(dev_ptr, ring_base_off) == 0_u64
    reset_desc_slot_in_set!(dev_ptr, ds_h, cache_h, cache_o, cache_r, 0_u32, binding, mut flushed)
  end

  # Also reset matching binding in any cached texel-buffer descriptor set variants
  vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variants]())
  vsz = Mem.size_of[TbufDescVariant]()
  vcnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count]())
  vn = if vcnt <= TBUF_VARIANT_CAP then vcnt else TBUF_VARIANT_CAP end
  mut vi: UInt32 = 0_u32
  while vi < vn
    vp = Ffi.ptr_add(vbase, vi.to_u64 * vsz)
    vmask = u_hcmd.read_u32_at(vp, Mem.offset_of[TbufDescVariant, :tbuf_mask]())
    vds = if is_vs then u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_vs_h]()) else u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_ps_h]()) end
    vch = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_handles]() else Mem.offset_of[TbufDescVariant, :ds_ps_handles]() end)
    vco = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_cb_off]() else Mem.offset_of[TbufDescVariant, :ds_ps_cb_off]() end)
    vcr = Ffi.ptr_add(vp, if is_vs then Mem.offset_of[TbufDescVariant, :ds_vs_cb_rng]() else Mem.offset_of[TbufDescVariant, :ds_ps_cb_rng]() end)
    reset_desc_slot_in_set!(dev_ptr, vds, vch, vco, vcr, vmask, binding, mut flushed)
    vi += 1_u32
  end
end

# Clears dangling CPU pointers in Umd11ContextState AND resets any live Vulkan descriptor set
# binding referencing `vk_handle` back to its valid dummy object BEFORE host destruction.
# kind: 0 = Resource (UBO/VB/IB/SRV-backing), 1 = Sampler, 2 = View (SRV/RTV/DSV).
pub trusted def device_unbind_destroyed_handle!(
  dev_ptr: RawPtr,
  raw_obj: RawPtr,
  vk_handle: UInt64,
  kind: UInt32
)
  return if Ffi.null?(dev_ptr) || Ffi.null?(raw_obj)
  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  ps_p = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :ps]())
  vs_p = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vs]())
  mut flushed = false

  if kind == 0_u32
    ps_cb = Ffi.ptr_add(ps_p, Mem.offset_of[StageBindings, :cb_handles]())
    vs_cb = Ffi.ptr_add(vs_p, Mem.offset_of[StageBindings, :cb_handles]())
    mut i: UInt32 = 0_u32
    while i < 14_u32
      if u_hcmd.read_vtable_slot(ps_cb, i) == raw_obj then u_hcmd.write_vtable_slot!(ps_cb, i, Ffi.null) end
      if u_hcmd.read_vtable_slot(vs_cb, i) == raw_obj then u_hcmd.write_vtable_slot!(vs_cb, i, Ffi.null) end
      i += 1_u32
    end
    vb_base = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_handles]())
    mut v: UInt32 = 0_u32
    while v < 16_u32
      if u_hcmd.read_vtable_slot(vb_base, v) == raw_obj then u_hcmd.write_vtable_slot!(vb_base, v, Ffi.null) end
      v += 1_u32
    end
    if u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :index_buffer]()) == raw_obj
      u_hcmd.write_ptr_at!(cp, Mem.offset_of[Umd11ContextState, :index_buffer](), Ffi.null)
    end
    # Also detach any bound SRV whose backing resource is this destroyed resource
    ps_srv = Ffi.ptr_add(ps_p, Mem.offset_of[StageBindings, :srvs]())
    vs_srv = Ffi.ptr_add(vs_p, Mem.offset_of[StageBindings, :srvs]())
    mut t: UInt32 = 0_u32
    while t < 16_u32
      p_s = u_hcmd.read_vtable_slot(ps_srv, t)
      if !Ffi.null?(p_s) && u_hcmd.read_u32_at(p_s, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC &&
         u_hcmd.read_ptr_at(p_s, Mem.offset_of[Umd11View, :resource_ptr]()) == raw_obj
        u_hcmd.write_vtable_slot!(ps_srv, t, Ffi.null)
        if device_gpu_ready?(dev_ptr)
          reset_desc_slot_to_dummy!(dev_ptr, false, 30_u32 + t, mut flushed)
        end
      end
      v_s = u_hcmd.read_vtable_slot(vs_srv, t)
      if !Ffi.null?(v_s) && u_hcmd.read_u32_at(v_s, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC &&
         u_hcmd.read_ptr_at(v_s, Mem.offset_of[Umd11View, :resource_ptr]()) == raw_obj
        u_hcmd.write_vtable_slot!(vs_srv, t, Ffi.null)
        if device_gpu_ready?(dev_ptr)
          reset_desc_slot_to_dummy!(dev_ptr, true, 30_u32 + t, mut flushed)
        end
      end
      t += 1_u32
    end
  elsif kind == 1_u32
    ps_s = Ffi.ptr_add(ps_p, Mem.offset_of[StageBindings, :samplers]())
    vs_s = Ffi.ptr_add(vs_p, Mem.offset_of[StageBindings, :samplers]())
    mut i: UInt32 = 0_u32
    while i < 16_u32
      if u_hcmd.read_vtable_slot(ps_s, i) == raw_obj then u_hcmd.write_vtable_slot!(ps_s, i, Ffi.null) end
      if u_hcmd.read_vtable_slot(vs_s, i) == raw_obj then u_hcmd.write_vtable_slot!(vs_s, i, Ffi.null) end
      i += 1_u32
    end
  else
    ps_srv = Ffi.ptr_add(ps_p, Mem.offset_of[StageBindings, :srvs]())
    vs_srv = Ffi.ptr_add(vs_p, Mem.offset_of[StageBindings, :srvs]())
    mut i: UInt32 = 0_u32
    while i < 16_u32
      if u_hcmd.read_vtable_slot(ps_srv, i) == raw_obj then u_hcmd.write_vtable_slot!(ps_srv, i, Ffi.null) end
      if u_hcmd.read_vtable_slot(vs_srv, i) == raw_obj then u_hcmd.write_vtable_slot!(vs_srv, i, Ffi.null) end
      i += 1_u32
    end
    rtv_base = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :rtvs]())
    mut r: UInt32 = 0_u32
    while r < 8_u32
      if u_hcmd.read_vtable_slot(rtv_base, r) == raw_obj then u_hcmd.write_vtable_slot!(rtv_base, r, Ffi.null) end
      r += 1_u32
    end
    if u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :dsv]()) == raw_obj
      u_hcmd.write_ptr_at!(cp, Mem.offset_of[Umd11ContextState, :dsv](), Ffi.null)
    end
  end

  return if !device_gpu_ready?(dev_ptr) || vk_handle == 0_u64
  b_start = if kind == 0_u32 then 0_u32 elsif kind == 1_u32 then 14_u32 else 30_u32 end
  b_end = if kind == 0_u32 then 14_u32 elsif kind == 1_u32 then 30_u32 else STAGE_DESC_BINDINGS end
  ps_ch = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_handles]())
  vs_ch = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_handles]())
  mut b = b_start
  while b < b_end
    off8 = b.to_u64 * 8_u64
    if u_hcmd.read_u64_at(ps_ch, off8) == vk_handle
      reset_desc_slot_to_dummy!(dev_ptr, false, b, mut flushed)
    end
    if u_hcmd.read_u64_at(vs_ch, off8) == vk_handle
      reset_desc_slot_to_dummy!(dev_ptr, true, b, mut flushed)
    end
    b += 1_u32
  end
  # Also check cached texel-buffer descriptor set variants for the destroyed handle
  vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variants]())
  vsz = Mem.size_of[TbufDescVariant]()
  vcnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count]())
  vn = if vcnt <= TBUF_VARIANT_CAP then vcnt else TBUF_VARIANT_CAP end
  mut vi: UInt32 = 0_u32
  while vi < vn
    vp = Ffi.ptr_add(vbase, vi.to_u64 * vsz)
    vmask = u_hcmd.read_u32_at(vp, Mem.offset_of[TbufDescVariant, :tbuf_mask]())
    vps_ds = u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_ps_h]())
    vvs_ds = u_hcmd.read_u64_at(vp, Mem.offset_of[TbufDescVariant, :ds_vs_h]())
    vps_ch = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_handles]())
    vvs_ch = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_handles]())
    vps_co = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_cb_off]())
    vvs_co = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_cb_off]())
    vps_cr = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_ps_cb_rng]())
    vvs_cr = Ffi.ptr_add(vp, Mem.offset_of[TbufDescVariant, :ds_vs_cb_rng]())
    mut vb = b_start
    while vb < b_end
      voff8 = vb.to_u64 * 8_u64
      if u_hcmd.read_u64_at(vps_ch, voff8) == vk_handle
        reset_desc_slot_in_set!(dev_ptr, vps_ds, vps_ch, vps_co, vps_cr, vmask, vb, mut flushed)
      end
      if u_hcmd.read_u64_at(vvs_ch, voff8) == vk_handle
        reset_desc_slot_in_set!(dev_ptr, vvs_ds, vvs_ch, vvs_co, vvs_cr, vmask, vb, mut flushed)
      end
      vb += 1_u32
    end
    vi += 1_u32
  end
end

# Direct SHM attach helper for Linux live-RTX integration tests (`HELIOS_LIVE_SHM_PATH`).
pub trusted def device_attach_live_shm_for_test!(
  dev_ptr: RawPtr,
  shm_base: UInt64,
  shm_len: UInt64,
  queue_id: UInt32
) -> Bool
  return false if Ffi.null?(dev_ptr)
  match cc_tr.WinShmTransport.from_mapped_shm(shm_base, shm_len, queue_id)
    when None then false
    when Some(tr0)
      mut tr = tr0
      u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :rpc_lock](), 0_u32)
      u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_lock](), 0_u32)
      tr.set_rpc_lock_addr!(device_rpc_lock_addr(dev_ptr))
      u_hcmd.mem_copy!(
        Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]()),
        Mem.addr_of(tr),
        Mem.size_of[cc_tr.WinShmTransport]()
      )
      u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 1_u32)
      device_init_gpu_session!(dev_ptr)
  end
end

trusted def device_submit_hcmd_and_wait_locked!(dev_ptr: RawPtr, wait_gpu: Bool) -> Bool
  mut rec = device_load_hcmd_rec(dev_ptr)
  return true if rec.cmd_count == 0_u32
  if !rec.finish!
    _ = rec.begin!
    device_store_hcmd_rec!(dev_ptr, rec)
    return false
  end

  hbuf = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_ptr]())
  fence_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_submit_fence]())
  ep_off = Mem.offset_of[Umd11Device, :vk_fence_epoch]()
  epoch = u_hcmd.read_u64_at(dev_ptr, ep_off) + 1_u64
  u_hcmd.write_u64_at!(dev_ptr, ep_off, epoch)

  mut cli = device_load_gpu_cli(dev_ptr)
  _ = cli.reset_fence!(fence_h)
  rc_sub = cli.queue_submit2!(0_u32, 0_u32, fence_h, epoch, hbuf, rec.byte_len)
  mut ok = rc_sub == cc_gw.VK_SUCCESS
  if ok
    cnt_off = Mem.offset_of[Umd11Device, :shm_packets_pushed]()
    u_hcmd.write_u32_at!(dev_ptr, cnt_off, u_hcmd.read_u32_at(dev_ptr, cnt_off) + 1_u32)
  end
  if ok && wait_gpu
    rc_wait = cli.wait_for_fence!(fence_h, GPU_FENCE_TIMEOUT_NS)
    ok = rc_wait == cc_gw.VK_SUCCESS
    if ok
      u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :completed_fence](), epoch)
      # All in-flight GPU work referencing prior descriptor ring slots is complete: reclaim all 8 slots!
      u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_ps_ring_used](), 0_u32)
      u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :ds_vs_ring_used](), 0_u32)
    end
  end
  device_store_gpu_cli!(dev_ptr, cli)

  _ = rec.begin!
  device_store_hcmd_rec!(dev_ptr, rec)
  ok
end

# Submits recorded real DXVK HCMD stream to host physical GPU via OP_VK_QUEUE_SUBMIT2 (0x0200),
# optionally waiting for the real host VkFence (OP_VK_WAIT_FOR_FENCES 0x01E3), then resets recorder.
pub trusted def device_submit_hcmd_and_wait!(dev_ptr: RawPtr, wait_gpu: Bool) -> Bool
  return false if Ffi.null?(dev_ptr)
  return true if !device_gpu_ready?(dev_ptr)
  device_hcmd_lock_acquire!(dev_ptr)
  ok = device_submit_hcmd_and_wait_locked!(dev_ptr, wait_gpu)
  device_hcmd_lock_release!(dev_ptr)
  ok
end

# Ensures an Umd11View's cached VkImageView still matches its resource's current vk_img_h
# (recreates the VkImageView if DXGI RotateResourceIdentities rotated swapchain backbuffers!).
pub trusted def device_ensure_view_vk_handle!(dev_ptr: RawPtr, h_view: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr) || Ffi.null?(h_view)
  iv_h = u_hcmd.read_u64_at(h_view, Mem.offset_of[Umd11View, :host_view_handle]())
  return iv_h if !device_gpu_ready?(dev_ptr)
  res_ptr = u_hcmd.read_ptr_at(h_view, Mem.offset_of[Umd11View, :resource_ptr]())
  return iv_h if Ffi.null?(res_ptr)
  return iv_h if u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC
  cur_img = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_img_h]())
  return iv_h if cur_img == 0_u64
  bound_img = u_hcmd.read_u64_at(h_view, Mem.offset_of[Umd11View, :bound_vk_img_h]())
  return iv_h if iv_h != 0_u64 && bound_img == cur_img

  # Swapchain resource was rotated -> flush in-flight HCMD, create fresh VkImageView for cur_img!
  _ = device_submit_hcmd_and_wait!(dev_ptr, true)
  vk_fmt = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :vk_format]())
  eff_vk_fmt = if vk_fmt != 0_u32
    vk_fmt.to_i32
  else
    rfmt = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_format]())
    if rfmt != 0_u32 then rfmt.to_i32 else u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32 end
  end
  res_dim = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :dimension]())
  view_ty = if res_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE1D
    0_i32
  elsif res_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D
    2_i32
  else
    1_i32
  end
  kind = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :view_kind]())
  res_dxgi = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :dxgi_format]())
  view_dxgi_raw = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :dxgi_format]())
  eff_dxgi = if view_dxgi_raw != 0_u32 then view_dxgi_raw else res_dxgi end
  swz_rgb = u_fmts.dxgi_view_swizzle_rgb(kind, eff_dxgi)
  swz_a = u_fmts.dxgi_view_swizzle_a(kind, eff_dxgi)
  is_depth = kind == 3_u32 ||
    res_dxgi == u_fmts.DXGI_FORMAT_D32_FLOAT ||
    res_dxgi == u_fmts.DXGI_FORMAT_D24_UNORM_S8_UINT ||
    res_dxgi == u_fmts.DXGI_FORMAT_D16_UNORM ||
    res_dxgi == u_fmts.DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
    res_dxgi == u_fmts.DXGI_FORMAT_R24G8_TYPELESS ||
    res_dxgi == u_fmts.DXGI_FORMAT_R32G8X24_TYPELESS
  aspect = if kind == 3_u32 && dxgi_format_has_stencil?(res_dxgi)
    cc_gw.VK_IMAGE_ASPECT_DEPTH | cc_gw.VK_IMAGE_ASPECT_STENCIL
  elsif is_depth
    cc_gw.VK_IMAGE_ASPECT_DEPTH
  else
    cc_gw.VK_IMAGE_ASPECT_COLOR
  end
  res_mips_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :mip_levels]())
  res_mips = if res_mips_r > 0_u32 then res_mips_r else 1_u32 end
  res_layers_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :depth_or_layers]())
  res_layers = if res_dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D then 1_u32 elsif res_layers_r > 0_u32 then res_layers_r else 1_u32 end
  v_fmip_r = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :first_mip]())
  v_fmip = if v_fmip_r < res_mips then v_fmip_r else 0_u32 end
  v_mcnt_r = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :mip_count]())
  max_mips = res_mips - v_fmip
  view_mips = if v_mcnt_r > 0_u32 && v_mcnt_r <= max_mips then v_mcnt_r elsif kind == 2_u32 then max_mips else 1_u32 end
  v_fslice_r = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :first_slice]())
  v_fslice = if v_fslice_r < res_layers then v_fslice_r else 0_u32 end
  v_scnt_r = u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :slice_count]())
  max_slices = res_layers - v_fslice
  view_slices = if v_scnt_r > 0_u32 && v_scnt_r <= max_slices then v_scnt_r else 1_u32 end
  eff_view_ty = if view_ty == 1_i32 && (view_slices > 1_u32 || v_fslice > 0_u32) then 5_i32 else view_ty end

  mut new_iv: UInt64 = 0_u64
  mut cli = device_load_gpu_cli(dev_ptr)
  if cli.create_image_view_swizzled!(cur_img, eff_view_ty, eff_vk_fmt, swz_rgb, swz_rgb, swz_rgb, swz_a, aspect, v_fmip, view_mips, v_fslice, view_slices, mut new_iv) == cc_gw.VK_SUCCESS && new_iv != 0_u64
    if iv_h != 0_u64
      _ = cli.destroy_image_view!(iv_h)
    end
    device_store_gpu_cli!(dev_ptr, cli)
    u_hcmd.write_u64_at!(h_view, Mem.offset_of[Umd11View, :host_view_handle](), new_iv)
    u_hcmd.write_u64_at!(h_view, Mem.offset_of[Umd11View, :bound_vk_img_h](), cur_img)
    return new_iv
  end
  device_store_gpu_cli!(dev_ptr, cli)
  iv_h
end

# Flushes the recorded HCMD stream early if less than `needed_bytes` remain in the 64 KiB buffer.
pub trusted def device_ensure_hcmd_space!(dev_ptr: RawPtr, needed_bytes: UInt64)
  return if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr)
  rec = device_load_hcmd_rec(dev_ptr)
  if rec.byte_len + needed_bytes > HCMD_STREAM_CAP
    _ = device_submit_hcmd_and_wait!(dev_ptr, false)
  end
end

# Transitions a presented/shared VkImage into VK_IMAGE_LAYOUT_GENERAL under hcmd_lock so
# helios-host WDDM scanout copy_image_to_buffer_with_waits!(..., VK_IMAGE_LAYOUT_GENERAL)
# always observes a valid layout (never undefined/black pixels from COLOR_ATTACHMENT_OPTIMAL).
pub trusted def device_transition_resource_to_general!(dev_ptr: RawPtr, res_ptr: RawPtr)
  return if Ffi.null?(dev_ptr) || Ffi.null?(res_ptr) || !device_gpu_ready?(dev_ptr)
  img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout]())
  return if cur_lay == cc_gw.VK_IMAGE_LAYOUT_GENERAL
  raw_ml = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :mip_levels]())
  raw_layers = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :depth_or_layers]())
  ml = if raw_ml > 0_u32 then raw_ml else 1_u32 end
  layers = if raw_layers > 0_u32 then raw_layers else 1_u32 end
  device_hcmd_lock_acquire!(dev_ptr)
  mut rec = device_load_hcmd_rec(dev_ptr)
  if rec.byte_len + 128_u64 > HCMD_STREAM_CAP
    _ = device_submit_hcmd_and_wait_locked!(dev_ptr, false)
    rec = device_load_hcmd_rec(dev_ptr)
  end
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_COLOR_ATTACHMENT_WRITE | VK_ACCESS2_MEMORY_WRITE,
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_READ,
    img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_GENERAL, cc_gw.VK_IMAGE_ASPECT_COLOR,
    0_u32, ml, 0_u32, layers
  )
  device_store_hcmd_rec!(dev_ptr, rec)
  u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
  device_hcmd_lock_release!(dev_ptr)
end

# Looks up or compiles a real host-GPU Vulkan 1.3 Dynamic Rendering graphics pipeline via
# OP_VK_CREATE_GRAPHICS_PIPELINES (0x0196) matching the currently bound shaders, IA layout, MRTs, MSAA & states.
pub trusted def device_get_or_create_gfx_pipeline!(
  dev_ptr: RawPtr,
  vs_vk_h: UInt64,
  ps_vk_h: UInt64,
  req_pl_h: UInt64,
  rt_count: UInt32,
  rtv_vk_fmts: FixedArray[UInt32, 8],
  dsv_vk_fmt: UInt32,
  rt_samples: UInt32,
  a8_rt_mask: UInt32 = 0_u32,
  gs_vk_h: UInt64 = 0_u64,
  hs_vk_h: UInt64 = 0_u64,
  ds_vk_h: UInt64 = 0_u64
) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr) || vs_vk_h == 0_u64
  pl_h = if req_pl_h != 0_u64 then req_pl_h else u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_pipe_layout]()) end
  return 0_u64 if pl_h == 0_u64
  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  il_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :input_layout]())
  il_hash = if !Ffi.null?(il_ptr) then u_hcmd.read_u32_at(il_ptr, Mem.offset_of[Umd11InputLayout, :layout_hash]()) else 0_u32 end
  topo = u_hcmd.read_u32_at(cp, Mem.offset_of[Umd11ContextState, :topology]())
  vb_s_base_k = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_strides]())
  mut vb_strides_hash: UInt32 = 2166136261_u32
  if !Ffi.null?(il_ptr)
    raw_ec_k = u_hcmd.read_u32_at(il_ptr, Mem.offset_of[Umd11InputLayout, :elem_count]())
    ec_k = if raw_ec_k <= 16_u32 then raw_ec_k else 16_u32 end
    elems_k = Ffi.ptr_add(il_ptr, Mem.offset_of[Umd11InputLayout, :elems]())
    esz_k = Mem.size_of[Umd11VertexElem]()
    mut seen_k: UInt32 = 0_u32
    mut ek: UInt32 = 0_u32
    while ek < ec_k
      sl_k = u_hcmd.read_u32_at(Ffi.ptr_add(elems_k, ek.to_u64 * esz_k), Mem.offset_of[Umd11VertexElem, :input_slot]())
      if sl_k < 16_u32
        sb_k = 1_u32 << sl_k
        if (seen_k & sb_k) == 0_u32
          seen_k = seen_k | sb_k
          st_k = u_hcmd.read_u32_at(vb_s_base_k, sl_k.to_u64 * 4_u64)
          vb_strides_hash = (vb_strides_hash ^ (sl_k | (st_k << 8_u32))) * 16777619_u32
        end
      end
      ek += 1_u32
    end
  else
    vb_strides_hash = u_hcmd.read_u32_at(vb_s_base_k, 0_u64)
  end

  eff_samples = if rt_samples == 2_u32 || rt_samples == 4_u32 || rt_samples == 8_u32 then rt_samples else 1_u32 end
  eff_rt_cnt = mrt_clamp_rt_count(rt_count)
  eff_a8_mask = a8_rt_mask & 0xFF_u32

  # Rasterizer state + MSAA sample count (D3D11 default: Fill=Solid, Cull=BACK(3)->2, FrontCCW=0->CW(1))
  rs_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :rast_state]())
  cull_d3d = if !Ffi.null?(rs_ptr) then u_hcmd.read_u32_at(rs_ptr, Mem.offset_of[Umd11RasterizerState, :cull_mode]()) else 3_u32 end
  front_ccw = if !Ffi.null?(rs_ptr) then u_hcmd.read_u32_at(rs_ptr, Mem.offset_of[Umd11RasterizerState, :front_ccw]()) else 0_u32 end
  fill_d3d = if !Ffi.null?(rs_ptr) then u_hcmd.read_u32_at(rs_ptr, Mem.offset_of[Umd11RasterizerState, :fill_mode]()) else 3_u32 end
  rast_key = (cull_d3d & 0xF_u32) | ((front_ccw & 1_u32) << 4_u32) | ((fill_d3d & 0xF_u32) << 8_u32) | ((eff_samples & 0xF_u32) << 12_u32)

  # Per-RT blend state (D3D11 default: blend disabled, ONE/ZERO/ADD, write mask 0xF).
  # Honors IndependentBlendEnable across all 8 RTV slots AND per-RT DXGI_FORMAT_A8_UNORM alpha->R8 remap!
  bs_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :blend_state]())
  ind_blend = if !Ffi.null?(bs_ptr) then u_hcmd.read_u32_at(bs_ptr, Mem.offset_of[Umd11BlendState, :independent_blend]()) else 0_u32 end
  rts_base = if !Ffi.null?(bs_ptr) then Ffi.ptr_add(bs_ptr, Mem.offset_of[Umd11BlendState, :rts]()) else Ffi.null end
  rt_bs_sz = Mem.size_of[Umd11RtBlendDesc]()

  mut norm_fmts: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  mut blend_keys: FixedArray[UInt32, 8] = FixedArray.filled(0_u32)
  mut rt_blend_atts: FixedArray[cc_gw.VkColorBlendAtt, 8] = FixedArray.filled(cc_gw.VkColorBlendAtt.opaque)
  mut rbi: UInt32 = 0_u32
  while rbi < eff_rt_cnt
    ri = rbi.to_i64
    norm_fmts[ri] = rtv_vk_fmts[ri]
    is_a8_i = (eff_a8_mask & (1_u32 << rbi)) != 0_u32
    src_slot = mrt_effective_blend_slot(rbi, ind_blend)
    mut r_bl: UInt32 = 0_u32
    mut raw_wm: UInt32 = 0xF_u32
    mut raw_sc: UInt32 = 1_u32
    mut raw_dc: UInt32 = 0_u32
    mut raw_cop: UInt32 = 0_u32
    mut r_sa: UInt32 = 1_u32
    mut r_da: UInt32 = 0_u32
    mut r_aop: UInt32 = 0_u32
    if !Ffi.null?(rts_base)
      rp = Ffi.ptr_add(rts_base, src_slot.to_u64 * rt_bs_sz)
      r_bl = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :blend_enable]())
      raw_wm = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :write_mask]())
      raw_sc = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :src_color]())
      raw_dc = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :dst_color]())
      raw_cop = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :color_op]())
      r_sa = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :src_alpha]())
      r_da = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :dst_alpha]())
      r_aop = u_hcmd.read_u32_at(rp, Mem.offset_of[Umd11RtBlendDesc, :alpha_op]())
    end
    eff_wm = if is_a8_i then u_fmts.a8_rt_write_mask_to_r8(raw_wm) else raw_wm end
    eff_sc = if is_a8_i then u_fmts.a8_rt_blend_factor_to_r8(r_sa) else raw_sc end
    eff_dc = if is_a8_i then u_fmts.a8_rt_blend_factor_to_r8(r_da) else raw_dc end
    eff_cop = if is_a8_i then r_aop else raw_cop end
    blend_keys[ri] = (r_bl & 1_u32) | ((eff_wm & 0xF_u32) << 1_u32) |
      ((eff_sc & 0x1F_u32) << 5_u32) | ((eff_dc & 0x1F_u32) << 10_u32) | ((eff_cop & 0x7_u32) << 15_u32) |
      ((r_sa & 0x1F_u32) << 18_u32) | ((r_da & 0x1F_u32) << 23_u32) | ((r_aop & 0x7_u32) << 28_u32)
    if r_bl != 0_u32
      rt_blend_atts[ri] = cc_gw.VkColorBlendAtt.new(
        blend_enable: 1_u32,
        src_color: eff_sc,
        dst_color: eff_dc,
        color_op: eff_cop,
        src_alpha: r_sa,
        dst_alpha: r_da,
        alpha_op: r_aop,
        write_mask: eff_wm & 0xF_u32
      )
    else
      mut ba = cc_gw.VkColorBlendAtt.opaque
      ba.write_mask = eff_wm & 0xF_u32
      rt_blend_atts[ri] = ba
    end
    rbi += 1_u32
  end

  # Depth-stencil state (only enable depth/stencil tests when a compatible DSV is bound!)
  ds_ptr = u_hcmd.read_ptr_at(cp, Mem.offset_of[Umd11ContextState, :ds_state]())
  d_en = if dsv_vk_fmt != 0_u32 && !Ffi.null?(ds_ptr) then u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :depth_enable]()) else 0_u32 end
  d_wr = if dsv_vk_fmt != 0_u32 && !Ffi.null?(ds_ptr) then u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :depth_write_mask]()) else 0_u32 end
  d_fn = if dsv_vk_fmt != 0_u32 && !Ffi.null?(ds_ptr) then u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :depth_func]()) else 2_u32 end
  has_st_fmt = vk_format_has_stencil?(dsv_vk_fmt)
  st_en = if has_st_fmt && !Ffi.null?(ds_ptr) then u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :stencil_enable]()) else 0_u32 end
  ds_key = if dsv_vk_fmt != 0_u32 && !Ffi.null?(ds_ptr)
    u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :state_hash]())
  else
    0_u32
  end

  # Check 64-entry cache (exact MRT format + per-RT blend key comparison)
  cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache_count]())
  cache_base = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache]())
  esize = Mem.size_of[Umd11PipeCacheEntry]()
  n_chk = if cnt <= PIPE_CACHE_CAP then cnt else PIPE_CACHE_CAP end
  mut ci: UInt32 = 0_u32
  while ci < n_chk
    ep = Ffi.ptr_add(cache_base, ci.to_u64 * esize)
    if u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :vs_h]()) == vs_vk_h &&
       u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :ps_h]()) == ps_vk_h &&
       u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :gs_h]()) == gs_vk_h &&
       u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :hs_h]()) == hs_vk_h &&
       u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :ds_h]()) == ds_vk_h &&
       u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :pl_h]()) == pl_h &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :il_hash]()) == il_hash &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :rt_count]()) == eff_rt_cnt &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :dsv_vk_fmt]()) == dsv_vk_fmt &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :topology]()) == topo &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :vb0_stride]()) == vb_strides_hash &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :rast_key]()) == rast_key &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :ds_key]()) == ds_key &&
       u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :a8_mask]()) == eff_a8_mask
      fmts_p = Ffi.ptr_add(ep, Mem.offset_of[Umd11PipeCacheEntry, :rt_fmts]())
      bks_p = Ffi.ptr_add(ep, Mem.offset_of[Umd11PipeCacheEntry, :blend_keys]())
      mut mrt_match = true
      mut mi: UInt32 = 0_u32
      while mi < eff_rt_cnt
        if u_hcmd.read_u32_at(fmts_p, mi.to_u64 * 4_u64) != norm_fmts[mi.to_i64] ||
           u_hcmd.read_u32_at(bks_p, mi.to_u64 * 4_u64) != blend_keys[mi.to_i64]
          mrt_match = false
          break
        end
        mi += 1_u32
      end
      if mrt_match
        return u_hcmd.read_u64_at(ep, Mem.offset_of[Umd11PipeCacheEntry, :vk_pipe_h]())
      end
    end
    ci += 1_u32
  end

  # Cache miss -> construct exact VkGfxPipelineDynSpec with all `eff_rt_cnt` color formats & blend states!
  mut spec = cc_gw.VkGfxPipelineDynSpec.create(vs_vk_h, ps_vk_h, pl_h, 0_i32)
  spec.gs_shader = gs_vk_h
  spec.hs_shader = hs_vk_h
  spec.ds_shader = ds_vk_h
  spec.color_att_count = eff_rt_cnt
  mut si: UInt32 = 0_u32
  while si < eff_rt_cnt
    sidx = si.to_i64
    spec.color_fmts[sidx] = norm_fmts[sidx].to_i32
    spec.blend_atts[sidx] = rt_blend_atts[sidx]
    si += 1_u32
  end
  spec.dyn_blend_constants = true
  spec.dyn_stencil_reference = true
  patch_cp = d3d11_topology_patch_control_points(topo)
  if patch_cp > 0_u32
    spec.topology = cc_gw.VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
    spec.patch_control_points = patch_cp
  else
    spec.topology = d3d11_topology_to_vk(topo)
  end
  spec.polygon_mode = if fill_d3d == 2_u32 then 1_i32 else 0_i32 end
  spec.cull_mode = d3d11_cull_mode_to_vk(cull_d3d)
  # Under negative-height Vulkan viewport, D3D11 FrontCounterClockwise=FALSE maps directly to VK_FRONT_FACE_CLOCKWISE (1)!
  spec.front_face = if front_ccw != 0_u32 then 0_i32 else 1_i32 end
  spec.rasterization_samples = eff_samples
  spec.depth_fmt = dsv_vk_fmt.to_i32
  spec.stencil_fmt = if has_st_fmt then dsv_vk_fmt.to_i32 else 0_i32 end
  spec.depth_test = d_en != 0_u32
  spec.depth_write = d_wr != 0_u32
  spec.depth_compare_op = d3d11_comparison_func_to_vk(d_fn)
  spec.stencil_test = st_en != 0_u32
  if st_en != 0_u32 && !Ffi.null?(ds_ptr)
    rm = u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :stencil_read_mask]()) & 0xFF_u32
    wm = u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :stencil_write_mask]()) & 0xFF_u32
    fe = u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :front_enable]())
    be = u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :back_enable]())
    if fe != 0_u32
      spec.front_stencil = cc_gw.VkStencilOpState.new(
        fail_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :front_fail_op]())),
        pass_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :front_pass_op]())),
        depth_fail_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :front_depth_fail_op]())),
        compare_op: d3d11_comparison_func_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :front_func]())).to_u32,
        compare_mask: rm,
        write_mask: wm,
        reference: 0_u32
      )
    end
    if be != 0_u32
      spec.back_stencil = cc_gw.VkStencilOpState.new(
        fail_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :back_fail_op]())),
        pass_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :back_pass_op]())),
        depth_fail_op: d3d11_stencil_op_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :back_depth_fail_op]())),
        compare_op: d3d11_comparison_func_to_vk(u_hcmd.read_u32_at(ds_ptr, Mem.offset_of[Umd11DepthStencilState, :back_func]())).to_u32,
        compare_mask: rm,
        write_mask: wm,
        reference: 0_u32
      )
    end
  end

  # Populate vertex bindings & attributes from bound Umd11InputLayout + bound vb_strides
  if !Ffi.null?(il_ptr)
    raw_ec = u_hcmd.read_u32_at(il_ptr, Mem.offset_of[Umd11InputLayout, :elem_count]())
    ec = if raw_ec <= 16_u32 then raw_ec else 16_u32 end
    elems_base = Ffi.ptr_add(il_ptr, Mem.offset_of[Umd11InputLayout, :elems]())
    elem_sz = Mem.size_of[Umd11VertexElem]()
    vb_s_base = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :vb_strides]())
    mut slot_seen_mask: UInt32 = 0_u32
    mut vb_cnt: UInt32 = 0_u32
    mut va_cnt: UInt32 = 0_u32
    mut ei: UInt32 = 0_u32
    while ei < ec
      ep = Ffi.ptr_add(elems_base, ei.to_u64 * elem_sz)
      slot = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :input_slot]())
      boff = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :byte_offset]())
      vfmt = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :vk_format]())
      scls = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :input_slot_class]())
      ireg = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :input_register]())
      if vfmt != 0_u32 && slot < 16_u32 && va_cnt < 32_u32
        spec.vas[va_cnt.to_i64] = cc_gw.VkVertexAttr.new(
          location: ireg, binding: slot, format: vfmt.to_i32, offset: boff
        )
        va_cnt += 1_u32
        sbit = 1_u32 << slot
        if (slot_seen_mask & sbit) == 0_u32 && vb_cnt < 16_u32
          slot_seen_mask = slot_seen_mask | sbit
          stride = u_hcmd.read_u32_at(vb_s_base, slot.to_u64 * 4_u64)
          spec.vbs[vb_cnt.to_i64] = cc_gw.VkVertexBinding.new(
            binding: slot, stride: stride, input_rate: if scls != 0_u32 then 1_i32 else 0_i32 end
          )
          vb_cnt += 1_u32
        end
      end
      ei += 1_u32
    end
    spec.vb_count = vb_cnt
    spec.va_count = va_cnt
  end

  mut pipe_h: UInt64 = 0_u64
  mut cli = device_load_gpu_cli(dev_ptr)
  rc = cli.create_graphics_pipeline_dyn!(spec, mut pipe_h)
  device_store_gpu_cli!(dev_ptr, cli)
  return 0_u64 if rc != cc_gw.VK_SUCCESS || pipe_h == 0_u64

  # Insert into cache (flush & wait BEFORE evicting slot 0 so in-flight HCMD never UAFs old_ph!)
  mut dst_slot = n_chk
  if dst_slot >= PIPE_CACHE_CAP
    ev_p = Ffi.ptr_add(cache_base, 0_u64)
    old_ph = u_hcmd.read_u64_at(ev_p, Mem.offset_of[Umd11PipeCacheEntry, :vk_pipe_h]())
    if old_ph != 0_u64
      _ = device_submit_hcmd_and_wait!(dev_ptr, true)
      mut cli2 = device_load_gpu_cli(dev_ptr)
      _ = cli2.destroy_pipeline!(old_ph)
      device_store_gpu_cli!(dev_ptr, cli2)
    end
    dst_slot = 0_u32
  else
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache_count](), dst_slot + 1_u32)
  end
  mut entry = Umd11PipeCacheEntry.new(
    vs_h: vs_vk_h, ps_h: ps_vk_h, gs_h: gs_vk_h, hs_h: hs_vk_h, ds_h: ds_vk_h,
    pl_h: pl_h, il_hash: il_hash,
    rt_count: eff_rt_cnt, rt_fmts: norm_fmts, dsv_vk_fmt: dsv_vk_fmt,
    topology: topo, vb0_stride: vb_strides_hash, rast_key: rast_key,
    blend_keys: blend_keys, ds_key: ds_key, a8_mask: eff_a8_mask,
    vk_pipe_h: pipe_h
  )
  u_hcmd.mem_copy!(Ffi.ptr_add(cache_base, dst_slot.to_u64 * esize), Mem.addr_of(entry), esize)
  pipe_h
end

# Computes bitmasks of VS input registers whose bound Umd11InputLayout element format is
# SINT32 (bit -> out_sint_mask) or UINT32 (bit -> out_uint_mask).
pub trusted def input_layout_int_masks(il_ptr: RawPtr, mut out_sint_mask: UInt32, mut out_uint_mask: UInt32)
  out_sint_mask = 0_u32
  out_uint_mask = 0_u32
  return if Ffi.null?(il_ptr)
  raw_ec = u_hcmd.read_u32_at(il_ptr, Mem.offset_of[Umd11InputLayout, :elem_count]())
  ec = if raw_ec <= 16_u32 then raw_ec else 16_u32 end
  elems_base = Ffi.ptr_add(il_ptr, Mem.offset_of[Umd11InputLayout, :elems]())
  elem_sz = Mem.size_of[Umd11VertexElem]()
  mut i: UInt32 = 0_u32
  while i < ec
    ep = Ffi.ptr_add(elems_base, i.to_u64 * elem_sz)
    vfmt = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :vk_format]())
    ireg = u_hcmd.read_u32_at(ep, Mem.offset_of[Umd11VertexElem, :input_register]())
    if vfmt != 0_u32 && ireg < 32_u32
      cty = u_fmts.vk_format_vertex_comp_type(vfmt)
      if cty == 2_u32
        out_sint_mask = out_sint_mask | (1_u32 << ireg)
      elsif cty == 1_u32
        out_uint_mask = out_uint_mask | (1_u32 << ireg)
      end
    end
    i += 1_u32
  end
end

# Resolves the exact host VkShaderModule for `vs_obj` given the currently bound InputLayout `il_ptr`.
# Float-only InputLayouts return `host_module_handle` in O(1); integer InputLayouts (Direct2D/DirectWrite
# glyph VS with R16G16_SINT / R32G32_SINT) lazily compile & cache a typed SPIR-V variant on `alt_module_handle`.
pub trusted def device_resolve_vs_module!(dev_ptr: RawPtr, vs_obj: RawPtr, il_ptr: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr) || Ffi.null?(vs_obj)
  base_h = u_hcmd.read_u64_at(vs_obj, Mem.offset_of[Umd11Shader, :host_module_handle]())
  mut need_sint: UInt32 = 0_u32
  mut need_uint: UInt32 = 0_u32
  input_layout_int_masks(il_ptr, mut need_sint, mut need_uint)
  return base_h if need_sint == 0_u32 && need_uint == 0_u32

  alt_h = u_hcmd.read_u64_at(vs_obj, Mem.offset_of[Umd11Shader, :alt_module_handle]())
  cur_sint = u_hcmd.read_u32_at(vs_obj, Mem.offset_of[Umd11Shader, :alt_sint_mask]())
  cur_uint = u_hcmd.read_u32_at(vs_obj, Mem.offset_of[Umd11Shader, :alt_uint_mask]())
  return alt_h if alt_h != 0_u64 && cur_sint == need_sint && cur_uint == need_uint

  raw_code = u_hcmd.read_ptr_at(vs_obj, Mem.offset_of[Umd11Shader, :raw_code_ptr]())
  return base_h if Ffi.null?(raw_code)
  raw_in = u_hcmd.read_ptr_at(vs_obj, Mem.offset_of[Umd11Shader, :raw_in_sigs_ptr]())
  raw_in_cnt = u_hcmd.read_u32_at(vs_obj, Mem.offset_of[Umd11Shader, :raw_in_sigs_cnt]())
  raw_out = u_hcmd.read_ptr_at(vs_obj, Mem.offset_of[Umd11Shader, :raw_out_sigs_ptr]())
  raw_out_cnt = u_hcmd.read_u32_at(vs_obj, Mem.offset_of[Umd11Shader, :raw_out_sigs_cnt]())
  mut sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: raw_in, NumInputSignatureEntries: raw_in_cnt,
    pOutputSignature: raw_out, NumOutputSignatureEntries: raw_out_cnt
  )
  mut spv_ptr: RawPtr = Ffi.null
  mut spv_len: UInt32 = 0_u32
  mut h32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  ok = invoke_shader_compiler_typed_hook(
    raw_code, Mem.addr_of(sigs), STAGE_VS, need_sint, need_uint,
    Mem.addr_of(spv_ptr), Mem.addr_of(spv_len), Mem.addr_of(h32)
  )
  return base_h if ok == 0_i32 || Ffi.null?(spv_ptr) || spv_len < 20_u32

  mut new_h: UInt64 = 0_u64
  if device_gpu_ready?(dev_ptr)
    mut cli = device_load_gpu_cli(dev_ptr)
    rc_sh = cli.create_shader_module_cached!(spv_ptr, spv_len.to_u64, mut new_h)
    device_store_gpu_cli!(dev_ptr, cli)
    if rc_sh != cc_gw.VK_SUCCESS then new_h = 0_u64 end
  end
  cc_heap.win_heap_free(spv_ptr, spv_len.to_u64, 16_u64)
  return base_h if new_h == 0_u64

  if alt_h != 0_u64 && device_gpu_ready?(dev_ptr)
    _ = device_submit_hcmd_and_wait!(dev_ptr, true)
    mut cli2 = device_load_gpu_cli(dev_ptr)
    _ = cli2.destroy_shader_module!(alt_h)
    device_store_gpu_cli!(dev_ptr, cli2)
  end
  u_hcmd.write_u64_at!(vs_obj, Mem.offset_of[Umd11Shader, :alt_module_handle](), new_h)
  u_hcmd.write_u32_at!(vs_obj, Mem.offset_of[Umd11Shader, :alt_sint_mask](), need_sint)
  u_hcmd.write_u32_at!(vs_obj, Mem.offset_of[Umd11Shader, :alt_uint_mask](), need_uint)
  new_h
end

# Resolves the exact host VkShaderModule for `ps_obj`: returns `host_module_handle` in O(1) for normal RTVs,
# or lazily compiles & caches an A8-alpha-splat variant (`o0 = vec4(o0.a)`) on `alt_module_handle` when
# rendering to DXGI_FORMAT_A8_UNORM backed by VK_FORMAT_R8_UNORM (Win11 XAML / Direct2D glyph atlases!).
pub trusted def device_resolve_ps_module!(dev_ptr: RawPtr, ps_obj: RawPtr, is_a8_rt: Bool) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr) || Ffi.null?(ps_obj)
  base_h = u_hcmd.read_u64_at(ps_obj, Mem.offset_of[Umd11Shader, :host_module_handle]())
  return base_h if !is_a8_rt

  alt_h = u_hcmd.read_u64_at(ps_obj, Mem.offset_of[Umd11Shader, :alt_module_handle]())
  cur_flag = u_hcmd.read_u32_at(ps_obj, Mem.offset_of[Umd11Shader, :alt_sint_mask]())
  return alt_h if alt_h != 0_u64 && cur_flag == 1_u32

  raw_code = u_hcmd.read_ptr_at(ps_obj, Mem.offset_of[Umd11Shader, :raw_code_ptr]())
  return base_h if Ffi.null?(raw_code)
  raw_in = u_hcmd.read_ptr_at(ps_obj, Mem.offset_of[Umd11Shader, :raw_in_sigs_ptr]())
  raw_in_cnt = u_hcmd.read_u32_at(ps_obj, Mem.offset_of[Umd11Shader, :raw_in_sigs_cnt]())
  raw_out = u_hcmd.read_ptr_at(ps_obj, Mem.offset_of[Umd11Shader, :raw_out_sigs_ptr]())
  raw_out_cnt = u_hcmd.read_u32_at(ps_obj, Mem.offset_of[Umd11Shader, :raw_out_sigs_cnt]())
  mut sigs = u_ddi.D3d10DdiArgStageIoSignatures.new(
    pInputSignature: raw_in, NumInputSignatureEntries: raw_in_cnt,
    pOutputSignature: raw_out, NumOutputSignatureEntries: raw_out_cnt
  )
  mut spv_ptr: RawPtr = Ffi.null
  mut spv_len: UInt32 = 0_u32
  mut h32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  ok = invoke_shader_compiler_typed_hook(
    raw_code, Mem.addr_of(sigs), STAGE_PS, 1_u32, 0_u32,
    Mem.addr_of(spv_ptr), Mem.addr_of(spv_len), Mem.addr_of(h32)
  )
  return base_h if ok == 0_i32 || Ffi.null?(spv_ptr) || spv_len < 20_u32

  mut new_h: UInt64 = 0_u64
  if device_gpu_ready?(dev_ptr)
    mut cli = device_load_gpu_cli(dev_ptr)
    rc_sh = cli.create_shader_module_cached!(spv_ptr, spv_len.to_u64, mut new_h)
    device_store_gpu_cli!(dev_ptr, cli)
    if rc_sh != cc_gw.VK_SUCCESS then new_h = 0_u64 end
  end
  cc_heap.win_heap_free(spv_ptr, spv_len.to_u64, 16_u64)
  return base_h if new_h == 0_u64

  if alt_h != 0_u64 && device_gpu_ready?(dev_ptr)
    _ = device_submit_hcmd_and_wait!(dev_ptr, true)
    mut cli2 = device_load_gpu_cli(dev_ptr)
    _ = cli2.destroy_shader_module!(alt_h)
    device_store_gpu_cli!(dev_ptr, cli2)
  end
  u_hcmd.write_u64_at!(ps_obj, Mem.offset_of[Umd11Shader, :alt_module_handle](), new_h)
  u_hcmd.write_u32_at!(ps_obj, Mem.offset_of[Umd11Shader, :alt_sint_mask](), 1_u32)
  new_h
end

# ============================================================================
# 6.5 Compute Shader (CS), UAV, ClearUAV & GenerateMips Real Vulkan Execution
# ============================================================================

pub def cs_desc_binding_type(idx: UInt32, tbuf_mask: UInt32, ssbo_srv_mask: UInt32, uav_img_mask: UInt32) -> Int32
  if idx < 14_u32
    VK_DESC_TYPE_UNIFORM_BUFFER
  elsif idx < 30_u32
    VK_DESC_TYPE_SAMPLER
  elsif idx < 46_u32
    slot = idx - 30_u32
    if (tbuf_mask & (1_u32 << slot)) != 0_u32
      VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER
    elsif (ssbo_srv_mask & (1_u32 << slot)) != 0_u32
      VK_DESC_TYPE_STORAGE_BUFFER
    else
      VK_DESC_TYPE_SAMPLED_IMAGE
    end
  elsif idx < 54_u32
    uav_slot = idx - 46_u32
    if (uav_img_mask & (1_u32 << uav_slot)) != 0_u32
      VK_DESC_TYPE_STORAGE_IMAGE
    else
      VK_DESC_TYPE_STORAGE_BUFFER
    end
  else
    VK_DESC_TYPE_STORAGE_BUFFER
  end
end

# Lazily allocates the Compute Shader descriptor pool and 1x1 GENERAL dummy storage image.
trusted def device_ensure_cs_infra!(dev_ptr: RawPtr) -> Bool
  return false if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr)
  existing_dp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_cs_desc_pool]())
  existing_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_iv]())
  return true if existing_dp != 0_u64 && existing_iv != 0_u64

  mut cli = device_load_gpu_cli(dev_ptr)
  mut dp_h = existing_dp
  mut stor_img = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img]())
  mut stor_mem = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img_mem]())
  mut stor_iv = existing_iv
  mut ok = true

  if dp_h == 0_u64
    mut pool_sizes: FixedArray[UInt32, 12] = FixedArray.filled(0_u32)
    pool_sizes[0] = VK_DESC_TYPE_UNIFORM_BUFFER.to_u32;       pool_sizes[1] = 224_u32
    pool_sizes[2] = VK_DESC_TYPE_SAMPLER.to_u32;              pool_sizes[3] = 256_u32
    pool_sizes[4] = VK_DESC_TYPE_SAMPLED_IMAGE.to_u32;        pool_sizes[5] = 256_u32
    pool_sizes[6] = VK_DESC_TYPE_UNIFORM_TEXEL_BUFFER.to_u32; pool_sizes[7] = 128_u32
    pool_sizes[8] = VK_DESC_TYPE_STORAGE_IMAGE.to_u32;        pool_sizes[9] = 128_u32
    pool_sizes[10] = VK_DESC_TYPE_STORAGE_BUFFER.to_u32;      pool_sizes[11] = 512_u32
    ok = cli.create_desc_pool!(0_u32, 16_u32, Mem.addr_of(pool_sizes), 6_u32, mut dp_h) == cc_gw.VK_SUCCESS && dp_h != 0_u64
  end

  mut need_init_img = false
  if ok && stor_iv == 0_u64
    mut reqs = cc_gw.VkMemReqs.empty
    ok = cli.create_image!(0_u32, 1_i32, u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 1_u32, 0_i32, cc_gw.VK_IMAGE_USAGE_STORAGE | cc_gw.VK_IMAGE_USAGE_TRANSFER_DST, 0_i32, mut stor_img) == cc_gw.VK_SUCCESS && stor_img != 0_u64
    if ok
      ok = cli.get_image_mem_reqs!(stor_img, mut reqs) == cc_gw.VK_SUCCESS
    end
    if ok
      mt_dl = cli.find_device_local_mt(reqs.memory_type_bits)
      sz_img = if reqs.size > 0_u64 then reqs.size else 256_u64 end
      ok = cli.allocate_memory!(sz_img, mt_dl, 0_u32, stor_img, 0_u64, mut stor_mem) == cc_gw.VK_SUCCESS && stor_mem != 0_u64
    end
    if ok
      ok = cli.bind_image_memory2!(stor_img, stor_mem, 0_u64) == cc_gw.VK_SUCCESS
    end
    if ok
      ok = cli.create_image_view!(stor_img, 1_i32, u_fmts.VK_FORMAT_R8G8B8A8_UNORM.to_i32, cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32, mut stor_iv) == cc_gw.VK_SUCCESS && stor_iv != 0_u64
      need_init_img = ok
    end
  end

  if !ok
    if stor_iv != 0_u64 && existing_iv == 0_u64 then _ = cli.destroy_image_view!(stor_iv) end
    if stor_img != 0_u64 && existing_iv == 0_u64 then _ = cli.destroy_image!(stor_img) end
    if stor_mem != 0_u64 && existing_iv == 0_u64 then _ = cli.free_memory!(stor_mem) end
    if dp_h != 0_u64 && existing_dp == 0_u64 then _ = cli.destroy_desc_pool!(dp_h) end
    device_store_gpu_cli!(dev_ptr, cli)
    return false
  end

  device_store_gpu_cli!(dev_ptr, cli)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_cs_desc_pool](), dp_h)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img](), stor_img)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img_mem](), stor_mem)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_iv](), stor_iv)

  if need_init_img
    device_ensure_hcmd_space!(dev_ptr, 256_u64)
    mut rec = device_load_hcmd_rec(dev_ptr)
    _ = rec.cmd_pipeline_barrier2_image64!(
      VK_STAGE2_ALL_COMMANDS, 0_u64,
      VK_STAGE2_COMPUTE_SHADER, VK_ACCESS2_SHADER_READ | VK_ACCESS2_SHADER_WRITE,
      stor_img, cc_gw.VK_IMAGE_LAYOUT_UNDEFINED, cc_gw.VK_IMAGE_LAYOUT_GENERAL,
      cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, 1_u32
    )
    device_store_hcmd_rec!(dev_ptr, rec)
  end
  true
end

# Resolves or creates a cached Compute Shader (DSL, PipelineLayout, DescriptorSet) matching
# the shader's exact (tbuf_mask, ssbo_srv_mask, uav_img_mask) ABI_DXBC_CS descriptor types.
trusted def device_get_or_create_cs_variant!(
  dev_ptr: RawPtr,
  raw_tbuf_mask: UInt32,
  raw_ssbo_srv_mask: UInt32,
  raw_uav_img_mask: UInt32
) -> RawPtr
  tbuf_mask = raw_tbuf_mask & 0xFFFF_u32
  ssbo_srv_mask = raw_ssbo_srv_mask & 0xFFFF_u32
  uav_img_mask = raw_uav_img_mask & 0xFF_u32
  return Ffi.null if Ffi.null?(dev_ptr) || !device_ensure_cs_infra!(dev_ptr)

  vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :cs_variants]())
  vsz = Mem.size_of[CsDescVariant]()
  cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :cs_variant_count]())
  n = if cnt <= CS_VARIANT_CAP then cnt else CS_VARIANT_CAP end
  mut i: UInt32 = 0_u32
  while i < n
    vp = Ffi.ptr_add(vbase, i.to_u64 * vsz)
    if u_hcmd.read_u32_at(vp, Mem.offset_of[CsDescVariant, :tbuf_mask]()) == tbuf_mask &&
       u_hcmd.read_u32_at(vp, Mem.offset_of[CsDescVariant, :ssbo_srv_mask]()) == ssbo_srv_mask &&
       u_hcmd.read_u32_at(vp, Mem.offset_of[CsDescVariant, :uav_img_mask]()) == uav_img_mask
      return vp
    end
    i += 1_u32
  end
  return Ffi.null if n >= CS_VARIANT_CAP

  mut dsl_bindings: FixedArray[UInt32, 248] = FixedArray.filled(0_u32)
  mut bi: UInt32 = 0_u32
  while bi < CS_DESC_BINDINGS
    base = (bi * 4_u32).to_i64
    dsl_bindings[base] = cs_desc_slot_binding(bi)
    dsl_bindings[base + 1] = cs_desc_binding_type(bi, tbuf_mask, ssbo_srv_mask, uav_img_mask).to_u32
    dsl_bindings[base + 2] = 1_u32
    dsl_bindings[base + 3] = VK_SHADER_STAGE_COMPUTE
    bi += 1_u32
  end

  dp_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_cs_desc_pool]())
  mut cli = device_load_gpu_cli(dev_ptr)
  mut dsl_h: UInt64 = 0_u64
  mut pl_h: UInt64 = 0_u64
  mut ds_h: UInt64 = 0_u64
  mut ok = cli.create_desc_set_layout!(0_u32, Mem.addr_of(dsl_bindings), CS_DESC_BINDINGS, mut dsl_h) == cc_gw.VK_SUCCESS && dsl_h != 0_u64
  if ok
    mut sets_arr: FixedArray[UInt64, 1] = FixedArray.filled(dsl_h)
    ok = cli.create_pipeline_layout!(0_u32, Mem.addr_of(sets_arr), 1_u32, Ffi.null, 0_u32, mut pl_h) == cc_gw.VK_SUCCESS && pl_h != 0_u64
  end
  if ok
    ok = cli.allocate_desc_set!(dp_h, dsl_h, mut ds_h) == cc_gw.VK_SUCCESS && ds_h != 0_u64
  end
  if !ok
    if pl_h != 0_u64 then _ = cli.destroy_pipeline_layout!(pl_h) end
    if dsl_h != 0_u64 then _ = cli.destroy_desc_set_layout!(dsl_h) end
    device_store_gpu_cli!(dev_ptr, cli)
    return Ffi.null
  end
  device_store_gpu_cli!(dev_ptr, cli)

  vp = Ffi.ptr_add(vbase, n.to_u64 * vsz)
  u_hcmd.write_u32_at!(vp, Mem.offset_of[CsDescVariant, :tbuf_mask](), tbuf_mask)
  u_hcmd.write_u32_at!(vp, Mem.offset_of[CsDescVariant, :ssbo_srv_mask](), ssbo_srv_mask)
  u_hcmd.write_u32_at!(vp, Mem.offset_of[CsDescVariant, :uav_img_mask](), uav_img_mask)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[CsDescVariant, :dsl_h](), dsl_h)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[CsDescVariant, :pl_h](), pl_h)
  u_hcmd.write_u64_at!(vp, Mem.offset_of[CsDescVariant, :ds_h](), ds_h)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :cs_variant_count](), n + 1_u32)
  vp
end

# Creates (or returns cached) real Vulkan compute pipeline for a compiled Umd11Shader (STAGE_CS).
pub trusted def device_ensure_compute_pipeline!(dev_ptr: RawPtr, cs_obj: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr) || Ffi.null?(cs_obj) || !device_gpu_ready?(dev_ptr)
  return 0_u64 if u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :magic]()) != UMD11_SHADER_MAGIC
  existing = u_hcmd.read_u64_at(cs_obj, Mem.offset_of[Umd11Shader, :compute_pipe_h]())
  return existing if existing != 0_u64

  sh_h = u_hcmd.read_u64_at(cs_obj, Mem.offset_of[Umd11Shader, :host_module_handle]())
  return 0_u64 if sh_h == 0_u64
  tbuf_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :texel_buf_srv_mask]())
  ssbo_srv_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :ssbo_srv_mask]())
  uav_img_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :uav_img_mask]())

  vp = device_get_or_create_cs_variant!(dev_ptr, tbuf_mask, ssbo_srv_mask, uav_img_mask)
  return 0_u64 if Ffi.null?(vp)
  pl_h = u_hcmd.read_u64_at(vp, Mem.offset_of[CsDescVariant, :pl_h]())
  return 0_u64 if pl_h == 0_u64

  mut pipe_h: UInt64 = 0_u64
  mut cli = device_load_gpu_cli(dev_ptr)
  rc = cli.create_compute_pipeline!(sh_h, pl_h, mut pipe_h)
  device_store_gpu_cli!(dev_ptr, cli)
  return 0_u64 if rc != cc_gw.VK_SUCCESS || pipe_h == 0_u64

  u_hcmd.write_u64_at!(cs_obj, Mem.offset_of[Umd11Shader, :compute_pipe_h](), pipe_h)
  u_hcmd.write_u64_at!(cs_obj, Mem.offset_of[Umd11Shader, :compute_pl_h](), pl_h)
  pipe_h
end

trusted def resolve_storage_buf_view_range(view_obj: RawPtr, mut out_off: UInt64, mut out_rng: UInt64) -> UInt64
  out_off = 0_u64
  out_rng = DUMMY_UBO_BYTES
  return 0_u64 if Ffi.null?(view_obj) || u_hcmd.read_u32_at(view_obj, Mem.offset_of[Umd11View, :magic]()) != UMD11_VIEW_MAGIC
  res_ptr = u_hcmd.read_ptr_at(view_obj, Mem.offset_of[Umd11View, :resource_ptr]())
  return 0_u64 if Ffi.null?(res_ptr) || u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC
  buf_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_buf_h]())
  return 0_u64 if buf_h == 0_u64

  alloc_sz = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :allocation_size]())
  buf_sz = if alloc_sz > 0_u64 then alloc_sz else 256_u64 end
  vflags = u_hcmd.read_u32_at(view_obj, Mem.offset_of[Umd11View, :uav_flags]())
  stride = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :byte_stride]())
  vfmt = u_hcmd.read_u32_at(view_obj, Mem.offset_of[Umd11View, :dxgi_format]())
  fmt_bpb = u_fmts.dxgi_format_bytes_per_block(vfmt).to_u64
  elem_sz: UInt64 = if (vflags & 1_u32) != 0_u32
    4_u64
  elsif stride > 0_u32
    stride.to_u64
  elsif fmt_bpb > 0_u64
    fmt_bpb
  else
    4_u64
  end

  first_el = u_hcmd.read_u32_at(view_obj, Mem.offset_of[Umd11View, :first_mip]()).to_u64
  num_el = u_hcmd.read_u32_at(view_obj, Mem.offset_of[Umd11View, :mip_count]()).to_u64
  raw_off = first_el * elem_sz
  eff_off = if raw_off < buf_sz then raw_off else 0_u64 end
  rem_sz = buf_sz - eff_off
  raw_rng = num_el * elem_sz
  eff_rng = if num_el > 0_u64 && raw_rng > 0_u64 && raw_rng <= rem_sz
    raw_rng
  elsif rem_sz > 0_u64
    rem_sz
  else
    VK_WHOLE_SIZE
  end
  out_off = eff_off
  out_rng = eff_rng
  buf_h
end

# Synchronizes Set 0 CS descriptors (CBVs 0..13, Samplers 14..29, SRVs 30..45, UAVs 158..165, Counters 222..229)
# and records required image layout transitions before Dispatch / DispatchIndirect.
pub trusted def device_sync_cs_descriptors!(
  dev_ptr: RawPtr,
  cs_obj: RawPtr,
  mut out_pl_h: UInt64,
  mut out_ds_h: UInt64
) -> Bool
  return false if Ffi.null?(dev_ptr) || Ffi.null?(cs_obj) || !device_gpu_ready?(dev_ptr)
  tbuf_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :texel_buf_srv_mask]())
  ssbo_srv_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :ssbo_srv_mask]())
  uav_img_mask = u_hcmd.read_u32_at(cs_obj, Mem.offset_of[Umd11Shader, :uav_img_mask]())

  vp = device_get_or_create_cs_variant!(dev_ptr, tbuf_mask, ssbo_srv_mask, uav_img_mask)
  return false if Ffi.null?(vp)
  pl_h = u_hcmd.read_u64_at(vp, Mem.offset_of[CsDescVariant, :pl_h]())
  ds_h = u_hcmd.read_u64_at(vp, Mem.offset_of[CsDescVariant, :ds_h]())
  return false if pl_h == 0_u64 || ds_h == 0_u64

  # Flush any in-flight command buffer before mutating the CS descriptor set so Vulkan never races!
  rec_check = device_load_hcmd_rec(dev_ptr)
  if rec_check.cmd_count > 0_u32
    _ = device_submit_hcmd_and_wait!(dev_ptr, true)
  end

  dummy_ubo = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf]())
  dummy_samp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler]())
  dummy_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv]())
  dummy_bv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv]())
  dummy_stor_iv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_iv]())

  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  sp = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :cs]())
  cb_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_handles]())
  cb_fc_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_first_const]())
  cb_nc_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :cb_num_const]())
  samp_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :samplers]())
  srv_base = Ffi.ptr_add(sp, Mem.offset_of[StageBindings, :srvs]())
  uav_base = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :uavs]())

  # Split 62 CS descriptor writes into 2 SHM-safe batches (30 writes = 1984B, 32 writes <= 2184B),
  # each strictly under the 4064-byte SHM inline CmdRing payload limit (desc_update_batch_fits_shm?).
  req_buf = cc_heap.win_heap_alloc(2560_u64, 16_u64)
  return false if Ffi.null?(req_buf)
  mut w = cc_gw.WireBuf.create(req_buf, 2560_u64)
  w.write_u32!(30_u32)

  # Batch 1 — 0..13: Constant Buffers (UNIFORM_BUFFER)
  mut c: UInt32 = 0_u32
  while c < 14_u32
    cb_res = u_hcmd.read_vtable_slot(cb_base, c)
    mut bh = dummy_ubo
    mut bo: UInt64 = 0_u64
    mut br: UInt64 = DUMMY_UBO_BYTES
    if !Ffi.null?(cb_res) && u_hcmd.read_u32_at(cb_res, Mem.offset_of[Umd11Resource, :magic]()) == UMD11_RESOURCE_MAGIC
      cand = u_hcmd.read_u64_at(cb_res, Mem.offset_of[Umd11Resource, :vk_buf_h]())
      if cand != 0_u64
        alloc_sz = u_hcmd.read_u64_at(cb_res, Mem.offset_of[Umd11Resource, :allocation_size]())
        buf_sz = if alloc_sz > 0_u64 && alloc_sz <= 1073741824_u64 then alloc_sz else 256_u64 end
        fc = u_hcmd.read_u32_at(cb_fc_base, c.to_u64 * 4_u64).to_u64 * 16_u64
        nc = u_hcmd.read_u32_at(cb_nc_base, c.to_u64 * 4_u64).to_u64 * 16_u64
        eff_off = if fc < buf_sz then fc else 0_u64 end
        bh = cand
        bo = eff_off
        br = clamp_ubo_bind_range(buf_sz, eff_off, nc)
      end
    end
    write_desc_buf_typed_entry!(mut w, ds_h, c, VK_DESC_TYPE_UNIFORM_BUFFER, bh, bo, br)
    c += 1_u32
  end

  # Batch 1 — 14..29: Samplers
  mut s: UInt32 = 0_u32
  while s < 16_u32
    samp_obj = u_hcmd.read_vtable_slot(samp_base, s)
    mut sh = dummy_samp
    if !Ffi.null?(samp_obj) && u_hcmd.read_u32_at(samp_obj, Mem.offset_of[Umd11SamplerState, :magic]()) == UMD11_VIEW_MAGIC
      cand_s = u_hcmd.read_u64_at(samp_obj, Mem.offset_of[Umd11SamplerState, :host_sampler_handle]())
      if cand_s != 0_u64 then sh = cand_s end
    end
    write_desc_img_entry!(mut w, ds_h, 14_u32 + s, VK_DESC_TYPE_SAMPLER, sh, 0_u64, 0_i32)
    s += 1_u32
  end
  w.write_u32!(0_u32)

  mut cli1 = device_load_gpu_cli(dev_ptr)
  ok1 = w.ok? && cli1.update_desc_sets!(req_buf, w.byte_len) == cc_gw.VK_SUCCESS
  device_store_gpu_cli!(dev_ptr, cli1)
  if !ok1
    cc_heap.win_heap_free(req_buf, 2560_u64, 16_u64)
    return false
  end

  # Batch 2 — 30..45 SRVs + 158..165 UAVs + 222..229 UAV counters (32 writes <= 2184B)
  w = cc_gw.WireBuf.create(req_buf, 2560_u64)
  w.write_u32!(32_u32)

  # 30..45: SRVs (UNIFORM_TEXEL_BUFFER / STORAGE_BUFFER / SAMPLED_IMAGE)
  mut t: UInt32 = 0_u32
  while t < 16_u32
    srv_obj = u_hcmd.read_vtable_slot(srv_base, t)
    b = 30_u32 + t
    if (tbuf_mask & (1_u32 << t)) != 0_u32
      mut bv_h = dummy_bv
      if !Ffi.null?(srv_obj) && u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC
        vflags = u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :uav_flags]())
        if (vflags & VIEW_FLAG_BUFFER_VIEW) != 0_u32
          cand_bv = u_hcmd.read_u64_at(srv_obj, Mem.offset_of[Umd11View, :host_view_handle]())
          if cand_bv != 0_u64 then bv_h = cand_bv end
        end
      end
      write_desc_texel_buf_entry!(mut w, ds_h, b, bv_h)
    elsif (ssbo_srv_mask & (1_u32 << t)) != 0_u32
      mut bo: UInt64 = 0_u64
      mut br: UInt64 = DUMMY_UBO_BYTES
      cand_bh = resolve_storage_buf_view_range(srv_obj, mut bo, mut br)
      bh = if cand_bh != 0_u64 then cand_bh else dummy_ubo end
      write_desc_buf_typed_entry!(mut w, ds_h, b, VK_DESC_TYPE_STORAGE_BUFFER, bh, bo, br)
    else
      mut iv_h = dummy_iv
      if !Ffi.null?(srv_obj) && u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC
        vflags = u_hcmd.read_u32_at(srv_obj, Mem.offset_of[Umd11View, :uav_flags]())
        if (vflags & VIEW_FLAG_BUFFER_VIEW) == 0_u32
          sres = u_hcmd.read_ptr_at(srv_obj, Mem.offset_of[Umd11View, :resource_ptr]())
          if !Ffi.null?(sres) && u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :magic]()) == UMD11_RESOURCE_MAGIC
            simg = u_hcmd.read_u64_at(sres, Mem.offset_of[Umd11Resource, :vk_img_h]())
            if simg != 0_u64
              cand_iv = device_ensure_view_vk_handle!(dev_ptr, srv_obj)
              if cand_iv != 0_u64
                iv_h = cand_iv
                cur_lay = u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :vk_layout]())
                if cur_lay != cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                  ml_r = u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :mip_levels]())
                  ml = if ml_r > 0_u32 then ml_r else 1_u32 end
                  lay_r = u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :depth_or_layers]())
                  dim = u_hcmd.read_u32_at(sres, Mem.offset_of[Umd11Resource, :dimension]())
                  layers = if dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D || lay_r == 0_u32 then 1_u32 else lay_r end
                  device_ensure_hcmd_space!(dev_ptr, 256_u64)
                  mut rec_t = device_load_hcmd_rec(dev_ptr)
                  _ = rec_t.cmd_pipeline_barrier2_image64!(
                    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
                    VK_STAGE2_COMPUTE_SHADER, VK_ACCESS2_SHADER_READ,
                    simg, cur_lay, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, ml, 0_u32, layers
                  )
                  device_store_hcmd_rec!(dev_ptr, rec_t)
                  u_hcmd.write_u32_at!(sres, Mem.offset_of[Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                end
              end
            end
          end
        end
      end
      write_desc_img_entry!(mut w, ds_h, b, VK_DESC_TYPE_SAMPLED_IMAGE, 0_u64, iv_h, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL.to_i32)
    end
    t += 1_u32
  end

  # 158..165: UAVs u0..u7 (STORAGE_IMAGE or STORAGE_BUFFER per uav_img_mask)
  mut u: UInt32 = 0_u32
  while u < CS_MAX_UAV_SLOTS
    uav_obj = u_hcmd.read_vtable_slot(uav_base, u)
    ubind = uav_binding_slot(u)
    if (uav_img_mask & (1_u32 << u)) != 0_u32
      mut uiv = dummy_stor_iv
      if !Ffi.null?(uav_obj) && u_hcmd.read_u32_at(uav_obj, Mem.offset_of[Umd11View, :magic]()) == UMD11_VIEW_MAGIC
        vflags = u_hcmd.read_u32_at(uav_obj, Mem.offset_of[Umd11View, :uav_flags]())
        if (vflags & VIEW_FLAG_UAV_BUFFER) == 0_u32
          ures = u_hcmd.read_ptr_at(uav_obj, Mem.offset_of[Umd11View, :resource_ptr]())
          if !Ffi.null?(ures) && u_hcmd.read_u32_at(ures, Mem.offset_of[Umd11Resource, :magic]()) == UMD11_RESOURCE_MAGIC
            uimg = u_hcmd.read_u64_at(ures, Mem.offset_of[Umd11Resource, :vk_img_h]())
            if uimg != 0_u64
              cand_uiv = device_ensure_view_vk_handle!(dev_ptr, uav_obj)
              if cand_uiv != 0_u64
                uiv = cand_uiv
                device_transition_resource_to_general!(dev_ptr, ures)
              end
            end
          end
        end
      end
      write_desc_img_entry!(mut w, ds_h, ubind, VK_DESC_TYPE_STORAGE_IMAGE, 0_u64, uiv, cc_gw.VK_IMAGE_LAYOUT_GENERAL.to_i32)
    else
      mut ubo: UInt64 = 0_u64
      mut ubr: UInt64 = DUMMY_UBO_BYTES
      cand_ubh = resolve_storage_buf_view_range(uav_obj, mut ubo, mut ubr)
      ubh = if cand_ubh != 0_u64 then cand_ubh else dummy_ubo end
      write_desc_buf_typed_entry!(mut w, ds_h, ubind, VK_DESC_TYPE_STORAGE_BUFFER, ubh, ubo, ubr)
    end
    u += 1_u32
  end

  # 222..229: UAV companion counter SSBOs u_cnt 0..7
  mut uc: UInt32 = 0_u32
  while uc < CS_MAX_UAV_SLOTS
    write_desc_buf_typed_entry!(mut w, ds_h, uav_counter_binding_slot(uc), VK_DESC_TYPE_STORAGE_BUFFER, dummy_ubo, 0_u64, DUMMY_UBO_BYTES)
    uc += 1_u32
  end

  w.write_u32!(0_u32)
  mut cli = device_load_gpu_cli(dev_ptr)
  ok = w.ok? && cli.update_desc_sets!(req_buf, w.byte_len) == cc_gw.VK_SUCCESS
  device_store_gpu_cli!(dev_ptr, cli)
  cc_heap.win_heap_free(req_buf, 2560_u64, 16_u64)

  if ok
    out_pl_h = pl_h
    out_ds_h = ds_h
  end
  ok
end

# Dispatches a Compute Shader (direct if indirect_buf_obj == NULL, else indirect) on the real host GPU.
pub trusted def device_dispatch_compute!(
  dev_ptr: RawPtr,
  gx: UInt32,
  gy: UInt32,
  gz: UInt32,
  indirect_buf_obj: RawPtr,
  indirect_offset: UInt32
) -> Bool
  return false if Ffi.null?(dev_ptr) || !device_gpu_ready?(dev_ptr)
  is_indirect = !Ffi.null?(indirect_buf_obj)
  return false if !is_indirect && !cs_dispatch_groups_valid?(gx, gy, gz)

  mut ind_buf_h: UInt64 = 0_u64
  if is_indirect
    return false if u_hcmd.read_u32_at(indirect_buf_obj, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC
    ind_buf_h = u_hcmd.read_u64_at(indirect_buf_obj, Mem.offset_of[Umd11Resource, :vk_buf_h]())
    return false if ind_buf_h == 0_u64
  end

  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  cs_sp = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :cs]())
  cs_obj = u_hcmd.read_ptr_at(cs_sp, Mem.offset_of[StageBindings, :shader]())
  return false if Ffi.null?(cs_obj)

  pipe_h = device_ensure_compute_pipeline!(dev_ptr, cs_obj)
  return false if pipe_h == 0_u64
  mut pl_h: UInt64 = 0_u64
  mut ds_h: UInt64 = 0_u64
  return false if !device_sync_cs_descriptors!(dev_ptr, cs_obj, mut pl_h, mut ds_h)

  device_ensure_hcmd_space!(dev_ptr, 512_u64)
  mut rec = device_load_hcmd_rec(dev_ptr)
  _ = rec.cmd_pipeline_barrier2_global64!(
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
    VK_STAGE2_COMPUTE_SHADER | VK_STAGE2_DRAW_INDIRECT,
    VK_ACCESS2_SHADER_READ | VK_ACCESS2_SHADER_WRITE | VK_ACCESS2_INDIRECT_COMMAND_READ
  )
  _ = rec.cmd_bind_pipeline!(VK_PIPELINE_BIND_POINT_COMPUTE, pipe_h)
  _ = rec.cmd_bind_descriptor_set_one!(pl_h, VK_PIPELINE_BIND_POINT_COMPUTE, 0_u32, ds_h)
  if is_indirect
    _ = rec.cmd_dispatch_indirect!(ind_buf_h, indirect_offset.to_u64)
  else
    _ = rec.cmd_dispatch!(gx, gy, gz)
  end
  _ = rec.cmd_pipeline_barrier2_global64!(
    VK_STAGE2_COMPUTE_SHADER, VK_ACCESS2_SHADER_WRITE,
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_READ | VK_ACCESS2_MEMORY_WRITE
  )
  device_store_hcmd_rec!(dev_ptr, rec)
  true
end

# Real GPU ClearUnorderedAccessViewUint / ClearUnorderedAccessViewFloat (buffer -> vkCmdFillBuffer, image -> vkCmdClearColorImage).
pub trusted def device_clear_uav!(dev_ptr: RawPtr, h_uav: RawPtr, p_vals: RawPtr, is_float: Bool)
  _ = is_float
  return if Ffi.null?(dev_ptr) || Ffi.null?(h_uav) || !device_gpu_ready?(dev_ptr)
  return if u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :magic]()) != UMD11_VIEW_MAGIC
  res_ptr = u_hcmd.read_ptr_at(h_uav, Mem.offset_of[Umd11View, :resource_ptr]())
  return if Ffi.null?(res_ptr) || u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC

  v0 = if !Ffi.null?(p_vals) then u_hcmd.read_u32_at(p_vals, 0_u64) else 0_u32 end
  v1 = if !Ffi.null?(p_vals) then u_hcmd.read_u32_at(p_vals, 4_u64) else 0_u32 end
  v2 = if !Ffi.null?(p_vals) then u_hcmd.read_u32_at(p_vals, 8_u64) else 0_u32 end
  v3 = if !Ffi.null?(p_vals) then u_hcmd.read_u32_at(p_vals, 12_u64) else 0_u32 end

  is_buf = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :is_buffer]()) != 0_u32
  vflags = u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :uav_flags]())
  if is_buf || (vflags & VIEW_FLAG_UAV_BUFFER) != 0_u32
    mut bo: UInt64 = 0_u64
    mut br: UInt64 = 0_u64
    buf_h = resolve_storage_buf_view_range(h_uav, mut bo, mut br)
    return if buf_h == 0_u64
    aligned_off = bo & 0xFFFF_FFFF_FFFF_FFFC_u64
    aligned_sz = if br == VK_WHOLE_SIZE then VK_WHOLE_SIZE else (br & 0xFFFF_FFFF_FFFF_FFFC_u64) end
    return if aligned_sz == 0_u64
    device_ensure_hcmd_space!(dev_ptr, 256_u64)
    mut rec = device_load_hcmd_rec(dev_ptr)
    _ = rec.cmd_pipeline_barrier2_global64!(
      VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
      VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE
    )
    _ = rec.cmd_fill_buffer!(buf_h, aligned_off, aligned_sz, v0)
    _ = rec.cmd_pipeline_barrier2_global64!(
      VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
      VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_READ | VK_ACCESS2_MEMORY_WRITE
    )
    device_store_hcmd_rec!(dev_ptr, rec)
    return
  end

  img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout]())
  ml_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :mip_levels]())
  ml = if ml_r > 0_u32 then ml_r else 1_u32 end
  lay_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :depth_or_layers]())
  dim = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :dimension]())
  layers = if dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D || lay_r == 0_u32 then 1_u32 else lay_r end
  fmip = u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :first_mip]())
  mcnt_r = u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :mip_count]())
  mcnt = if mcnt_r > 0_u32 && fmip + mcnt_r <= ml then mcnt_r else 1_u32 end
  fslice = u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :first_slice]())
  scnt_r = u_hcmd.read_u32_at(h_uav, Mem.offset_of[Umd11View, :slice_count]())
  scnt = if scnt_r > 0_u32 && fslice + scnt_r <= layers then scnt_r else 1_u32 end

  device_ensure_hcmd_space!(dev_ptr, 384_u64)
  mut rec = device_load_hcmd_rec(dev_ptr)
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
    img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, ml, 0_u32, layers
  )
  _ = rec.cmd_clear_color_image!(
    img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    v0, v1, v2, v3,
    cc_gw.VK_IMAGE_ASPECT_COLOR, fmip, mcnt, fslice, scnt
  )
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_READ | VK_ACCESS2_MEMORY_WRITE,
    img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_GENERAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, ml, 0_u32, layers
  )
  device_store_hcmd_rec!(dev_ptr, rec)
  u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_GENERAL)
end

# Real GPU GenerateMips via vkCmdBlitImage (LINEAR filter) down the full mip chain m = 1..mip_levels-1.
pub trusted def device_gen_mips!(dev_ptr: RawPtr, h_srv: RawPtr)
  return if Ffi.null?(dev_ptr) || Ffi.null?(h_srv) || !device_gpu_ready?(dev_ptr)
  return if u_hcmd.read_u32_at(h_srv, Mem.offset_of[Umd11View, :magic]()) != UMD11_VIEW_MAGIC
  res_ptr = u_hcmd.read_ptr_at(h_srv, Mem.offset_of[Umd11View, :resource_ptr]())
  return if Ffi.null?(res_ptr) || u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC
  return if u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :is_buffer]()) != 0_u32

  img_h = u_hcmd.read_u64_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_img_h]())
  return if img_h == 0_u64
  ml = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :mip_levels]())
  return if ml <= 1_u32 || ml > 15_u32
  w = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :width]())
  h = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :height]())
  return if w == 0_u32 || h == 0_u32 || w > 16384_u32 || h > 16384_u32

  cur_lay = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout]())
  dim = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :dimension]())
  lay_r = u_hcmd.read_u32_at(res_ptr, Mem.offset_of[Umd11Resource, :depth_or_layers]())
  layers = if dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D || lay_r == 0_u32 then 1_u32 else lay_r end
  is_3d = dim == u_ddi.D3D10DDIRESOURCE_TEXTURE3D
  base_d = if is_3d && lay_r > 0_u32 && lay_r <= 16384_u32 then lay_r else 1_u32 end

  # Ensure plenty of HCMD space for the entire mip blit chain (~400B per mip level)
  device_ensure_hcmd_space!(dev_ptr, (ml.to_u64 * 448_u64) + 512_u64)
  mut rec = device_load_hcmd_rec(dev_ptr)

  # 1. Transition mip 0 from cur_lay -> TRANSFER_SRC_OPTIMAL (preserving mip 0 texels)
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_READ,
    img_h, cur_lay, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, 1_u32, 0_u32, layers
  )

  # 2. For m = 1..ml-1: transition mip m -> TRANSFER_DST, LINEAR blit (m-1 -> m), transition mip m -> TRANSFER_SRC
  mut m: UInt32 = 1_u32
  while m < ml
    sw = gen_mips_level_dim(w, m - 1_u32)
    sh = gen_mips_level_dim(h, m - 1_u32)
    sd = if is_3d then gen_mips_level_dim(base_d, m - 1_u32) else 1_u32 end
    dw = gen_mips_level_dim(w, m)
    dh = gen_mips_level_dim(h, m)
    dd = if is_3d then gen_mips_level_dim(base_d, m) else 1_u32 end

    _ = rec.cmd_pipeline_barrier2_image64!(
      VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_MEMORY_WRITE,
      VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
      img_h, cc_gw.VK_IMAGE_LAYOUT_UNDEFINED, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      cc_gw.VK_IMAGE_ASPECT_COLOR, m, 1_u32, 0_u32, layers
    )
    _ = rec.cmd_blit_image2!(
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      VK_FILTER_LINEAR,
      cc_gw.VK_IMAGE_ASPECT_COLOR, m - 1_u32, 0_u32, layers, 0_i32, 0_i32, 0_i32, sw.to_i32, sh.to_i32, sd.to_i32,
      cc_gw.VK_IMAGE_ASPECT_COLOR, m, 0_u32, layers, 0_i32, 0_i32, 0_i32, dw.to_i32, dh.to_i32, dd.to_i32
    )
    _ = rec.cmd_pipeline_barrier2_image64!(
      VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_WRITE,
      VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_READ,
      img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      cc_gw.VK_IMAGE_ASPECT_COLOR, m, 1_u32, 0_u32, layers
    )
    m += 1_u32
  end

  # 3. Transition ALL mips 0..ml-1 from TRANSFER_SRC_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
  _ = rec.cmd_pipeline_barrier2_image64!(
    VK_STAGE2_TRANSFER, VK_ACCESS2_TRANSFER_READ | VK_ACCESS2_TRANSFER_WRITE,
    VK_STAGE2_ALL_COMMANDS, VK_ACCESS2_SHADER_READ | VK_ACCESS2_MEMORY_READ | VK_ACCESS2_MEMORY_WRITE,
    img_h, cc_gw.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    cc_gw.VK_IMAGE_ASPECT_COLOR, 0_u32, ml, 0_u32, layers
  )
  device_store_hcmd_rec!(dev_ptr, rec)
  u_hcmd.write_u32_at!(res_ptr, Mem.offset_of[Umd11Resource, :vk_layout](), cc_gw.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
end

# ============================================================================
# 7. Device Init, Detach & Legacy Token/Batch Helpers
# ============================================================================

pub trusted def init_device_in_place!(
  dev_ptr: RawPtr,
  adapter_ptr: RawPtr,
  h_rt_device: RawPtr,
  h_rt_core_layer: RawPtr,
  p_kt_callbacks: RawPtr,
  p_um_callbacks: RawPtr,
  p_dxgi_callbacks: RawPtr,
  iface_version: UInt32,
  build_version: UInt32,
  create_flags: UInt32,
  context_id: UInt32
)
  return if Ffi.null?(dev_ptr)
  trusted(reason: "zero-initialize Umd11Device storage in place without large stack allocation") do
    Mem.volatile_zero(dev_ptr, Mem.size_of[Umd11Device]())
  end
  is_deferred = (create_flags & 0x0002_u32) != 0_u32
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :magic](), UMD11_DEVICE_MAGIC)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :iface_version](), iface_version)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :build_version](), build_version)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :create_flags](), create_flags)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :context_id](), context_id)
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :sync_slot](), 320_u32)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :adapter_ptr](), adapter_ptr)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_device](), h_rt_device)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_core_layer](), h_rt_core_layer)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_kt_callbacks](), p_kt_callbacks)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_um_callbacks](), p_um_callbacks)
  u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :p_dxgi_callbacks](), p_dxgi_callbacks)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :host_timeline_sem_id](), context_id.to_u64 + 1000_u64)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :next_host_handle](), 1_u64)
  u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :next_global_surf_id](), 1_u64)

  mut tok = u_hcmd.build_dma_sync_token(u_ddi.HLDT_OP_SUBMIT_DMA_BATCH, 0_u32, context_id.to_u64 + 1000_u64, 0_u64, 0_u64, 320_u32, context_id)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :last_dma_token]()), Mem.addr_of(tok), Mem.size_of[u_ddi.HeliosDmaPrivateData]())

  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]()), Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())

  mut hb = u_hcmd.InlineHcmdBatch.create(is_deferred)
  u_hcmd.mem_copy!(Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]()), Mem.addr_of(hb), Mem.size_of[u_hcmd.InlineHcmdBatch]())

  # Create real WDDM KMD execution context (required by DXGIDDICB_PRESENT.hContext for DWM/SwapChain scanout!)
  if !Ffi.null?(p_kt_callbacks) && !Ffi.null?(h_rt_device)
    mut h_kmd_ctx = Ffi.null
    pfn_ccv = u_hcmd.read_vtable_slot(p_kt_callbacks, u_hcmd.KTCB_CREATE_CONTEXT_VIRTUAL)
    if !Ffi.null?(pfn_ccv)
      mut ccv = u_ddi.D3dDdiCbCreateContextVirtual.new(
        NodeOrdinal: 0_u32, EngineAffinity: 1_u32, Flags: 0_u32,
        pPrivateDriverData: Ffi.null, PrivateDriverDataSize: 0_u32, hContext: Ffi.null
      )
      hr_ccv = u_hcmd.invoke_kt_cb!(p_kt_callbacks, u_hcmd.KTCB_CREATE_CONTEXT_VIRTUAL, h_rt_device, Mem.addr_of(ccv))
      if hr_ccv >= 0_i32 && !Ffi.null?(ccv.hContext)
        h_kmd_ctx = ccv.hContext
      end
    end
    if Ffi.null?(h_kmd_ctx)
      pfn_cc = u_hcmd.read_vtable_slot(p_kt_callbacks, u_hcmd.KTCB_CREATE_CONTEXT)
      if !Ffi.null?(pfn_cc)
        mut cc = u_ddi.D3dDdiCbCreateContext.new(
          NodeOrdinal: 0_u32, EngineAffinity: 1_u32, Flags: 0_u32,
          pPrivateDriverData: Ffi.null, PrivateDriverDataSize: 0_u32, hContext: Ffi.null,
          pCommandBuffer: Ffi.null, CommandBufferSize: 0_u32,
          pAllocationList: Ffi.null, AllocationListSize: 0_u32,
          pPatchLocationList: Ffi.null, PatchLocationListSize: 0_u32,
          CommandBuffer: 0_u64
        )
        hr_cc = u_hcmd.invoke_kt_cb!(p_kt_callbacks, u_hcmd.KTCB_CREATE_CONTEXT, h_rt_device, Mem.addr_of(cc))
        if hr_cc >= 0_i32 && !Ffi.null?(cc.hContext)
          h_kmd_ctx = cc.hContext
        end
      end
    end
    if !Ffi.null?(h_kmd_ctx)
      u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_kmd_context](), h_kmd_ctx)
    end
  end

  # Live KMD SHM attach + real host-GPU Vulkan 1.3 session (`0x0004` + `0x0105`)
  if !Ffi.null?(p_kt_callbacks)
    pfn_esc = u_hcmd.read_vtable_slot(p_kt_callbacks, u_hcmd.KTCB_ESCAPE)
    if !Ffi.null?(pfn_esc)
      h_rt_adp = if !Ffi.null?(adapter_ptr)
        u_hcmd.read_ptr_at(adapter_ptr, Mem.offset_of[Umd11Adapter, :h_rt_adapter]())
      else
        Ffi.null
      end
      wow64_cap = if Mem.size_of[RawPtr]() == 4_u64 then cc_tr.WOW64_MAX_VIEW_BYTES else 0_u64 end
      match cc_tr.WinShmTransport.attach_via_escape!(pfn_esc, h_rt_adp, h_rt_device, Ffi.null, wow64_cap)
        when Some(tr0)
          mut tr = tr0
          tr.set_context_id!(context_id)
          tr.set_timeline_sem!(context_id.to_u64 + 1000_u64, 320_u32)
          tr.set_rpc_lock_addr!(device_rpc_lock_addr(dev_ptr))
          u_hcmd.mem_copy!(
            Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]()),
            Mem.addr_of(tr),
            Mem.size_of[cc_tr.WinShmTransport]()
          )
          u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 1_u32)
          if tr.coh_heap_sz >= u_ring.RING_MIN_CAPACITY
            ring_cap = if tr.coh_heap_sz >= u_ring.RING_DEFAULT_CAPACITY then u_ring.RING_DEFAULT_CAPACITY else tr.coh_heap_sz end
            mut live_dr = u_ring.DynamicStagingRing.create(tr.coh_heap_off, ring_cap)
            u_hcmd.mem_copy!(
              Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]()),
              Mem.addr_of(live_dr),
              Mem.size_of[u_ring.DynamicStagingRing]()
            )
          end
          _ = device_init_gpu_session!(dev_ptr)
        when None
          u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 0_u32)
      end
    end
  end

  cp = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :ctx]())
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :magic](), UMD11_CTXSTATE_MAGIC)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :is_deferred](), if is_deferred then 1_u32 else 0_u32 end)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :sample_mask](), 0xFFFF_FFFF_u32)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :text_filter_w](), 1_u32)
  u_hcmd.write_u32_at!(cp, Mem.offset_of[Umd11ContextState, :text_filter_h](), 1_u32)
  # D3D11 default BlendFactor is (1.0, 1.0, 1.0, 1.0), NOT (0, 0, 0, 0)!
  bf_p = Ffi.ptr_add(cp, Mem.offset_of[Umd11ContextState, :blend_factor]())
  u_hcmd.write_u32_at!(bf_p, 0_u64, cc_gw.VK_F32_ONE_BITS)
  u_hcmd.write_u32_at!(bf_p, 4_u64, cc_gw.VK_F32_ONE_BITS)
  u_hcmd.write_u32_at!(bf_p, 8_u64, cc_gw.VK_F32_ONE_BITS)
  u_hcmd.write_u32_at!(bf_p, 12_u64, cc_gw.VK_F32_ONE_BITS)
end

# Formally verified D3D10_DDI_TEXTURE_ADDRESS_MODE (1..5) -> VkSamplerAddressMode (0..4)
pub verified total def d3d11_address_mode_to_vk(addr: UInt32) -> res: Int32
  ensures res >= 0_i32 && res <= 4_i32
  ensures (addr == 1_u32 ==> res == 0_i32)
  ensures (addr == 2_u32 ==> res == 1_i32)
  ensures (addr == 3_u32 ==> res == 2_i32)
  ensures (addr == 4_u32 ==> res == 3_i32)
  ensures (addr == 5_u32 ==> res == 4_i32)

  if addr == 1_u32
    0_i32
  else
    if addr == 2_u32
      1_i32
    else
      if addr == 3_u32
        2_i32
      else
        if addr == 4_u32
          3_i32
        else
          if addr == 5_u32
            4_i32
          else
            2_i32
          end
        end
      end
    end
  end
end

pub trusted def device_set_error!(dev_ptr: RawPtr, hr: Int32)
  return if Ffi.null?(dev_ptr) || hr == u_ddi.S_OK
  u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :last_hr](), hr.to_u32)
  p_um = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :p_um_callbacks]())
  h_cl = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_core_layer]())
  u_hcmd.invoke_set_error_cb!(p_um, h_cl, hr)
end

pub trusted def device_alloc_host_handle!(dev_ptr: RawPtr) -> UInt64
  off = Mem.offset_of[Umd11Device, :next_host_handle]()
  hh = u_hcmd.read_u64_at(dev_ptr, off)
  u_hcmd.write_u64_at!(dev_ptr, off, hh + 1_u64)
  hh
end

pub trusted def device_alloc_global_surf_id!(dev_ptr: RawPtr) -> UInt64
  off = Mem.offset_of[Umd11Device, :next_global_surf_id]()
  gid = u_hcmd.read_u64_at(dev_ptr, off)
  u_hcmd.write_u64_at!(dev_ptr, off, gid + 1_u64)
  gid
end

pub trusted def device_record_hcmd_u32_4!(dev_ptr: RawPtr, op: UInt16, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt32)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  _ = batch.record_u32_4!(op, a0, a1, a2, a3)
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_record_hcmd_u64_2!(dev_ptr: RawPtr, op: UInt16, a0: UInt64, a1: UInt64)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  _ = batch.record_u64_2!(op, a0, a1)
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_reset_hcmd_batch!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  bptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_batch]())
  mut batch = u_hcmd.InlineHcmdBatch.create(false)
  u_hcmd.mem_copy!(Mem.addr_of(batch), bptr, Mem.size_of[u_hcmd.InlineHcmdBatch]())
  batch.reset!
  u_hcmd.mem_copy!(bptr, Mem.addr_of(batch), Mem.size_of[u_hcmd.InlineHcmdBatch]())
end

pub trusted def device_detach_shm!(dev_ptr: RawPtr)
  return if Ffi.null?(dev_ptr)
  if device_gpu_ready?(dev_ptr)
    _ = device_submit_hcmd_and_wait!(dev_ptr, true)
    mut cli = device_load_gpu_cli(dev_ptr)
    cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache_count]())
    n = if cnt <= PIPE_CACHE_CAP then cnt else PIPE_CACHE_CAP end
    cbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache]())
    esize = Mem.size_of[Umd11PipeCacheEntry]()
    mut i: UInt32 = 0_u32
    while i < n
      ph = u_hcmd.read_u64_at(Ffi.ptr_add(cbase, i.to_u64 * esize), Mem.offset_of[Umd11PipeCacheEntry, :vk_pipe_h]())
      if ph != 0_u64 then _ = cli.destroy_pipeline!(ph) end
      i += 1_u32
    end
    # Destroy cached texel-buffer pipeline layouts & descriptor set layouts before pool
    pl_base = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pipe_layouts]())
    pl_sz = Mem.size_of[TbufPipeLayoutEntry]()
    pl_cnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pl_count]())
    pl_n = if pl_cnt <= TBUF_PL_CAP then pl_cnt else TBUF_PL_CAP end
    mut pi: UInt32 = 0_u32
    while pi < pl_n
      tph = u_hcmd.read_u64_at(Ffi.ptr_add(pl_base, pi.to_u64 * pl_sz), Mem.offset_of[TbufPipeLayoutEntry, :pl_h]())
      if tph != 0_u64 then _ = cli.destroy_pipeline_layout!(tph) end
      pi += 1_u32
    end
    dp_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_desc_pool]())
    if dp_h != 0_u64 then _ = cli.destroy_desc_pool!(dp_h) end
    vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variants]())
    vsz = Mem.size_of[TbufDescVariant]()
    vcnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count]())
    vn = if vcnt <= TBUF_VARIANT_CAP then vcnt else TBUF_VARIANT_CAP end
    mut vi: UInt32 = 0_u32
    while vi < vn
      tdsl = u_hcmd.read_u64_at(Ffi.ptr_add(vbase, vi.to_u64 * vsz), Mem.offset_of[TbufDescVariant, :dsl_h]())
      if tdsl != 0_u64 then _ = cli.destroy_desc_set_layout!(tdsl) end
      vi += 1_u32
    end
    pl_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_pipe_layout]())
    if pl_h != 0_u64 then _ = cli.destroy_pipeline_layout!(pl_h) end
    dsl_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dsl_stage]())
    if dsl_h != 0_u64 then _ = cli.destroy_desc_set_layout!(dsl_h) end
    # Destroy Compute Shader descriptor pool, layouts, and 1x1 dummy storage image
    cs_vbase = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :cs_variants]())
    cs_vsz = Mem.size_of[CsDescVariant]()
    cs_vcnt = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :cs_variant_count]())
    cs_vn = if cs_vcnt <= CS_VARIANT_CAP then cs_vcnt else CS_VARIANT_CAP end
    mut cvi: UInt32 = 0_u32
    while cvi < cs_vn
      cvp = Ffi.ptr_add(cs_vbase, cvi.to_u64 * cs_vsz)
      cpl = u_hcmd.read_u64_at(cvp, Mem.offset_of[CsDescVariant, :pl_h]())
      if cpl != 0_u64 then _ = cli.destroy_pipeline_layout!(cpl) end
      cvi += 1_u32
    end
    cs_dp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_cs_desc_pool]())
    if cs_dp != 0_u64 then _ = cli.destroy_desc_pool!(cs_dp) end
    cvi = 0_u32
    while cvi < cs_vn
      cvp = Ffi.ptr_add(cs_vbase, cvi.to_u64 * cs_vsz)
      cdsl = u_hcmd.read_u64_at(cvp, Mem.offset_of[CsDescVariant, :dsl_h]())
      if cdsl != 0_u64 then _ = cli.destroy_desc_set_layout!(cdsl) end
      cvi += 1_u32
    end
    dsiv = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_iv]())
    if dsiv != 0_u64 then _ = cli.destroy_image_view!(dsiv) end
    dsimg = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img]())
    if dsimg != 0_u64 then _ = cli.destroy_image!(dsimg) end
    dsmem = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img_mem]())
    if dsmem != 0_u64 then _ = cli.free_memory!(dsmem) end
    dsamp = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler]())
    if dsamp != 0_u64 then _ = cli.destroy_sampler!(dsamp) end
    div_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv]())
    if div_h != 0_u64 then _ = cli.destroy_image_view!(div_h) end
    dbv_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv]())
    if dbv_h != 0_u64 then _ = cli.destroy_buffer_view!(dbv_h) end
    dimg = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img]())
    if dimg != 0_u64 then _ = cli.destroy_image!(dimg) end
    dimem = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img_mem]())
    if dimem != 0_u64 then _ = cli.free_memory!(dimem) end
    dubo = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf]())
    if dubo != 0_u64 then _ = cli.destroy_buffer!(dubo) end
    dumem = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_mem]())
    if dumem != 0_u64 then _ = cli.free_memory!(dumem) end
    fn_h = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :vk_submit_fence]())
    if fn_h != 0_u64 then _ = cli.destroy_fence!(fn_h) end
    _ = cli.destroy_vk_session!
    device_store_gpu_cli!(dev_ptr, cli)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_pipe_layout](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dsl_stage](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_desc_pool](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_ps](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_ds_vs](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_buf](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_ubo_mem](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_img_mem](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_iv](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_bv](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_sampler](), 0_u64)
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_variant_count](), 0_u32)
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :tbuf_pl_count](), 0_u32)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_cs_desc_pool](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_img_mem](), 0_u64)
    u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :vk_dummy_stor_iv](), 0_u64)
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :cs_variant_count](), 0_u32)

    hbuf = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_ptr]())
    hcap = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_cap]())
    if !Ffi.null?(hbuf)
      cc_heap.win_heap_free(hbuf, hcap, 64_u64)
      u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_ptr](), Ffi.null)
      u_hcmd.write_u64_at!(dev_ptr, Mem.offset_of[Umd11Device, :hcmd_buf_cap](), 0_u64)
    end
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :pipe_cache_count](), 0_u32)
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :gpu_ready](), 0_u32)
  end

  p_kt = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :p_kt_callbacks]())
  h_rt_dev = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_rt_device]())
  h_ctx = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :h_kmd_context]())

  if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) != 0_u32
    if !Ffi.null?(p_kt)
      pfn_esc = u_hcmd.read_vtable_slot(p_kt, u_hcmd.KTCB_ESCAPE)
      if !Ffi.null?(pfn_esc)
        adp_p = u_hcmd.read_ptr_at(dev_ptr, Mem.offset_of[Umd11Device, :adapter_ptr]())
        h_rt_adp = if !Ffi.null?(adp_p) then u_hcmd.read_ptr_at(adp_p, Mem.offset_of[Umd11Adapter, :h_rt_adapter]()) else Ffi.null end
        tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
        shm_base = u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base]())
        q_id = u_hcmd.read_u32_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :queue_id]())
        if shm_base != 0_u64
          _ = cc_tr.escape_unmap_shm_user!(pfn_esc, h_rt_adp, h_rt_dev, h_ctx, shm_base)
          _ = cc_tr.escape_release_shm_queue!(pfn_esc, h_rt_adp, h_rt_dev, h_ctx, q_id)
          u_hcmd.write_u64_at!(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base](), 0_u64)
        end
      end
    end
    u_hcmd.write_u32_at!(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached](), 0_u32)
  end

  if !Ffi.null?(h_ctx) && !Ffi.null?(p_kt) && !Ffi.null?(h_rt_dev)
    mut dc = u_ddi.D3dDdiCbDestroyContext.new(hContext: h_ctx)
    _ = u_hcmd.invoke_kt_cb!(p_kt, u_hcmd.KTCB_DESTROY_CONTEXT, h_rt_dev, Mem.addr_of(dc))
    u_hcmd.write_ptr_at!(dev_ptr, Mem.offset_of[Umd11Device, :h_kmd_context](), Ffi.null)
  end
end

pub trusted def device_shm_base(dev_ptr: RawPtr) -> UInt64
  return 0_u64 if Ffi.null?(dev_ptr)
  return 0_u64 if u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :shm_attached]()) == 0_u32
  tr_ptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :shm_tr]())
  u_hcmd.read_u64_at(tr_ptr, Mem.offset_of[cc_tr.WinShmTransport, :shm_base]())
end

# Bug H1/H2 formally verified policies: dynamic buffer shadow readback/stall & 8-slot descriptor ring.
pub verified total def dynamic_map_needs_gpu_readback?(
  is_dynamic_buf: Bool,
  shadow_valid: Bool,
  map_type: UInt32
) -> res: Bool
  ensures (is_dynamic_buf && shadow_valid && map_type == 5_u32 ==> res == false)
  ensures (is_dynamic_buf && map_type == 4_u32 ==> res == false)
  ensures (!is_dynamic_buf && map_type == 1_u32 ==> res == true)

  if is_dynamic_buf
    if map_type == 4_u32
      false
    else
      if map_type == 5_u32
        !shadow_valid
      else
        map_type == 1_u32 || map_type == 3_u32
      end
    end
  else
    map_type == 1_u32 || map_type == 3_u32 || map_type == 5_u32
  end
end

pub verified total def dynamic_unmap_needs_gpu_stall?(
  is_dynamic_buf: Bool,
  map_type: UInt32
) -> res: Bool
  ensures (is_dynamic_buf && map_type == 5_u32 ==> res == false)
  ensures (map_type == 1_u32 ==> res == false)

  if map_type == 1_u32
    false
  else
    !(is_dynamic_buf && map_type == 5_u32)
  end
end

# Fase 2.3: single-mip, single-layer, non-BC USAGE_DYNAMIC Texture2D <= 8 MiB eligible for persistent CPU shadow.
pub verified total def dynamic_tex2d_shadow_eligible?(
  is_buf: Bool,
  usage: UInt32,
  mips: UInt32,
  layers: UInt32,
  is_bc: Bool,
  alloc_sz: UInt64
) -> res: Bool
  ensures (is_buf ==> res == false)
  ensures (is_bc ==> res == false)
  ensures (alloc_sz > 8388608_u64 ==> res == false)
  ensures (res == true ==> !is_buf && usage == 2_u32 && mips == 1_u32 && layers == 1_u32 && !is_bc && alloc_sz >= 1_u64 && alloc_sz <= 8388608_u64)

  !is_buf && usage == 2_u32 && mips == 1_u32 && layers == 1_u32 && !is_bc && alloc_sz >= 1_u64 && alloc_sz <= 8388608_u64
end

pub trusted def invalidate_resource_dyn_shadow!(h_res: RawPtr)
  return if Ffi.null?(h_res)
  return if u_hcmd.read_u32_at(h_res, Mem.offset_of[Umd11Resource, :magic]()) != UMD11_RESOURCE_MAGIC
  u_hcmd.write_u32_at!(h_res, Mem.offset_of[Umd11Resource, :dyn_shadow_valid](), 0_u32)
end

pub trusted def invalidate_view_dyn_shadow!(h_view: RawPtr)
  return if Ffi.null?(h_view)
  return if u_hcmd.read_u32_at(h_view, Mem.offset_of[Umd11View, :magic]()) != UMD11_VIEW_MAGIC
  res_ptr = u_hcmd.read_ptr_at(h_view, Mem.offset_of[Umd11View, :resource_ptr]())
  invalidate_resource_dyn_shadow!(res_ptr)
end

pub verified total def desc_ring_can_rotate?(used_since_flush: UInt32, ring_slots: UInt32) -> res: Bool
  requires ring_slots >= 1_u32 && ring_slots <= 64_u32
  ensures  res == (used_since_flush < ring_slots - 1_u32)

  used_since_flush < ring_slots - 1_u32
end

pub verified total def desc_ring_next_slot(cur_idx: UInt32, ring_slots: UInt32) -> res: UInt32
  requires ring_slots >= 1_u32 && ring_slots <= 64_u32
  requires cur_idx < ring_slots
  ensures  res < ring_slots

  if cur_idx + 1_u32 < ring_slots then cur_idx + 1_u32 else 0_u32 end
end

pub trusted def device_u64_to_ptr(addr: UInt64) -> RawPtr
  cc_heap.fs_u64_to_ptr(addr)
end

pub trusted def device_flush_timeline_and_token!(
  dev_ptr: RawPtr,
  token_op: UInt32,
  token_flags: UInt32,
  global_surf_id: UInt64,
  is_present: Bool
)
  return if Ffi.null?(dev_ptr)
  # Submit real recorded Vulkan HCMD stream to host physical GPU!
  _ = device_submit_hcmd_and_wait!(dev_ptr, false)
  t_off = Mem.offset_of[Umd11Device, :timeline_value]()
  tv = u_hcmd.read_u64_at(dev_ptr, t_off) + 1_u64
  u_hcmd.write_u64_at!(dev_ptr, t_off, tv)
  if is_present
    p_off = Mem.offset_of[Umd11Device, :present_count]()
    u_hcmd.write_u64_at!(dev_ptr, p_off, u_hcmd.read_u64_at(dev_ptr, p_off) + 1_u64)
  else
    f_off = Mem.offset_of[Umd11Device, :flush_count]()
    u_hcmd.write_u64_at!(dev_ptr, f_off, u_hcmd.read_u64_at(dev_ptr, f_off) + 1_u64)
  end
  sem_id = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :host_timeline_sem_id]())
  slot = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :sync_slot]())
  ctx_id = u_hcmd.read_u32_at(dev_ptr, Mem.offset_of[Umd11Device, :context_id]())
  mut tok = u_hcmd.build_dma_sync_token(token_op, token_flags, sem_id, tv, global_surf_id, slot, ctx_id)
  u_hcmd.mem_copy!(
    Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :last_dma_token]()),
    Mem.addr_of(tok),
    Mem.size_of[u_ddi.HeliosDmaPrivateData]()
  )
  # Seal current epoch in dynamic staging ring; reclaim ONLY up to real GPU-completed fence!
  rptr = Ffi.ptr_add(dev_ptr, Mem.offset_of[Umd11Device, :dyn_ring]())
  mut dr = u_ring.DynamicStagingRing.create(0x0010_0000_u64, u_ring.RING_DEFAULT_CAPACITY)
  u_hcmd.mem_copy!(Mem.addr_of(dr), rptr, Mem.size_of[u_ring.DynamicStagingRing]())
  _ = dr.seal_epoch!(tv)
  done_fence = u_hcmd.read_u64_at(dev_ptr, Mem.offset_of[Umd11Device, :completed_fence]())
  if done_fence > 0_u64
    _ = dr.reclaim_completed!(done_fence)
  end
  u_hcmd.mem_copy!(rptr, Mem.addr_of(dr), Mem.size_of[u_ring.DynamicStagingRing]())
  device_reset_hcmd_batch!(dev_ptr)
end
