# Helios UMD11 — Package Entrypoint & Cross-Module Formal Verification Theorems (specs.lock)
# Owns:    Cross-module composition theorems for D3D11.1 + DXGI 1.5 WDDM 2.x UMD + self-test runner
# Flow:    dm check / dm verify --all-modules --audit-specs --lock-specs specs.lock / dm test

module HeliosUmd11
no_alloc

import ddi_abi as u_ddi
import formats as u_fmts
import dynamic_ring as u_ring
import hcmd_bridge as u_hcmd
import state_machine as u_sm
import ddi_adapter as u_adp
import ddi_device_t0 as u_t0
import ddi_device_t1_t2 as u_t12
import ddi_dxgi as u_dxgi
import client_core_bridge as u_ccbridge

# ============================================================================
# 1. Cross-Module Formally Verified Composition Theorems (Locked in specs.lock)
# ============================================================================

# Proves Helios fixed-width cross-ABI sizes, DMA token validity, WDDM sole-scanout-owner
# invariant (never OP_WSI_PRESENT), and DDI version packing compose cleanly.
pub verified total def verify_umd11_abi_and_sync_invariants?(
  sync_slot: UInt32,
  opcode: UInt16
) -> res: Bool
  requires sync_slot >= 320_u32 && sync_slot < 384_u32
  requires opcode != 0x0804_u16
  ensures  res == true

  u_ddi.helios_fixed_struct_sizes_invariant?(64_u64, 48_u64, 24_u64, 64_u64) &&
  u_ddi.ddi_interface_supported?(u_ddi.D3D11_1_DDI_INTERFACE_VERSION) &&
  u_ddi.ddi_interface_supported?(u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION) &&
  u_ddi.ddi_version_pack(u_ddi.D3DWDDM2_0_DDI_INTERFACE_VERSION, u_ddi.D3DWDDM2_0_DDI_BUILD_VERSION) == u_ddi.D3DWDDM2_0_DDI_SUPPORTED &&
  u_ddi.ddi_version_pack(u_ddi.D3D11_1_DDI_INTERFACE_VERSION, u_ddi.D3D11_1_DDI_BUILD_VERSION) == u_ddi.D3D11_1_DDI_SUPPORTED &&
  u_ddi.helios_dma_token_valid?(u_ddi.HELIOS_DMA_PRIVATE_DATA_MAGIC, 1_u32, u_ddi.HLDT_OP_PRESENT_PRIMARY, sync_slot) &&
  u_hcmd.umd_opcode_allowed?(opcode) &&
  !u_hcmd.umd_opcode_allowed?(u_hcmd.OP_WSI_PRESENT_FORBIDDEN) &&
  u_ccbridge.verify_client_core_contract_parity?(sync_slot)
end

# Proves subresource bijectivity, BC1-BC7 block-aligned pitch, NV12/P010 planar views,
# and A8_UNORM swizzle invariants compose cleanly.
pub verified total def verify_umd11_format_and_subresource_invariants?(
  mip: UInt32,
  slice: UInt32,
  width: UInt64,
  height: UInt64
) -> res: Bool
  requires mip < 8_u32 && slice <= 1024_u32
  requires width >= 4_u64 && width <= 4096_u64
  requires height >= 4_u64 && height <= 4096_u64
  ensures  res == true

  pitch_bc7 = u_fmts.block_aligned_pitch(width, 4_u64, 16_u64, 256_u64)
  slice_bc7 = u_fmts.subresource_slice_bytes(pitch_bc7, height, 4_u64)
  u_fmts.verify_subresource_bijection?(mip, slice) &&
  (pitch_bc7 % 256_u64) == 0_u64 &&
  slice_bc7 >= pitch_bc7 &&
  u_fmts.dxgi_format_a8_swizzle_needed?(u_fmts.DXGI_FORMAT_A8_UNORM) &&
  u_fmts.dxgi_planar_plane_vk_format(u_fmts.DXGI_FORMAT_NV12, 0_u32) == u_fmts.VK_FORMAT_R8_UNORM &&
  u_fmts.dxgi_planar_plane_vk_format(u_fmts.DXGI_FORMAT_NV12, 1_u32) == u_fmts.VK_FORMAT_R8G8_UNORM &&
  u_fmts.dxgi_planar_plane_vk_format(u_fmts.DXGI_FORMAT_P010, 0_u32) == u_fmts.VK_FORMAT_R16_UNORM &&
  u_fmts.dxgi_planar_plane_vk_format(u_fmts.DXGI_FORMAT_P010, 1_u32) == u_fmts.VK_FORMAT_R16G16_UNORM
end

# Proves MAP_DISCARD ring alignment/wrap, SetConstantBuffers1 offset clamping,
# shader compiler <=4-set parity, patch topologies, and RotateResourceIdentities bijection.
pub verified total def verify_umd11_pipeline_and_ring_invariants?(
  stage: UInt32,
  first_const: UInt32,
  num_const: UInt32,
  rot_idx: UInt32,
  rot_cnt: UInt32
) -> res: Bool
  requires stage <= 5_u32
  requires first_const <= 4096_u32
  requires num_const >= 1_u32 && num_const <= 4096_u32
  requires rot_cnt >= 2_u32 && rot_cnt <= 16_u32
  requires rot_idx < rot_cnt
  ensures  res == true

  off = u_ring.cb1_first_byte_offset(first_const)
  rng = u_ring.cb1_byte_range(num_const)
  eff = u_ring.cb1_effective_range(65536_u64 + off, off, rng)
  al = u_ring.ring_align_up(17_u64, 256_u64)
  nxt = u_sm.rotate_next_index(rot_idx, rot_cnt)
  u_sm.umd11_stage_descriptor_set(stage) < 4_u32 &&
  eff <= rng &&
  al == 256_u64 &&
  nxt < rot_cnt &&
  nxt != rot_idx &&
  u_sm.topology_patch_control_points(u_sm.TOPO_1_CONTROL_POINT_PATCHLIST) == 1_u32 &&
  u_sm.topology_patch_control_points(u_sm.TOPO_32_CONTROL_POINT_PATCHLIST) == 32_u32 &&
  u_adp.caps_3d_pipeline_level_value() == u_ddi.D3D11_1DDI_3DPIPELINESUPPORT_FL_11_1_MASK
end

#[cfg(not(test))]
def main -> Int32
  ok = verify_umd11_abi_and_sync_invariants?(320_u32, u_hcmd.OP_VK_SYNC_SHARED_SURFACE) &&
       verify_umd11_format_and_subresource_invariants?(2_u32, 3_u32, 1920_u64, 1080_u64) &&
       verify_umd11_pipeline_and_ring_invariants?(u_sm.STAGE_PS, 16_u32, 64_u32, 0_u32, 3_u32) &&
       u_ccbridge.verify_client_core_runtime_parity?
  if !ok
    return 1_i32
  end
  # Reference table populators so all pub defs are covered
  _ = Ffi.fn_addr(u_t12.fill_d3d11_1_device_funcs!)
  _ = Ffi.fn_addr(u_dxgi.fill_dxgi1_5_base_funcs!)
  _ = Ffi.fn_addr(u_t0.ddi_flush)
  0_i32
end
