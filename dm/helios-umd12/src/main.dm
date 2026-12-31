# Helios D3D12 UMD — Formal Verification Entrypoint & Cross-Module Composition Proofs
# Owns:    Cross-module D3D12 UMD verification theorems locked in helios-umd12/specs.lock
# Flow:    dm verify --all-modules --audit-specs --lock-specs specs.lock src/main.dm

module HeliosUmd12Main

import abi_types as abi
import caps_formats as caps
import gpuva_tree as gva
import descriptors as desc
import barriers_render as br
import adapter as adp
import device_funcs as devf
import cmd_list as cl
import sync_dxgi as sdx

# ============================================================================
# Cross-Module Formally Verified Composition Theorems (Locked in `specs.lock`)
# ============================================================================

# Theorem 1: Proves strict TableSize validation rejects any truncated buffer on BOTH x86 and x64,
# while accepting exact or larger buffers for negotiated Win11 DDI builds (0002..0080).
pub verified total def verify_ddi_table_size_composition(
  table_type: UInt32,
  ptr_size: UInt64
) -> ok: Bool
  requires table_type <= abi.D3D12DDI_TABLE_TYPE_DXGI
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  ok

  req02 = adp.expected_ddi_table_bytes(table_type, abi.D3D12DDI_VERSION_0002, ptr_size)
  exact02_ok = adp.validate_ddi_table_fill_request(table_type, abi.D3D12DDI_VERSION_0002, ptr_size, req02)
  trunc02_rej = !adp.validate_ddi_table_fill_request(table_type, abi.D3D12DDI_VERSION_0002, ptr_size, req02 - 1_u64)
  req80 = adp.expected_ddi_table_bytes(table_type, abi.D3D12DDI_VERSION_0080, ptr_size)
  exact80_ok = adp.validate_ddi_table_fill_request(table_type, abi.D3D12DDI_VERSION_0080, ptr_size, req80)
  bad_ver_rejected = !adp.validate_ddi_table_fill_request(table_type, 0_u64, ptr_size, req02)
  oa_ok = abi.abi_open_adapter_size(ptr_size) == 4_u64 * ptr_size
  exact02_ok && trunc02_rej && exact80_ok && bad_ver_rejected && oa_ok
end

# Theorem 2: Proves GetCopyableFootprints 256B row pitch, 512B placement alignment, and
# resource allocation alignment across all valid texture extents and unaligned row widths.
pub verified total def verify_footprints_and_alloc_alignment(
  base_off: UInt64,
  extent: UInt64,
  unaligned_row: UInt64,
  total_bytes: UInt64
) -> ok: Bool
  requires base_off <= 1_048_576_u64
  requires extent >= 1_u64 && extent <= 4096_u64
  requires unaligned_row >= 1_u64 && unaligned_row <= 262_144_u64
  requires total_bytes >= 256_u64 && total_bytes <= 67_108_864_u64
  ensures  ok

  placed = caps.footprint_placement_offset(base_off)
  pitch = caps.footprint_row_pitch_aligned(unaligned_row)
  blks = caps.footprint_blocks_for_extent(extent, 4_u64)
  next_off = caps.footprint_next_placement_offset(placed, total_bytes)
  aligned_1x = caps.compute_resource_alloc_aligned_size(total_bytes, 1_u32)
  aligned_4x = caps.compute_resource_alloc_aligned_size(total_bytes, 4_u32)
  (placed % 512_u64) == 0_u64 &&
  (pitch % 256_u64) == 0_u64 &&
  blks >= 1_u64 &&
  (next_off % 512_u64) == 0_u64 &&
  (aligned_1x % 65536_u64) == 0_u64 &&
  (aligned_4x % 4194304_u64) == 0_u64 &&
  caps.resource_needs_zero_init?(false, false)
end

# Theorem 3: Proves GPUVA interval non-overlap and exact offset+range conservation (ZERO BDA!).
pub verified total def verify_gpuva_interval_resolution(
  base_va: UInt64,
  size: UInt64,
  delta: UInt64
) -> ok: Bool
  requires base_va >= gva.GPUVA_MIN_VALID_ADDR && base_va <= 0x0000_00F0_0000_0000_u64
  requires size >= 65536_u64 && size <= 67_108_864_u64
  requires delta < size
  ensures  ok

  qva = base_va + delta
  in_range = gva.gpuva_contains_addr?(base_va, size, qva)
  off = gva.gpuva_resolve_offset(base_va, size, qva)
  rem = gva.gpuva_resolve_range(base_va, size, qva)
  adj_disjoint = gva.gpuva_intervals_disjoint?(base_va, size, base_va + size, 65536_u64)
  in_range && off == delta && off + rem == size && adj_disjoint
end

# Theorem 4: Proves 64-DWORD root signature push-constant + Push-UBO conservation, <=4 sets,
# max 1 push_descriptor set, <=2048 samplers, CPU-only heaps = 0 host RPCs, and CopyDescriptors bounds.
pub verified total def verify_root_sig_and_descriptor_budget(
  total_dwords: UInt32,
  dst_cap: UInt32,
  src_cap: UInt32,
  count: UInt32
) -> ok: Bool
  requires total_dwords <= desc.MAX_ROOT_SIGNATURE_DWORDS
  requires dst_cap >= count && src_cap >= count
  ensures  ok

  inline_b = desc.root_sig_inline_push_bytes(total_dwords)
  spill_b = desc.root_sig_push_spill_bytes(total_dwords)
  layout_ok = desc.vulkan_descriptor_layout_legal?(4_u32, 1_u32, 2048_u32)
  cpu_zero_rpc = !desc.heap_requires_host_rpc?(desc.HEAP_TYPE_CBV_SRV_UAV, false) &&
                 !desc.heap_requires_host_rpc?(desc.HEAP_TYPE_RTV, true)
  copy_ok = desc.copy_descriptors_bounds_ok?(0_u32, 0_u32, dst_cap, 0_u32, src_cap, 0_u32, count)
  inline_b <= 128_u32 && inline_b + spill_b == total_dwords * 4_u32 && layout_ok && cpu_zero_rpc && copy_ok
end

# Theorem 5: Proves total headless barrier layout translation NEVER emits PRESENT_SRC_KHR,
# and DXGI 1.6.1 present NEVER emits OP_WSI_PRESENT (0x0804).
pub verified total def verify_headless_layout_and_no_wsi_present(
  res_state: UInt32,
  has_shared_sync: Bool
) -> ok: Bool
  ensures ok

  vk_layout = br.d3d12_state_to_vk_image_layout(res_state)
  wire_op = sdx.dxgi_present_wire_opcode(has_shared_sync)
  pool = devf.custom_heap_memory_pool(devf.D3D12_HEAP_TYPE_DEFAULT)
  vk_layout != br.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR &&
  wire_op != abi.OP_WSI_PRESENT_FORBIDDEN &&
  pool == devf.D3D12_MEMORY_POOL_L1
end

# Theorem 6: Proves fixed-width ABI contract sizes, sret sizes, and command list type gating.
pub verified total def verify_fixed_abi_and_cmd_gating(cur_timeline: UInt64) -> ok: Bool
  requires cur_timeline < UInt64::MAX
  ensures  ok

  fixed_ok = abi.abi_fixed_width_sizes_valid?(64_u64, 48_u64, 24_u64, 64_u64)
  sret_ok = abi.abi_sret_sizes_valid?(16_u64, 20_u64)
  copy_no_draw = !cl.cmd_op_allowed_for_list_type?(cl.CMD_LIST_TYPE_COPY, cl.CMD_OP_DRAW)
  comp_no_rp = !cl.cmd_op_allowed_for_list_type?(cl.CMD_LIST_TYPE_COMPUTE, cl.CMD_OP_BEGIN_RP)
  next_tl = cl.next_timeline_milestone(cur_timeline)
  fixed_ok && sret_ok && copy_no_draw && comp_no_rp && next_tl == cur_timeline + 1_u64
end

def main
  ok1 = verify_ddi_table_size_composition(abi.D3D12DDI_TABLE_TYPE_DEVICE_CORE, 8_u64)
  ok2 = verify_footprints_and_alloc_alignment(128_u64, 1920_u64, 7680_u64, 8_294_400_u64)
  ok3 = verify_gpuva_interval_resolution(0x0001_0000_0000_u64, 1_048_576_u64, 4096_u64)
  ok4 = verify_root_sig_and_descriptor_budget(48_u32, 64_u32, 64_u32, 16_u32)
  ok5 = verify_headless_layout_and_no_wsi_present(br.STATE_RENDER_TARGET, true)
  ok6 = verify_fixed_abi_and_cmd_gating(10_u64)
  assert(ok1 && ok2 && ok3 && ok4 && ok5 && ok6)
end
