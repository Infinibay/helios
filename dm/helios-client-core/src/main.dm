# Helios Client Core — Package Entrypoint & Cross-Module Formal Verification (`no_alloc`)
# Owns:    Package entrypoint importing all freestanding WDDM client core modules & composition proofs
# Flow:    dm verify --all-modules --audit-specs --lock-specs specs.lock src/main.dm
# Failure: cross-compile or verification fails on any ABI, alignment, or contract violation
# Debug:   Run `dm test` and `helios/tests/abi_verify/extract_c_abi.py --diff-dm-json`

module HeliosClientCoreMain
no_alloc

import win_heap as wheap
import wddm_abi as wabi
import dxgi_formats as fmt
import win_shm_transport as tr
import vk_wire_client as vkw
import blake3_fs as b3
import vk_gpu_wire as wire
import vk_gpu_client as gpu_cli

# Cross-module proof: `HostShadow` 5-phase submit cycle always terminates cleanly back in IDLE.
pub verified total def verify_submit_order_full_cycle -> res: Bool
  ensures res

  s0 = vkw.submit_phase_transition_valid?(0_u32, 1_u32)
  s1 = vkw.submit_phase_transition_valid?(1_u32, 2_u32)
  s2 = vkw.submit_phase_transition_valid?(2_u32, 3_u32)
  s3 = vkw.submit_phase_transition_valid?(3_u32, 4_u32)
  s4 = vkw.submit_phase_transition_valid?(4_u32, 0_u32)
  bad = vkw.submit_phase_transition_valid?(0_u32, 2_u32)
  s0 && s1 && s2 && s3 && s4 && !bad
end

# Cross-module proof: WoW64 clamped SHM view is always a valid `ESC_MAP_SHM_USER` range at offset 0.
pub verified total def verify_wow64_escape_map_always_valid?(
  total_shm_size: UInt64,
  requested_cap: UInt64
) -> res: Bool
  requires total_shm_size >= 4096_u64 && (total_shm_size % 4096_u64) == 0_u64
  requires requested_cap >= 4096_u64 && requested_cap <= 134217728_u64
  ensures  res

  view_len = tr.wow64_clamped_view_len(total_shm_size, requested_cap)
  wabi.escape_map_range_valid?(0_u64, view_len, total_shm_size)
end

# Cross-module proof: over-aligned `win_heap` user pointer always fits inside the allocated raw block.
pub verified total def verify_win_heap_overaligned_in_bounds?(
  raw_addr: UInt64,
  size: UInt64,
  align: UInt64
) -> res: Bool
  requires size > 0_u64 && size <= 1073741824_u64
  requires align > 16_u64 && align <= 65536_u64
  requires (align & (align - 1_u64)) == 0_u64
  requires raw_addr <= UInt64::MAX - 1073741824_u64 - 65536_u64 - 16_u64
  ensures  res

  raw_sz = wheap.win_heap_raw_alloc_size(size, align)
  user_addr = wheap.win_heap_align_user_addr(raw_addr, align)
  user_addr >= raw_addr + 8_u64 && user_addr + size <= raw_addr + raw_sz
end

# Cross-module proof: BC7 4x4 pitch & 8-mip subresource index are strictly aligned and injective.
pub verified total def verify_bc7_pitch_and_subresource?(
  width: UInt64,
  mip_slice: UInt32,
  array_slice: UInt32
) -> res: Bool
  requires width >= 1_u64 && width <= 16384_u64
  requires mip_slice < 8_u32 && array_slice < 512_u32
  ensures  res

  bdim = fmt.dxgi_format_block_dim(fmt.DXGI_FORMAT_BC7_UNORM)
  bbytes = fmt.dxgi_format_block_bytes(fmt.DXGI_FORMAT_BC7_UNORM)
  pitch = fmt.calc_row_pitch(width, bdim, bbytes)
  sub = fmt.calc_subresource(mip_slice, array_slice, 8_u32)
  (pitch % 16_u64) == 0_u64 && (sub % 8_u32) == mip_slice && (sub / 8_u32) == array_slice
end

# Cross-module proof: `DynamicStagingRing` aligned allocation + fence reclaim preserves safety invariants.
pub verified total def verify_staging_ring_aligned_reclaim?(
  write_off: UInt64,
  align: UInt64,
  alloc_len: UInt64,
  cap: UInt64,
  fence_val: UInt64
) -> res: Bool
  requires cap >= 65536_u64 && cap <= 1073741824_u64
  requires align == 16_u64 || align == 64_u64 || align == 256_u64
  requires write_off + align + alloc_len <= cap
  requires alloc_len > 0_u64
  ensures  res

  aligned = vkw.staging_ring_align_offset(write_off, align)
  safe = vkw.staging_ring_alloc_safe?(aligned, 0_u64, cap, alloc_len, aligned)
  reclaim_ok = vkw.staging_epoch_reclaimable?(fence_val, fence_val)
  (aligned % align) == 0_u64 && safe && reclaim_ok
end

# Cross-module proof: DXVK device context derivation, HCMD slice alignment & QueueSubmit2 framing compose safely.
pub verified total def verify_vk_gpu_client_wire_invariants?(
  inst_ctx_id: UInt64,
  device_slot: UInt8,
  wait_cnt: UInt32,
  sig_cnt: UInt32,
  slice_bytes: UInt64
) -> res: Bool
  requires inst_ctx_id > 0_u64 && inst_ctx_id <= 0x00FF_FFFF_FFFF_FFFF_u64
  requires device_slot >= 1_u8
  requires wait_cnt <= 64_u32 && sig_cnt <= 64_u32
  requires slice_bytes <= 1048576_u64
  ensures  res

  dev_cid = wire.dxvk_device_context_id(inst_ctx_id, device_slot)
  hdr_len = wire.queue_submit2_hdr_bytes(wait_cnt, sig_cnt)
  s_wire = vkw.hcmd_slice_wire_bytes(slice_bytes)
  cv_off = b3.blake3_cv_slot_offset(53_u64, 7_u64)
  (dev_cid / 256_u64) == inst_ctx_id && hdr_len >= 40_u64 && (s_wire % 8_u64) == 0_u64 && cv_off == 431_u64
end
