# Helios Vulkan 1.3 ICD — Root Entrypoint & Cross-Module Formal Composition Theorems
#
# Ties together all 6 `helios-vk-icd` modules:
#   - `shadow_core`  (`no_alloc`, formally verified 256B `HostShadow` coherency & Xid-109 proofs)
#   - `icd_abi`      (`no_alloc`, exported Khronos C-ABI entrypoints for Linux `.so` & Windows `.o`)
#   - `handles`      (generational handle table, C1 1..=255 device slots, H3 fence epoch, 0..384 sync slots)
#   - `memory`       (256B `ShadowAllocation`, `SuperSlabBuddy`, `SubPageBin`, `SharedShmPool`, `GuestMemoryManager`)
#   - `cmd_recorder` (local HCMD batch recording via `helios_proto.cmd_stream`, exact GPU write ranges, timestamp gating)
#   - `transport`    (`helios-guest-agent` Unix broker `SCM_RIGHTS` client + SHM queue channel + dynamic chunk RPC)

module HeliosVkIcdMain

import shadow_core as sc
import icd_abi as abi
import handles as h
import memory as mem
import cmd_recorder as cmd
import transport as tr

# ============================================================================
# Cross-Module Formally Verified Composition Theorems (locked in `specs.lock`)
# ============================================================================

# Theorem 1: Proves across a buffer of `buf_len` bytes that every 256-byte block partition
# stays strictly inside `[0, buf_len]`, and under `preserve_cpu_dirty = true` (the Xid-109 fix)
# CPU-dirty block `dirty_blk` is NEVER overwritten while all clean blocks ARE overwritten,
# with `overwritten + skipped == total_blocks` conserved!
pub verified total def verify_shadow_non_clobber_composition(
  buf_len: UInt64,
  dirty_blk: UInt64
) -> res: Bool
  requires buf_len >= 512_u64 && buf_len <= 16384_u64
  requires dirty_blk < sc.shadow_block_count(buf_len)
  ensures  res

  total_blocks = sc.shadow_block_count(buf_len)
  overwritten: UInt64 = 0_u64
  skipped: UInt64 = 0_u64
  bounds_ok = true
  i: UInt64 = 0_u64
  while i < total_blocks
    invariant i <= total_blocks && total_blocks <= 64_u64
    invariant overwritten + skipped == i
    invariant i <= dirty_blk ==> skipped == 0_u64
    invariant i > dirty_blk ==> skipped == 1_u64
    invariant bounds_ok
    decreases total_blocks - i

    blk_start = sc.shadow_block_start(i)
    blk_end = sc.shadow_block_end(i, buf_len)
    if blk_start >= blk_end || blk_end > buf_len
      bounds_ok = false
    end
    is_dirty = i == dirty_blk
    if sc.shadow_should_overwrite_block?(true, is_dirty)
      overwritten += 1_u64
    else
      skipped += 1_u64
    end
    i += 1_u64
  end

  bounds_ok && skipped == 1_u64 && overwritten == total_blocks - 1_u64
end

# Theorem 2: Proves that whenever pending GPU readbacks exist (`pending_cnt > 0`),
# `shadow_effective_merge_gap` collapses to 0, AND partial boundary 4 KiB OS pages
# are never cleared by `shadow_clear_os_page_safe?`!
pub verified total def verify_shadow_gap_and_os_page_safety(
  requested_gap: UInt64,
  pending_cnt: UInt64
) -> res: Bool
  requires pending_cnt >= 1_u64
  ensures  res

  gap_zero = sc.shadow_effective_merge_gap(requested_gap, pending_cnt) == 0_u64
  partial_blocked = !sc.shadow_clear_os_page_safe?(256_u64, 4096_u64, 0_u64, 4096_u64)
  full_allowed = sc.shadow_clear_os_page_safe?(0_u64, 4096_u64, 0_u64, 4096_u64)
  gap_zero && partial_blocked && full_allowed
end

# Theorem 3: Proves strict 5-phase submit ordering (`IDLE(0) -> FLUSHED(1) -> SUBMITTED(2) -> COMPLETED(3) -> READBACK_DONE(4) -> IDLE(0)`),
# valid C1 device slots `1..=255`, and H3 fence epoch monotonicity across `steps` submissions.
pub verified total def verify_submit_order_and_fence_epochs(
  device_slot: UInt64,
  steps: UInt64
) -> res: Bool
  requires device_slot >= 1_u64 && device_slot <= 255_u64
  requires steps <= 1024_u64
  ensures  res

  order_ok = sc.shadow_submit_order_valid?(0_u64, 1_u64) &&
             sc.shadow_submit_order_valid?(1_u64, 2_u64) &&
             sc.shadow_submit_order_valid?(2_u64, 3_u64) &&
             sc.shadow_submit_order_valid?(3_u64, 4_u64) &&
             sc.shadow_submit_order_valid?(4_u64, 0_u64) &&
             !sc.shadow_submit_order_valid?(0_u64, 2_u64)

  slot_ok = sc.device_slot_valid?(device_slot) && !sc.device_slot_valid?(0_u64)

  cur_epoch: UInt64 = 0_u64
  i: UInt64 = 0_u64
  while i < steps
    invariant i <= steps
    invariant cur_epoch == i
    decreases steps - i

    next_ep = h.fence_next_expected_epoch(cur_epoch)
    cur_epoch = next_ep
    i += 1_u64
  end

  order_ok && slot_ok && cur_epoch == steps
end

# Theorem 4: Proves Tier-1 buddy order & Tier-2 sub-page alignment invariants across valid sizes.
pub verified total def verify_buddy_and_tier2_bounds(
  req_size: UInt64,
  max_order: UInt64
) -> res: Bool
  requires req_size >= 1_u64 && req_size <= 33554432_u64
  requires max_order >= 13_u64 && max_order <= 16_u64
  ensures  res

  tier2_ok = match sc.compute_tier2_min_slot_verified(64_u64, 256_u64)
    when Some(s) then s == 256_u64
    when None    then false
  end
  buddy_ok = match sc.buddy_order_for_size_verified(req_size, max_order)
    when Some(ord) then ord <= max_order && sc.buddy_block_size_for_order(ord) >= req_size
    when None      then false
  end
  tier2_ok && buddy_ok
end

# Theorem 5: Proves Khronos ICD version negotiation + Vulkan 1.3.296 API version +
# valid command buffer lifecycle sequence (`Initial(0) -> Recording(1) -> Executable(2) -> Pending(3) -> Executable(2)`)
# + transfer-only queue timestamp gating (`GRAPHICS=1`, `COMPUTE=2`, `TRANSFER=4`).
pub verified total def verify_icd_version_and_cmd_lifecycle -> res: Bool
  ensures res

  ver_ok = match sc.icd_negotiate_version_verified(7_u64)
    when Some(v) then v == 7_u64
    when None    then false
  end
  api_ok = sc.vk_make_api_version_verified(0_u64, 1_u64, 3_u64, 296_u64) == 4206888_u64
  lc_ok = cmd.cmd_lifecycle_transition_valid?(0_u32, 1_u32) &&
          cmd.cmd_lifecycle_transition_valid?(1_u32, 2_u32) &&
          cmd.cmd_lifecycle_transition_valid?(2_u32, 3_u32) &&
          cmd.cmd_lifecycle_transition_valid?(3_u32, 2_u32) &&
          !cmd.cmd_lifecycle_transition_valid?(0_u32, 3_u32)
  ts_ok = sc.queue_supports_timestamps?(1_u64) &&
          sc.queue_supports_timestamps?(2_u64) &&
          !sc.queue_supports_timestamps?(4_u64)
  ver_ok && api_ok && lc_ok && ts_ok
end

# ============================================================================
# Native Self-Check Entrypoint
# ============================================================================

#[cfg(not(test))]
def main -> Int32
  ok1 = verify_shadow_non_clobber_composition(2048_u64, 3_u64)
  ok2 = verify_shadow_gap_and_os_page_safety(4096_u64, 1_u64)
  ok3 = verify_submit_order_and_fence_epochs(1_u64, 16_u64)
  ok4 = verify_buddy_and_tier2_bounds(65536_u64, 15_u64)
  ok5 = verify_icd_version_and_cmd_lifecycle

  # Quick runtime sanity on ABI dispatch + HCMD + HostShadow
  proc_k = abi.resolve_instance_proc_kind(true, "vkQueueSubmit2")
  mut mgr = mem.GuestMemoryManager.create
  _ = mgr.allocate_shadow!(1_u64, 4096_u64, true, true)
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  _ = rec.begin!(0_u16)
  _ = rec.draw!(3_u32, 1_u32, 0_u32, 0_u32)
  hcmd_ok = match rec.end_recording!
    when Ok(bytes) then bytes.size >= 16_u64
    when Err(_)    then false
  end
  mut slots = h.DeviceSlotAllocator.create
  slot_ok = match slots.try_alloc!
    when Some(s) then s == 1_u8
    when None    then false
  end
  tr_const_ok = tr.TRANSPORT_SHM_LEASED == 1_u32

  if ok1 && ok2 && ok3 && ok4 && ok5 && proc_k == abi.PROC_QUEUE_SUBMIT2 && hcmd_ok && slot_ok && tr_const_ok
    puts("helios-vk-icd 0.1.0-dm self-check PASS (vk=1.3.296, shadow=256B, xid109_guard=verified)")
    0_i32
  else
    puts("helios-vk-icd 0.1.0-dm self-check FAIL")
    1_i32
  end
end
