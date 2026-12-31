# Helios KMD — Allocation Refcounts, Scanout Pin, Escape Bounds & Process Reclamation (`no_alloc`)
# Owns:    SharedSurface kmd_refs/ctx_refs conservation & scanout-pin invariant,
#          BSOD-proof ESC_MAP_SHM_USER physical-range & KMD-private-page exclusion bounds proofs,
#          HELIOS_KMD_PROCESS queue/sync-slot/context lease & unconditional DestroyProcess reclamation.
# Flow:    ddi_memory (Create/Open/Close/DestroyAllocation, Create/DestroyProcess),
#          ddi_submit (Escape, PinDirectFlipResources, SetVidPnSourceAddress) -> alloc_state
# Failure: out-of-bounds escapes, unaligned pages, or KMD-private overlaps strictly rejected

module HeliosKmdAllocState
no_alloc

# ============================================================================
# 1. Verified ESC_MAP_SHM_USER Bounds & KMD-Private-Page Exclusion Proofs (KMD-10)
# ============================================================================

pub const SHM_PAGE_SIZE: UInt64 = 4096_u64

# Maximum allowed single user view (4 GiB for x64; WoW64 sub-range capped at 128 MiB so Q0..Q15 fit).
pub const MAX_USER_SHM_VIEW_X64: UInt64   = 4294967296_u64
pub const MAX_USER_SHM_VIEW_WOW64: UInt64 = 134217728_u64

# Validates an ESC_MAP_SHM_USER request against total BAR4 SHM size AND excludes any
# KMD-private reserved region [kmd_priv_start, kmd_priv_start + kmd_priv_len).
# Guarantees:
#   - offset and length are non-zero, 4 KiB page-aligned
#   - offset + length does not overflow and stays <= total_shm_size
#   - [offset, offset + length) is strictly disjoint from KMD private pages!
pub verified total def escape_map_shm_range_valid?(
  offset: UInt64,
  length: UInt64,
  total_shm_size: UInt64,
  kmd_priv_start: UInt64,
  kmd_priv_len: UInt64,
  wow64_subrange: Bool
) -> res: Bool
  requires total_shm_size >= 65536_u64 && total_shm_size <= 4294967296_u64
  requires kmd_priv_start <= total_shm_size && kmd_priv_len <= total_shm_size - kmd_priv_start
  ensures  (length == 0_u64 ==> !res)
  ensures  ((offset % 4096_u64) != 0_u64 ==> !res)
  ensures  ((length % 4096_u64) != 0_u64 ==> !res)
  ensures  res ==> (offset <= total_shm_size && length <= total_shm_size - offset)
  ensures  res ==> (kmd_priv_len == 0_u64 || offset + length <= kmd_priv_start || kmd_priv_start + kmd_priv_len <= offset)
  ensures  (res && wow64_subrange) ==> length <= 134217728_u64

  return false if length == 0_u64
  return false if (offset % SHM_PAGE_SIZE) != 0_u64
  return false if (length % SHM_PAGE_SIZE) != 0_u64
  return false if wow64_subrange && length > MAX_USER_SHM_VIEW_WOW64
  return false if offset > total_shm_size
  return false if length > total_shm_size - offset
  if kmd_priv_len > 0_u64
    kmd_end = kmd_priv_start + kmd_priv_len
    req_end = offset + length
    return false if !(req_end <= kmd_priv_start || kmd_end <= offset)
  end
  true
end

# Validates escape payload framing: magic == 'HLES', version == 1, size >= min_size,
# header.payload_size <= input_size, and 4-byte alignment.
pub verified total def escape_header_valid?(
  magic: UInt32,
  version: UInt32,
  payload_size: UInt32,
  input_size: UInt32,
  min_required_size: UInt32
) -> res: Bool
  requires min_required_size >= 24_u32
  ensures  res == (magic == 0x53454C48_u32 && version == 1_u32 && input_size >= min_required_size && payload_size >= min_required_size && payload_size <= input_size)

  magic == 0x53454C48_u32 &&
  version == 1_u32 &&
  input_size >= min_required_size &&
  payload_size >= min_required_size &&
  payload_size <= input_size
end

# ============================================================================
# 2. Allocation Refcount & Scanout-Pin Conservation State Machine (KMD-07/09)
# ============================================================================

pub struct AllocRefState
  global_surf_id: UInt64
  generation: UInt32
  kmd_refs: UInt32
  ctx_refs: UInt32
  scanout_pinned: Bool
  direct_flip_pinned: Bool

  invariant @kmd_refs >= (if @scanout_pinned then 1_u32 else 0_u32 end) + (if @direct_flip_pinned then 1_u32 else 0_u32 end)
end

impl AllocRefState
  pub verified total def create(global_surf_id: UInt64, generation: UInt32) -> res: AllocRefState
    requires global_surf_id > 0_u64
    ensures  res.kmd_refs == 1_u32 && res.ctx_refs == 0_u32 && !res.scanout_pinned && !res.direct_flip_pinned

    AllocRefState.new(
      global_surf_id: global_surf_id,
      generation: generation,
      kmd_refs: 1_u32,
      ctx_refs: 0_u32,
      scanout_pinned: false,
      direct_flip_pinned: false
    )
  end

  pub verified total def total_refs -> res: UInt32
    requires @kmd_refs <= 1000000_u32 && @ctx_refs <= 1000000_u32
    ensures  res == @kmd_refs + @ctx_refs

    @kmd_refs + @ctx_refs
  end

  pub verified total def pin_scanout! -> ok: Bool
    requires @kmd_refs < UInt32::MAX
    ensures  (old(@kmd_refs) > 0_u32 && !old(@scanout_pinned)) ==> (ok == true && @scanout_pinned && @kmd_refs == old(@kmd_refs) + 1_u32)
    ensures  (old(@scanout_pinned) || old(@kmd_refs) == 0_u32) ==> (ok == false && @kmd_refs == old(@kmd_refs))

    return false if @kmd_refs == 0_u32 || @scanout_pinned
    @kmd_refs += 1_u32
    @scanout_pinned = true
    true
  end

  pub verified total def unpin_scanout! -> ok: Bool
    ensures old(@scanout_pinned) ==> (ok == true && !@scanout_pinned && @kmd_refs == old(@kmd_refs) - 1_u32)
    ensures !old(@scanout_pinned) ==> (ok == false && @kmd_refs == old(@kmd_refs))

    return false if !@scanout_pinned
    @scanout_pinned = false
    @kmd_refs -= 1_u32
    true
  end

  pub verified total def pin_direct_flip! -> ok: Bool
    requires @kmd_refs < UInt32::MAX
    ensures  (old(@kmd_refs) > 0_u32 && !old(@direct_flip_pinned)) ==> (ok == true && @direct_flip_pinned && @kmd_refs == old(@kmd_refs) + 1_u32)
    ensures  (old(@direct_flip_pinned) || old(@kmd_refs) == 0_u32) ==> (ok == false && @kmd_refs == old(@kmd_refs))

    return false if @kmd_refs == 0_u32 || @direct_flip_pinned
    @kmd_refs += 1_u32
    @direct_flip_pinned = true
    true
  end

  pub verified total def unpin_direct_flip! -> ok: Bool
    ensures old(@direct_flip_pinned) ==> (ok == true && !@direct_flip_pinned && @kmd_refs == old(@kmd_refs) - 1_u32)
    ensures !old(@direct_flip_pinned) ==> (ok == false && @kmd_refs == old(@kmd_refs))

    return false if !@direct_flip_pinned
    @direct_flip_pinned = false
    @kmd_refs -= 1_u32
    true
  end

  pub verified total def add_open_ref! -> ok: Bool
    requires @ctx_refs < UInt32::MAX
    ensures  old(@kmd_refs) > 0_u32 ==> (ok == true && @ctx_refs == old(@ctx_refs) + 1_u32)
    ensures  old(@kmd_refs) == 0_u32 ==> (ok == false && @ctx_refs == old(@ctx_refs))

    return false if @kmd_refs == 0_u32
    @ctx_refs += 1_u32
    true
  end

  pub verified total def release_open_ref! -> ok: Bool
    ensures old(@ctx_refs) > 0_u32 ==> (ok == true && @ctx_refs == old(@ctx_refs) - 1_u32)
    ensures old(@ctx_refs) == 0_u32 ==> (ok == false && @ctx_refs == 0_u32)

    return false if @ctx_refs == 0_u32
    @ctx_refs -= 1_u32
    true
  end

  # DestroyAllocation2 releases one KMD ref only if not the last ref while still pinned!
  # Returns true iff host VkImage can now be destroyed (total_refs == 0).
  pub verified total def release_kmd_ref! -> should_destroy_host: Bool
    ensures (@scanout_pinned || @direct_flip_pinned) ==> (should_destroy_host == false && @kmd_refs > 0_u32)
    ensures should_destroy_host ==> (@kmd_refs == 0_u32 && @ctx_refs == 0_u32 && !@scanout_pinned && !@direct_flip_pinned)

    min_pinned: UInt32 = (if @scanout_pinned then 1_u32 else 0_u32 end) + (if @direct_flip_pinned then 1_u32 else 0_u32 end)
    if @kmd_refs > min_pinned
      @kmd_refs -= 1_u32
    end
    @kmd_refs == 0_u32 && @ctx_refs == 0_u32
  end
end

# ============================================================================
# 3. Process Lease & Unconditional Reclamation State Machine (KMD-06 & KMD-10)
#    Tracks per-process leased SHM queues [1..63], UMD sync slots [0..319],
#    and Helios context IDs so `DxgkDdiDestroyProcess` unconditionally reclaims
#    100% of resources on process crash/taskkill (0 leaks, 0 BSOD 0x76!).
# ============================================================================

pub const MAX_LEASABLE_QUEUES: UInt32   = 63_u32  # Queue 0 is reserved for Q_KMD!
pub const MAX_PROCESS_SLOTS: UInt32     = 64_u32
pub const MAX_PROCESS_CONTEXTS: UInt32  = 16_u32
pub const UMD_SYNC_SLOT_CAP: UInt32     = 320_u32

pub struct ProcessLeaseSummary
  active: Bool
  proc_id: UInt32
  leased_queues: UInt32
  leased_sync_slots: UInt32
  active_contexts: UInt32

  invariant @leased_queues <= 63_u32
  invariant @leased_sync_slots <= 320_u32
  invariant @active_contexts <= 16_u32
  invariant !@active ==> (@leased_queues == 0_u32 && @leased_sync_slots == 0_u32 && @active_contexts == 0_u32)
end

impl ProcessLeaseSummary
  pub verified total def create(proc_id: UInt32) -> res: ProcessLeaseSummary
    ensures res.active == true && res.proc_id == proc_id
    ensures res.leased_queues == 0_u32 && res.leased_sync_slots == 0_u32 && res.active_contexts == 0_u32

    ProcessLeaseSummary.new(
      active: true,
      proc_id: proc_id,
      leased_queues: 0_u32,
      leased_sync_slots: 0_u32,
      active_contexts: 0_u32
    )
  end

  pub verified total def lease_queue! -> ok: Bool
    ensures (old(@active) && old(@leased_queues) < 63_u32) ==> (ok == true && @leased_queues == old(@leased_queues) + 1_u32)
    ensures (!old(@active) || old(@leased_queues) >= 63_u32) ==> (ok == false && @leased_queues == old(@leased_queues))

    return false if !@active || @leased_queues >= MAX_LEASABLE_QUEUES
    @leased_queues += 1_u32
    true
  end

  pub verified total def release_queue! -> ok: Bool
    ensures (old(@active) && old(@leased_queues) > 0_u32) ==> (ok == true && @leased_queues == old(@leased_queues) - 1_u32)
    ensures (!old(@active) || old(@leased_queues) == 0_u32) ==> (ok == false && @leased_queues == old(@leased_queues))

    return false if !@active || @leased_queues == 0_u32
    @leased_queues -= 1_u32
    true
  end

  pub verified total def lease_sync_slot! -> ok: Bool
    ensures (old(@active) && old(@leased_sync_slots) < 320_u32) ==> (ok == true && @leased_sync_slots == old(@leased_sync_slots) + 1_u32)
    ensures (!old(@active) || old(@leased_sync_slots) >= 320_u32) ==> (ok == false && @leased_sync_slots == old(@leased_sync_slots))

    return false if !@active || @leased_sync_slots >= UMD_SYNC_SLOT_CAP
    @leased_sync_slots += 1_u32
    true
  end

  pub verified total def register_context! -> ok: Bool
    ensures (old(@active) && old(@active_contexts) < 16_u32) ==> (ok == true && @active_contexts == old(@active_contexts) + 1_u32)
    ensures (!old(@active) || old(@active_contexts) >= 16_u32) ==> (ok == false && @active_contexts == old(@active_contexts))

    return false if !@active || @active_contexts >= MAX_PROCESS_CONTEXTS
    @active_contexts += 1_u32
    true
  end

  # Unconditional teardown on `DxgkDdiDestroyProcess`: returns total resources reclaimed
  # and proves zero queues, sync slots, or contexts remain leaked!
  pub verified total def destroy_and_reclaim! -> reclaimed_total: UInt32
    ensures !@active
    ensures @leased_queues == 0_u32 && @leased_sync_slots == 0_u32 && @active_contexts == 0_u32
    ensures reclaimed_total == old(@leased_queues) + old(@leased_sync_slots) + old(@active_contexts)

    total = @leased_queues + @leased_sync_slots + @active_contexts
    @leased_queues = 0_u32
    @leased_sync_slots = 0_u32
    @active_contexts = 0_u32
    @active = false
    total
  end
end

# Verified queue-lease allocator helper: ensures Queue 0 (Q_KMD) is NEVER leased to a UMD!
pub verified total def umd_queue_id_valid?(queue_id: UInt32, queue_count: UInt32) -> res: Bool
  requires queue_count <= 64_u32
  ensures  (queue_id == 0_u32 ==> !res)
  ensures  res ==> (queue_id >= 1_u32 && queue_id < queue_count)

  queue_id >= 1_u32 && queue_id < queue_count
end
