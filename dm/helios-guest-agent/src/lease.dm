# Helios Guest Agent — Queue & COHERENT_SHM Super-Slab Lease Manager
# Owns:    LeaseManager, queue leasing, 8 MiB sub-slab chunk acquire/release, PID reclamation
# Flow:    unix_server / windows_server -> lease -> helios-shm superblock & queue table
# Failure: returns BROKER_CHUNK_STATUS_EXHAUSTED cleanly; preserves lease conservation
# Debug:   HELIOS_DEBUG=shm (verified by tests/lease_reclaim_test.dm)

module HeliosGuestAgentLease

import helios_shm.geometry as shm_geom
import protocol as proto

# ============================================================================
# 1. Client & Windows-Exclusive Lifecycle State Constants
# ============================================================================

# Client broker connection lifecycle states (FD/client state machine):
pub const CLIENT_STATE_CONNECTED: UInt64 = 0_u64
pub const CLIENT_STATE_LEASED: UInt64 = 1_u64
pub const CLIENT_STATE_RECLAIMING: UInt64 = 2_u64
pub const CLIENT_STATE_RELEASED: UInt64 = 3_u64
pub const CLIENT_STATE_OVERFLOWED: UInt64 = 4_u64
pub const CLIENT_STATE_CLOSED: UInt64 = 5_u64
pub const CLIENT_STATE_QUARANTINED: UInt64 = 6_u64

# Legacy Windows single-owner ivshmem.sys exclusive lease phases:
pub const WIN_PHASE_IDLE: UInt64 = 0_u64
pub const WIN_PHASE_ACTIVE: UInt64 = 1_u64
pub const WIN_PHASE_RECLAIMING: UInt64 = 2_u64

# Per-slot state in verified QueueQuotaTracker:
pub const QSLOT_FREE: UInt8 = 0_u8
pub const QSLOT_ACTIVE: UInt8 = 1_u8
pub const QSLOT_QUARANTINED: UInt8 = 2_u8

# ============================================================================
# 2. Formally Verified Sub-Slab Chunk, Quota & Lifecycle Kernels
# ============================================================================

# Clamps `super_slab_size / 8 MiB` into `[1, 32]` chunks per super-slab.
pub verified total def chunks_per_slab_clamped(super_slab_size: UInt64) -> res: UInt64
  ensures res >= 1_u64 && res <= 32_u64
  ensures super_slab_size < 16777216_u64 ==> res == 1_u64
  ensures super_slab_size >= 268435456_u64 ==> res == 32_u64

  raw = super_slab_size / 8388608_u64
  if raw < 1_u64
    1_u64
  elsif raw > 32_u64
    32_u64
  else
    raw
  end
end

# Exact overflow-free 32-bit chunk free mask for `count in 0..=32` chunks.
# Proves exact values for all canonical power-of-two chunk counts (1, 2, 4, 8, 16, 32)
# without any `1 << 32` shift-overflow UB.
pub verified total def chunk_bits_mask_verified(count: UInt64) -> res: UInt64
  requires count <= 32_u64
  ensures  res <= 4294967295_u64
  ensures  count == 0_u64 ==> res == 0_u64
  ensures  count == 1_u64 ==> res == 1_u64
  ensures  count == 2_u64 ==> res == 3_u64
  ensures  count == 4_u64 ==> res == 15_u64
  ensures  count == 8_u64 ==> res == 255_u64
  ensures  count == 16_u64 ==> res == 65535_u64
  ensures  count == 32_u64 ==> res == 4294967295_u64
  ensures  count > 0_u64 ==> res >= 1_u64

  match count
    when 0_u64  then 0_u64
    when 1_u64  then 1_u64
    when 2_u64  then 3_u64
    when 3_u64  then 7_u64
    when 4_u64  then 15_u64
    when 5_u64  then 31_u64
    when 6_u64  then 63_u64
    when 7_u64  then 127_u64
    when 8_u64  then 255_u64
    when 9_u64  then 511_u64
    when 10_u64 then 1023_u64
    when 11_u64 then 2047_u64
    when 12_u64 then 4095_u64
    when 13_u64 then 8191_u64
    when 14_u64 then 16383_u64
    when 15_u64 then 32767_u64
    when 16_u64 then 65535_u64
    when 17_u64 then 131071_u64
    when 18_u64 then 262143_u64
    when 19_u64 then 524287_u64
    when 20_u64 then 1048575_u64
    when 21_u64 then 2097151_u64
    when 22_u64 then 4194303_u64
    when 23_u64 then 8388607_u64
    when 24_u64 then 16777215_u64
    when 25_u64 then 33554431_u64
    when 26_u64 then 67108863_u64
    when 27_u64 then 134217727_u64
    when 28_u64 then 268435455_u64
    when 29_u64 then 536870911_u64
    when 30_u64 then 1073741823_u64
    when 31_u64 then 2147483647_u64
    when _      then 4294967295_u64
  end
end

# Runtime shift helper matching Rust `chunk_run_bits(start_chunk, count)`.
pub def chunk_run_bits_u32(start_chunk: UInt8, count: UInt8) -> UInt32
  return 0_u32 if count == 0_u8 || start_chunk >= 32_u8
  clamped_c: UInt64 = if count > 32_u8 then 32_u64 else count.to_u64 end
  mask = chunk_bits_mask_verified(clamped_c).to_u32
  mask << start_chunk.to_u32
end

# Proves a power-of-two sub-slab chunk run is in-bounds and naturally aligned.
pub verified total def chunk_run_valid?(
  start_chunk: UInt64,
  count: UInt64,
  chunks_per_slab: UInt64
) -> res: Bool
  requires chunks_per_slab >= 1_u64 && chunks_per_slab <= 32_u64
  requires count == 1_u64 || count == 2_u64 || count == 4_u64 || count == 8_u64 || count == 16_u64 || count == 32_u64
  ensures  res ==> (start_chunk + count <= chunks_per_slab && (start_chunk % count) == 0_u64)
  ensures  start_chunk + count > chunks_per_slab ==> !res

  aligned = if count == 1_u64
    true
  elsif count == 2_u64
    (start_chunk % 2_u64) == 0_u64
  elsif count == 4_u64
    (start_chunk % 4_u64) == 0_u64
  elsif count == 8_u64
    (start_chunk % 8_u64) == 0_u64
  elsif count == 16_u64
    (start_chunk % 16_u64) == 0_u64
  else
    start_chunk == 0_u64
  end
  start_chunk <= chunks_per_slab && count <= chunks_per_slab - start_chunk && aligned
end

# Proves chunk byte offset is 8 MiB aligned and fits in UInt32 (< 256 MiB).
pub verified total def chunk_byte_offset_verified(
  start_chunk: UInt64,
  chunks_per_slab: UInt64
) -> res: UInt64
  requires chunks_per_slab >= 1_u64 && chunks_per_slab <= 32_u64
  requires start_chunk < chunks_per_slab
  ensures  res == start_chunk * 8388608_u64
  ensures  (res % 8388608_u64) == 0_u64
  ensures  res + 8388608_u64 <= chunks_per_slab * 8388608_u64
  ensures  res <= 268435456_u64

  start_chunk * 8388608_u64
end

# Proves safe inverse decode from wire `base_offset` to chunk index in `[0, chunks_per_slab)`.
pub verified total def chunk_offset_to_index(
  base_offset: UInt64,
  chunks_per_slab: UInt64
) -> res: UInt64?
  requires chunks_per_slab >= 1_u64 && chunks_per_slab <= 32_u64
  ensures match res
    when Some(idx) then idx < chunks_per_slab && idx * 8388608_u64 == base_offset && (base_offset % 8388608_u64) == 0_u64
    when None      then (base_offset % 8388608_u64) != 0_u64 || base_offset >= chunks_per_slab * 8388608_u64
  end

  if (base_offset % 8388608_u64) != 0_u64
    nil
  elsif base_offset >= chunks_per_slab * 8388608_u64
    nil
  else
    Some(base_offset / 8388608_u64)
  end
end

# Proves exact minimal power-of-two chunk count `need in {1, 2, 4, 8, 16, 32}` covering `min_bytes`.
pub verified total def needed_chunks_pow2(
  min_bytes: UInt64,
  chunks_per_slab: UInt64
) -> res: UInt64?
  requires chunks_per_slab >= 1_u64 && chunks_per_slab <= 32_u64
  ensures match res
    when Some(c) then (c == 1_u64 || c == 2_u64 || c == 4_u64 || c == 8_u64 || c == 16_u64 || c == 32_u64) && c <= chunks_per_slab && c * 8388608_u64 >= min_bytes
    when None    then min_bytes > chunks_per_slab * 8388608_u64 || (min_bytes > 8388608_u64 && chunks_per_slab < 2_u64) || (min_bytes > 16777216_u64 && chunks_per_slab < 4_u64) || (min_bytes > 33554432_u64 && chunks_per_slab < 8_u64) || (min_bytes > 67108864_u64 && chunks_per_slab < 16_u64) || (min_bytes > 134217728_u64 && chunks_per_slab < 32_u64)
  end

  eff = if min_bytes == 0_u64 then 1_u64 else min_bytes end
  if eff <= 8388608_u64
    Some(1_u64)
  elsif eff <= 16777216_u64
    if 2_u64 <= chunks_per_slab then Some(2_u64) else nil end
  elsif eff <= 33554432_u64
    if 4_u64 <= chunks_per_slab then Some(4_u64) else nil end
  elsif eff <= 67108864_u64
    if 8_u64 <= chunks_per_slab then Some(8_u64) else nil end
  elsif eff <= 134217728_u64
    if 16_u64 <= chunks_per_slab then Some(16_u64) else nil end
  elsif eff <= 268435456_u64
    if 32_u64 <= chunks_per_slab then Some(32_u64) else nil end
  else
    nil
  end
end

# Proves exact conservation of SPSC queues across free, active, and quarantined pools.
pub verified total def queue_conservation_valid?(
  total_queues: UInt64,
  free_count: UInt64,
  active_count: UInt64,
  quarantined_count: UInt64
) -> res: Bool
  requires total_queues <= 64_u64
  requires free_count <= 64_u64 && active_count <= 64_u64 && quarantined_count <= 64_u64
  ensures  res == (free_count + active_count + quarantined_count == total_queues)

  free_count + active_count + quarantined_count == total_queues
end

# Proves exact conservation of 8 MiB sub-slab chunks across free and leased pools.
pub verified total def slab_chunk_conservation_valid?(
  total_chunks: UInt64,
  free_chunks: UInt64,
  leased_chunks: UInt64
) -> res: Bool
  requires total_chunks <= 8192_u64
  requires free_chunks <= 8192_u64 && leased_chunks <= 8192_u64
  ensures  res == (free_chunks + leased_chunks == total_chunks)

  free_chunks + leased_chunks == total_chunks
end

# Proves valid FD/client broker lifecycle state-machine transitions (no resurrection from Closed, no self-loops).
pub verified total def client_phase_transition_valid?(
  from_state: UInt64,
  to_state: UInt64
) -> res: Bool
  requires from_state <= 6_u64 && to_state <= 6_u64
  ensures  from_state == 5_u64 ==> !res
  ensures  from_state == to_state ==> !res
  ensures  res ==> (from_state != 5_u64 && from_state != to_state)

  if from_state == CLIENT_STATE_CONNECTED
    to_state == CLIENT_STATE_LEASED || to_state == CLIENT_STATE_OVERFLOWED || to_state == CLIENT_STATE_CLOSED
  elsif from_state == CLIENT_STATE_LEASED
    to_state == CLIENT_STATE_RECLAIMING || to_state == CLIENT_STATE_CLOSED
  elsif from_state == CLIENT_STATE_RECLAIMING
    to_state == CLIENT_STATE_RELEASED || to_state == CLIENT_STATE_QUARANTINED
  elsif from_state == CLIENT_STATE_RELEASED || from_state == CLIENT_STATE_QUARANTINED || from_state == CLIENT_STATE_OVERFLOWED
    to_state == CLIENT_STATE_CLOSED
  else
    false
  end
end

# Proves valid Windows legacy single-owner exclusive phase cycle: Idle -> Active -> Reclaiming -> Idle.
pub verified total def win_exclusive_phase_transition_valid?(
  from_phase: UInt64,
  to_phase: UInt64
) -> res: Bool
  requires from_phase <= 2_u64 && to_phase <= 2_u64
  ensures  from_phase == to_phase ==> !res
  ensures  res == ((from_phase == 0_u64 && to_phase == 1_u64) || (from_phase == 1_u64 && to_phase == 2_u64) || (from_phase == 2_u64 && to_phase == 0_u64))

  (from_phase == WIN_PHASE_IDLE && to_phase == WIN_PHASE_ACTIVE) ||
  (from_phase == WIN_PHASE_ACTIVE && to_phase == WIN_PHASE_RECLAIMING) ||
  (from_phase == WIN_PHASE_RECLAIMING && to_phase == WIN_PHASE_IDLE)
end

# Overflow-safe strictly monotonic generation & lease-ID counters (saturating at UInt64::MAX).
pub verified total def next_generation_monotonic(gen: UInt64) -> res: UInt64
  ensures res >= gen
  ensures gen < UInt64::MAX ==> res == gen + 1_u64
  ensures gen == UInt64::MAX ==> res == UInt64::MAX

  if gen == UInt64::MAX then UInt64::MAX else gen + 1_u64 end
end

pub verified total def next_lease_id_monotonic(id: UInt64) -> res: UInt64
  requires id >= 1_u64
  ensures  res >= id && res >= 1_u64
  ensures  id < UInt64::MAX ==> res == id + 1_u64
  ensures  id == UInt64::MAX ==> res == UInt64::MAX

  if id == UInt64::MAX then UInt64::MAX else id + 1_u64 end
end

# ============================================================================
# 3. Formally Verified QueueQuotaTracker (Compile-Time Conservation & Quarantine)
# ============================================================================

pub struct QueueQuotaTracker
  total_queues: UInt64
  free_count: UInt64
  active_count: UInt64
  quarantined_count: UInt64
  slots: FixedArray[UInt8, 64]

  invariant @total_queues <= 64_u64
  invariant @free_count <= @total_queues
  invariant @active_count <= @total_queues
  invariant @quarantined_count <= @total_queues
  invariant @free_count + @active_count + @quarantined_count == @total_queues
end

impl QueueQuotaTracker
  pub verified total def create(total_queues: UInt64) -> res: QueueQuotaTracker
    requires total_queues <= 64_u64
    ensures  res.total_queues == total_queues
    ensures  res.free_count == total_queues
    ensures  res.active_count == 0_u64
    ensures  res.quarantined_count == 0_u64

    QueueQuotaTracker.new(
      total_queues: total_queues,
      free_count: total_queues,
      active_count: 0_u64,
      quarantined_count: 0_u64,
      slots: FixedArray.filled(0_u8)
    )
  end

  pub verified total def free_count -> res: UInt64
    ensures res == @free_count && res <= @total_queues
    @free_count
  end

  pub verified total def active_count -> res: UInt64
    ensures res == @active_count && res <= @total_queues
    @active_count
  end

  pub verified total def quarantined_count -> res: UInt64
    ensures res == @quarantined_count && res <= @total_queues
    @quarantined_count
  end

  pub verified total def slot_state(q: UInt64) -> res: UInt8
    ensures q >= @total_queues ==> res == 255_u8
    if q >= @total_queues
      255_u8
    else
      @slots[q]
    end
  end

  # Acquires the lowest-index free queue slot (preserving exact conservation).
  pub verified total def acquire_slot! -> res: UInt64?
    ensures match res
      when Some(idx) then idx < @total_queues && @free_count + @active_count + @quarantined_count == @total_queues
      when None      then @free_count + @active_count + @quarantined_count == @total_queues
    end

    return nil if @free_count == 0_u64
    i: UInt64 = 0_u64
    while i < @total_queues
      invariant i <= @total_queues
      invariant @total_queues <= 64_u64
      invariant @free_count >= 1_u64
      invariant @free_count + @active_count + @quarantined_count == @total_queues
      invariant forall k in 0_u64...i: @slots[k] != 0_u8
      decreases @total_queues - i

      if @slots[i] == 0_u8
        @slots[i] = 1_u8
        @free_count -= 1_u64
        @active_count += 1_u64
        return Some(i)
      end
      i += 1_u64
    end
    nil
  end

  # Releases an active queue back to free (`quarantine == false`) or quarantined (`quarantine == true`).
  # Rejects double-release, free-slot release, or out-of-bounds indices cleanly.
  pub verified total def release_slot!(q: UInt64, quarantine: Bool) -> res: Bool
    ensures q >= @total_queues ==> !res
    ensures res ==> @total_queues > 0_u64
    ensures (res && quarantine) ==> @quarantined_count >= 1_u64
    ensures (res && !quarantine) ==> @free_count >= 1_u64

    return false if q >= @total_queues || @active_count == 0_u64
    return false if @slots[q] != 1_u8
    if quarantine
      @slots[q] = 2_u8
      @active_count -= 1_u64
      @quarantined_count += 1_u64
    else
      @slots[q] = 0_u8
      @active_count -= 1_u64
      @free_count += 1_u64
    end
    true
  end

  # Resets all slots (clearing active & quarantined queues) on `helios-host` restart.
  pub verified total def reset_all!(new_total_queues: UInt64)
    requires new_total_queues <= 64_u64
    ensures  @total_queues == new_total_queues
    ensures  @free_count == new_total_queues
    ensures  @active_count == 0_u64
    ensures  @quarantined_count == 0_u64

    @total_queues = new_total_queues
    @free_count = new_total_queues
    @active_count = 0_u64
    @quarantined_count = 0_u64
    @slots = FixedArray.filled(0_u8)
  end
end

# ============================================================================
# 4. Canonical Super-Slab Geometry Helper & Runtime LeaseManager
# ============================================================================

# Computes `super_slab_count` matching `helios-shm` & `helios-vk-icd`.
pub def compute_super_slab_count(coherent_heap_size: UInt64) -> UInt32
  shm_geom.compute_super_slab_geometry(coherent_heap_size).slab_count
end

pub struct LeasedChunk
  slab_id: UInt16
  start_chunk: UInt8
  chunk_count: UInt8
end

impl LeasedChunk
  pub def eq?(other: LeasedChunk) -> Bool
    @slab_id == other.slab_id &&
    @start_chunk == other.start_chunk &&
    @chunk_count == other.chunk_count
  end
end

pub struct ActiveLease
  lease_id: UInt64
  queue_id: UInt32
  has_slab: Bool
  slab_id: UInt32
  chunks: Array[LeasedChunk]
end

pub struct ChunkGrant
  slab_id: UInt16
  base_offset: UInt32
  chunk_count: UInt16
end

impl ChunkGrant
  pub def eq?(other: ChunkGrant) -> Bool
    @slab_id == other.slab_id &&
    @base_offset == other.base_offset &&
    @chunk_count == other.chunk_count
  end
end

pub struct LeaseAcquireResult
  lease_id: Option[UInt64]
  reply: proto.BrokerLeaseReply
end

# Tracks a live lease across client connection lifetime (generation-tagged for safe disconnect).
pub struct LeaseTicket
  lease_id: UInt64
  generation: UInt64
  queue_start: UInt32
  queue_count: UInt32
  quarantine_queue: Bool
  state: UInt64
end

impl LeaseTicket
  pub def create(lease_id: UInt64, generation: UInt64, queue_start: UInt32, queue_count: UInt32) -> LeaseTicket
    LeaseTicket.new(
      lease_id: lease_id,
      generation: generation,
      queue_start: queue_start,
      queue_count: queue_count,
      quarantine_queue: false,
      state: CLIENT_STATE_LEASED
    )
  end

  pub def mark_quarantined!
    @quarantine_queue = true
  end

  pub def begin_reclaim! -> Bool
    return false if !client_phase_transition_valid?(@state, CLIENT_STATE_RECLAIMING)
    @state = CLIENT_STATE_RECLAIMING
    true
  end

  pub def finish_reclaim!(quarantined: Bool) -> Bool
    target = if quarantined then CLIENT_STATE_QUARANTINED else CLIENT_STATE_RELEASED end
    return false if !client_phase_transition_valid?(@state, target)
    @quarantine_queue = quarantined
    @state = target
    true
  end

  pub def close! -> Bool
    return false if !client_phase_transition_valid?(@state, CLIENT_STATE_CLOSED)
    @state = CLIENT_STATE_CLOSED
    true
  end
end

def popcount_u32(v: UInt32) -> UInt64
  x = v
  cnt: UInt64 = 0_u64
  while x != 0_u32
    x = x & (x - 1_u32)
    cnt += 1_u64
  end
  cnt
end

def sort_u32_desc!(mut arr: Array[UInt32])
  n = arr.size.to_i64
  i = 1
  while i < n
    j = i
    while j > 0 && arr[j] > arr[j - 1]
      tmp = arr[j - 1]
      arr[j - 1] = arr[j]
      arr[j] = tmp
      j -= 1
    end
    i += 1
  end
end

def arr_contains_u32?(arr: Array[UInt32], v: UInt32) -> Bool
  n = arr.size.to_i64
  i = 0
  while i < n
    return true if arr[i] == v
    i += 1
  end
  false
end

# Tracks disjoint SPSC queue indices and `COHERENT_SHM` super-slab / 8 MiB sub-slab partitions
# across guest processes.
pub struct LeaseManager
  shm_len: UInt64
  total_queues: UInt32
  has_slabs: Bool
  chunks_per_slab: UInt8
  generation: UInt64
  next_lease_id: UInt64
  free_queues: Array[UInt32]
  quarantined_queues: Array[UInt32]
  free_slabs: Array[UInt32]
  slab_chunk_free: Array[UInt32]
  active: Array[ActiveLease]
  quota: QueueQuotaTracker
end

impl LeaseManager
  pub def create(total_queues: UInt32, total_slabs: UInt32, shm_len: UInt64) -> LeaseManager
    LeaseManager.create_with_slab_size(total_queues, total_slabs, 33554432_u64, shm_len)
  end

  pub def create_with_slab_size(
    total_queues: UInt32,
    total_slabs: UInt32,
    super_slab_size: UInt64,
    shm_len: UInt64
  ) -> LeaseManager
    eff_queues: UInt32 = if total_queues > 64_u32 then 64_u32 else total_queues end
    cps = chunks_per_slab_clamped(super_slab_size)
    full_mask = chunk_bits_mask_verified(cps).to_u32

    fq = Array[UInt32].with_capacity(eff_queues.to_u64)
    q = eff_queues
    while q > 0_u32
      q -= 1_u32
      fq.push!(q)
    end

    fs = Array[UInt32].with_capacity(total_slabs.to_u64)
    s = total_slabs
    while s > 0_u32
      s -= 1_u32
      fs.push!(s)
    end

    scf = Array[UInt32].with_capacity(total_slabs.to_u64)
    si: UInt32 = 0_u32
    while si < total_slabs
      scf.push!(full_mask)
      si += 1_u32
    end

    LeaseManager.new(
      shm_len: shm_len,
      total_queues: eff_queues,
      has_slabs: total_slabs > 0_u32,
      chunks_per_slab: cps.to_u8,
      generation: 1_u64,
      next_lease_id: 1_u64,
      free_queues: take fq,
      quarantined_queues: Array[UInt32].new,
      free_slabs: take fs,
      slab_chunk_free: take scf,
      active: Array[ActiveLease].new,
      quota: QueueQuotaTracker.create(eff_queues.to_u64)
    )
  end

  pub def generation -> UInt64 = @generation
  pub def shm_len -> UInt64 = @shm_len
  pub def has_slabs? -> Bool = @has_slabs
  pub def chunks_per_slab -> UInt8 = @chunks_per_slab
  pub def active_count -> Size = @active.size
  pub def free_queue_count -> Size = @free_queues.size
  pub def quarantined_count -> Size = @quarantined_queues.size

  pub def quarantined_queues -> Array[UInt32]
    out = Array[UInt32].with_capacity(@quarantined_queues.size)
    n = @quarantined_queues.size.to_i64
    i = 0
    while i < n
      out.push!(@quarantined_queues[i])
      i += 1
    end
    out
  end

  pub def total_chunk_count -> UInt64
    @slab_chunk_free.size * @chunks_per_slab.to_u64
  end

  pub def free_chunk_count -> UInt64
    total: UInt64 = 0_u64
    n = @slab_chunk_free.size.to_i64
    i = 0
    while i < n
      total += popcount_u32(@slab_chunk_free[i])
      i += 1
    end
    total
  end

  pub def leased_chunk_count -> UInt64
    tot = total_chunk_count
    free = free_chunk_count
    if free <= tot then tot - free else 0_u64 end
  end

  def find_active_idx(lease_id: UInt64) -> Int64
    n = @active.size.to_i64
    i = 0
    while i < n
      return i if @active[i].lease_id == lease_id
      i += 1
    end
    -1
  end

  # Static-slab lease acquisition (decoupled SHM queue + optional disjoint super-slab).
  pub def acquire! -> LeaseAcquireResult
    if @free_queues.empty?
      return LeaseAcquireResult.new(lease_id: None, reply: proto.BrokerLeaseReply.overflow(@shm_len))
    end
    queue_id = @free_queues.pop!
    _ = @quota.acquire_slot!

    has_slab = false
    slab_id: UInt32 = 0_u32
    if @has_slabs && !@free_slabs.empty?
      s = @free_slabs.pop!
      has_slab = true
      slab_id = s
      if s.to_size < @slab_chunk_free.size
        @slab_chunk_free[s.to_size] = 0_u32
      end
    end

    lid = @next_lease_id
    @next_lease_id = next_lease_id_monotonic(@next_lease_id)
    @active.push!(ActiveLease.new(
      lease_id: lid,
      queue_id: queue_id,
      has_slab: has_slab,
      slab_id: slab_id,
      chunks: Array[LeasedChunk].new
    ))
    reply = proto.BrokerLeaseReply.new(
      magic: proto.magic_hlbr_bytes,
      status: proto.BROKER_STATUS_GRANTED,
      queue_start: queue_id,
      queue_count: 1_u32,
      slab_start: if has_slab then slab_id else 0_u32 end,
      slab_count: if has_slab then 1_u32 else 0_u32 end,
      shm_len: @shm_len
    )
    LeaseAcquireResult.new(lease_id: Some(lid), reply: reply)
  end

  # On-demand lease acquisition: grants a disjoint SPSC queue with ZERO upfront slab reservation.
  pub def acquire_ondemand! -> LeaseAcquireResult
    if @free_queues.empty?
      return LeaseAcquireResult.new(lease_id: None, reply: proto.BrokerLeaseReply.overflow(@shm_len))
    end
    queue_id = @free_queues.pop!
    _ = @quota.acquire_slot!

    lid = @next_lease_id
    @next_lease_id = next_lease_id_monotonic(@next_lease_id)
    @active.push!(ActiveLease.new(
      lease_id: lid,
      queue_id: queue_id,
      has_slab: false,
      slab_id: 0_u32,
      chunks: Array[LeasedChunk].new
    ))
    reply = proto.BrokerLeaseReply.new(
      magic: proto.magic_hlbr_bytes,
      status: proto.BROKER_STATUS_GRANTED,
      queue_start: queue_id,
      queue_count: 1_u32,
      slab_start: if @has_slabs then proto.BROKER_ONDEMAND_SLAB_MARKER else 0_u32 end,
      slab_count: 0_u32,
      shm_len: @shm_len
    )
    LeaseAcquireResult.new(lease_id: Some(lid), reply: reply)
  end

  # Atomically verifies `self.generation == expected_generation` before `acquire_ondemand!`.
  pub def acquire_ondemand_for_generation!(
    expected_generation: UInt64
  ) -> Option[LeaseAcquireResult]
    return None if @generation != expected_generation
    Some(acquire_ondemand!)
  end

  # Dynamically leases a naturally-aligned power-of-two run of 8 MiB chunks within one super-slab.
  # Best-fit pass packs sub-slab requests into already-partially-allocated slabs before breaking
  # pristine empty super-slabs.
  pub def acquire_chunk!(lease_id: UInt64, min_bytes: UInt64) -> Option[ChunkGrant]
    return None if !@has_slabs
    a_idx = find_active_idx(lease_id)
    return None if a_idx < 0

    cps_u64 = @chunks_per_slab.to_u64
    need_u64 = match needed_chunks_pow2(if min_bytes == 0_u64 then 1_u64 else min_bytes end, cps_u64)
      when Some(n) then n
      when None    then return None
    end
    need = need_u64.to_u8
    full_mask = chunk_bits_mask_verified(cps_u64).to_u32
    slab_n = @slab_chunk_free.size.to_i64

    # Pass 0 (when need < chunks_per_slab): partial slabs only; Pass 1: pristine slabs.
    pass_count = if need_u64 < cps_u64 then 2 else 1 end
    p = 0
    while p < pass_count
      partial_only = if pass_count == 2 then p == 0 else false end
      s_idx = 0
      while s_idx < slab_n
        mask = @slab_chunk_free[s_idx]
        is_pristine = mask == full_mask
        if partial_only != is_pristine
          c: UInt64 = 0_u64
          while c + need_u64 <= cps_u64
            bits = chunk_run_bits_u32(c.to_u8, need)
            if bits != 0_u32 && (mask & bits) == bits
              @slab_chunk_free[s_idx] = mask & (bits ^ 0xFFFFFFFF_u32)
              @active[a_idx].chunks.push!(LeasedChunk.new(
                slab_id: s_idx.to_u16,
                start_chunk: c.to_u8,
                chunk_count: need
              ))
              bo = chunk_byte_offset_verified(c, cps_u64).to_u32
              return Some(ChunkGrant.new(
                slab_id: s_idx.to_u16,
                base_offset: bo,
                chunk_count: need.to_u16
              ))
            end
            c += need_u64
          end
        end
        s_idx += 1
      end
      p += 1
    end
    None
  end

  # Releases a previously leased sub-slab chunk range back to the shared free pool.
  pub def release_chunk!(
    lease_id: UInt64,
    slab_id: UInt16,
    base_offset: UInt32,
    chunk_count: UInt16
  ) -> Bool
    cps_u64 = @chunks_per_slab.to_u64
    start_idx_u64 = match chunk_offset_to_index(base_offset.to_u64, cps_u64)
      when Some(idx) then idx
      when None      then return false
    end
    return false if chunk_count == 0_u16 || chunk_count > 32_u16
    a_idx = find_active_idx(lease_id)
    return false if a_idx < 0

    target = LeasedChunk.new(
      slab_id: slab_id,
      start_chunk: start_idx_u64.to_u8,
      chunk_count: chunk_count.to_u8
    )
    cn = @active[a_idx].chunks.size.to_i64
    pos = -1
    ci = 0
    while ci < cn
      if @active[a_idx].chunks[ci].eq?(target)
        pos = ci
        break
      end
      ci += 1
    end
    return false if pos < 0

    # Swap-remove from active lease's chunks list
    last = cn - 1
    if pos != last
      @active[a_idx].chunks[pos] = @active[a_idx].chunks[last]
    end
    _ = @active[a_idx].chunks.pop!

    if slab_id.to_size < @slab_chunk_free.size
      bits = chunk_run_bits_u32(target.start_chunk, target.chunk_count)
      @slab_chunk_free[slab_id.to_size] = @slab_chunk_free[slab_id.to_size] | bits
    end
    true
  end

  # Reclaims a lease (queue + static slab + ALL dynamic chunks) on client disconnect/crash.
  pub def release!(lease_id: UInt64)
    release_with_quarantine!(lease_id, false)
  end

  # Reclaims a lease; when `quarantine_queue` is `true`, quarantines the queue until host restart.
  pub def release_with_quarantine!(lease_id: UInt64, quarantine_queue: Bool)
    a_idx = find_active_idx(lease_id)
    return if a_idx < 0

    # Extract lease fields and swap-remove from @active
    lease_q = @active[a_idx].queue_id
    lease_has_slab = @active[a_idx].has_slab
    lease_slab_id = @active[a_idx].slab_id
    chunks_copy = Array[LeasedChunk].with_capacity(@active[a_idx].chunks.size)
    cn = @active[a_idx].chunks.size.to_i64
    ci = 0
    while ci < cn
      chunks_copy.push!(@active[a_idx].chunks[ci])
      ci += 1
    end

    last = @active.size.to_i64 - 1
    if a_idx != last
      @active[a_idx] = @active[last]
    end
    _ = @active.pop!

    _ = @quota.release_slot!(lease_q.to_u64, quarantine_queue)
    if quarantine_queue
      if !arr_contains_u32?(@quarantined_queues, lease_q)
        @quarantined_queues.push!(lease_q)
      end
    else
      @free_queues.push!(lease_q)
      sort_u32_desc!(mut @free_queues)
    end

    if lease_has_slab
      @free_slabs.push!(lease_slab_id)
      sort_u32_desc!(mut @free_slabs)
      if lease_slab_id.to_size < @slab_chunk_free.size
        @slab_chunk_free[lease_slab_id.to_size] = chunk_bits_mask_verified(@chunks_per_slab.to_u64).to_u32
      end
    end

    ci = 0
    while ci < cn
      ch = chunks_copy[ci]
      if ch.slab_id.to_size < @slab_chunk_free.size
        bits = chunk_run_bits_u32(ch.start_chunk, ch.chunk_count)
        @slab_chunk_free[ch.slab_id.to_size] = @slab_chunk_free[ch.slab_id.to_size] | bits
      end
      ci += 1
    end
  end

  pub def set_shm_len!(shm_len: UInt64)
    @shm_len = shm_len
  end

  # Resets all queues, slabs, and active leases after a `helios-host` restart while bumping
  # `generation` and preserving strictly monotonic `next_lease_id`.
  pub def reset_geometry!(
    total_queues: UInt32,
    total_slabs: UInt32,
    super_slab_size: UInt64
  ) -> UInt64
    eff_queues: UInt32 = if total_queues > 64_u32 then 64_u32 else total_queues end
    cps = chunks_per_slab_clamped(super_slab_size)
    full_mask = chunk_bits_mask_verified(cps).to_u32

    @generation = next_generation_monotonic(@generation)
    @total_queues = eff_queues
    @has_slabs = total_slabs > 0_u32
    @chunks_per_slab = cps.to_u8

    @free_queues.clear!
    q = eff_queues
    while q > 0_u32
      q -= 1_u32
      @free_queues.push!(q)
    end

    @quarantined_queues.clear!
    @free_slabs.clear!
    s = total_slabs
    while s > 0_u32
      s -= 1_u32
      @free_slabs.push!(s)
    end

    @slab_chunk_free.clear!
    si: UInt32 = 0_u32
    while si < total_slabs
      @slab_chunk_free.push!(full_mask)
      si += 1_u32
    end

    @active.clear!
    @quota.reset_all!(eff_queues.to_u64)
    @generation
  end

  # Dispatches a validated 16-byte `BrokerChunkReq` for `lease_id` into a 16-byte `BrokerChunkResp`.
  pub def handle_chunk_request!(lease_id: UInt64, req: proto.BrokerChunkReq) -> proto.BrokerChunkResp
    opcode = req.opcode
    echoed_op = (opcode & 0xFF_u32).to_u8
    rid = req.req_id
    if opcode == proto.BROKER_CHUNK_OP_ACQUIRE
      min_bytes: UInt64 = if req.arg0 == 0_u32 then 1_u64 else req.arg0.to_u64 end
      match acquire_chunk!(lease_id, min_bytes)
        when Some(g) then
          proto.BrokerChunkResp.new(
            magic: proto.magic_hlbc_bytes,
            status: proto.BROKER_CHUNK_STATUS_GRANTED,
            op: echoed_op,
            req_id: rid,
            slab_id: g.slab_id,
            chunk_count: g.chunk_count,
            base_offset: g.base_offset
          )
        when None then
          proto.BrokerChunkResp.new(
            magic: proto.magic_hlbc_bytes,
            status: proto.BROKER_CHUNK_STATUS_EXHAUSTED,
            op: echoed_op,
            req_id: rid,
            slab_id: 0_u16,
            chunk_count: 0_u16,
            base_offset: 0_u32
          )
      end
    elsif opcode == proto.BROKER_CHUNK_OP_RELEASE
      sid = proto.unpack_release_slab_id(req.arg0.to_u64).to_u16
      cnt = proto.unpack_release_chunk_count(req.arg0.to_u64).to_u16
      bo = req.arg1
      ok = release_chunk!(lease_id, sid, bo, cnt)
      proto.BrokerChunkResp.new(
        magic: proto.magic_hlbc_bytes,
        status: if ok then proto.BROKER_CHUNK_STATUS_GRANTED else proto.BROKER_CHUNK_STATUS_EXHAUSTED end,
        op: echoed_op,
        req_id: rid,
        slab_id: sid,
        chunk_count: cnt,
        base_offset: bo
      )
    else
      proto.BrokerChunkResp.new(
        magic: proto.magic_hlbc_bytes,
        status: proto.BROKER_CHUNK_STATUS_EXHAUSTED,
        op: echoed_op,
        req_id: rid,
        slab_id: 0_u16,
        chunk_count: 0_u16,
        base_offset: 0_u32
      )
    end
  end
end
