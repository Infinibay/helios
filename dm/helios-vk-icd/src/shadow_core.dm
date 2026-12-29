# Helios Vulkan 1.3 ICD — Formally Verified 256B `HostShadow` Coherency Engine,
# Buddy/Tier-2 Sub-Allocator Math & ICD ABI Invariants (`no_alloc`, `pure`, cross-target safe)
#
# Encodes and proves the critical invariants documented in `helios-ops/SKILL.md`:
#   1. `SHADOW_PAGE_SIZE = 256` (matching `minUniformBufferOffsetAlignment = 256`) prevents
#      4 KiB false-sharing between adjacent UBO/GPU-written slices in 16 MiB HostShadow rings.
#   2. `write_shadow_range_preserving_cpu_dirty` NEVER overwrites any 256-byte block with
#      newer unflushed CPU writes (root-cause prevention of `NVRM: Xid 109` shader hangs).
#   3. Coalescing merge gap is forced to `0` whenever `pending_readback_ranges` is non-empty.
#   4. Strict submit ordering: `FlushingShadows -> EnqueuedSubmit -> MarkedGpuWrites`.
#   5. Partially overlapped boundary OS write-watch pages keep their dirty bit.

module HeliosVkIcdShadowCore
no_alloc

# ============================================================================
# 1. Canonical Constants (Matching Rust `helios-vk-icd` & Khronos Vulkan 1.3)
# ============================================================================

pub const SHADOW_PAGE_SIZE: UInt64 = 256_u64
pub const SLAB_GRANULARITY: UInt64 = 4096_u64
pub const DEFAULT_OS_PAGE_SIZE: UInt64 = 4096_u64
pub const BUDDY_MIN_BLOCK: UInt64 = 4096_u64
pub const BUDDY_MAX_ORDER: UInt64 = 16_u64
pub const SHM_WARM_EMPTY_CHUNKS_MAX: UInt64 = 2_u64
pub const VK_WHOLE_SIZE: UInt64 = 0xFFFFFFFFFFFFFFFF_u64
pub const MAX_PNEXT_NODES: UInt64 = 64_u64

# Khronos Loader-ICD ABI constants
pub const ICD_LOADER_MAGIC: UInt64 = 0x01CDC0DE_u64
pub const MIN_ICD_LOADER_INTERFACE_VERSION: UInt32 = 5_u32
pub const MAX_ICD_LOADER_INTERFACE_VERSION: UInt32 = 7_u32
pub const VK_SUCCESS: Int32 = 0_i32
pub const VK_INCOMPLETE: Int32 = 5_i32
pub const VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = -1_i32
pub const VK_ERROR_INITIALIZATION_FAILED: Int32 = -3_i32
pub const VK_ERROR_LAYER_NOT_PRESENT: Int32 = -6_i32
pub const VK_ERROR_INCOMPATIBLE_DRIVER: Int32 = -9_i32

# Queue flag bits (for timestamp query gating on GRAPHICS | COMPUTE queues)
pub const VK_QUEUE_GRAPHICS_BIT: UInt32 = 0x00000001_u32
pub const VK_QUEUE_COMPUTE_BIT: UInt32 = 0x00000002_u32
pub const VK_QUEUE_TRANSFER_BIT: UInt32 = 0x00000004_u32

# Strict HostShadow submit-coherency ordering phases (`helios-ops` invariant #1):
pub const SUBMIT_PHASE_IDLE: UInt64 = 0_u64
pub const SUBMIT_PHASE_FLUSHING_SHADOWS: UInt64 = 1_u64
pub const SUBMIT_PHASE_ENQUEUED_SUBMIT: UInt64 = 2_u64
pub const SUBMIT_PHASE_MARKED_GPU_WRITES: UInt64 = 3_u64
pub const SUBMIT_PHASE_SYNCING_READBACKS: UInt64 = 4_u64

# ============================================================================
# 2. Formally Verified 256-Byte `HostShadow` Block & Range Coherency Kernels
# ============================================================================

# Exact number of 256-byte shadow blocks needed to cover `buf_len` bytes.
pub verified total def shadow_block_count(buf_len: UInt64) -> res: UInt64
  requires buf_len <= 4294967296_u64
  ensures  res <= 16777216_u64
  ensures  (buf_len == 0_u64 ==> res == 0_u64)
  ensures  (buf_len > 0_u64 ==> (res >= 1_u64 && res * 256_u64 >= buf_len && (res - 1_u64) * 256_u64 < buf_len))

  if buf_len == 0_u64
    0_u64
  else
    (buf_len + 255_u64) / 256_u64
  end
end

# Maps any byte offset into its containing 256-byte block index.
pub verified total def shadow_block_index(byte_off: UInt64) -> res: UInt64
  requires byte_off <= 4294967296_u64
  ensures  res * 256_u64 <= byte_off && byte_off < (res + 1_u64) * 256_u64

  byte_off / 256_u64
end

pub verified total def shadow_block_start(block_idx: UInt64) -> res: UInt64
  requires block_idx <= 16777216_u64
  ensures  res == block_idx * 256_u64 && (res % 256_u64) == 0_u64

  block_idx * 256_u64
end

pub verified total def shadow_block_end(block_idx: UInt64, buf_len: UInt64) -> res: UInt64
  requires buf_len <= 4294967296_u64
  requires block_idx < shadow_block_count(buf_len)
  ensures  res <= buf_len && res > block_idx * 256_u64 && res - block_idx * 256_u64 <= 256_u64

  bs = block_idx * 256_u64
  if bs + 256_u64 > buf_len
    buf_len
  else
    bs + 256_u64
  end
end

# Resolves Vulkan `offset` + `req_size` (supporting `VK_WHOLE_SIZE`) into a validated
# overflow-safe byte length within `[0, alloc_size]`.
pub verified total def shadow_effective_range_len(
  alloc_size: UInt64,
  offset: UInt64,
  req_size: UInt64
) -> res: UInt64?
  requires alloc_size <= 4294967296_u64
  ensures match res
    when Some(eff) then offset <= alloc_size && eff <= alloc_size - offset
    when None      then offset > alloc_size || (req_size != UInt64::MAX && req_size > alloc_size - offset)
  end

  if offset > alloc_size
    nil
  elsif req_size == UInt64::MAX
    Some(alloc_size - offset)
  elsif req_size > alloc_size - offset
    nil
  else
    Some(req_size)
  end
end

# CRITICAL INVARIANT (`helios-ops`): flush gap-merging MUST drop to 0 whenever any
# pending GPU readback exists on the allocation so stale shadow gaps never clobber GPU writes.
pub verified total def shadow_effective_merge_gap(
  requested_gap: UInt64,
  pending_readback_count: UInt64
) -> res: UInt64
  ensures pending_readback_count > 0_u64 ==> res == 0_u64
  ensures pending_readback_count == 0_u64 ==> res == requested_gap

  if pending_readback_count > 0_u64
    0_u64
  else
    requested_gap
  end
end

# CRITICAL Xid 109 PREVENTION INVARIANT: automatic host->guest readback (`preserve_cpu_dirty == true`)
# MUST NEVER overwrite a 256-byte block that has newer unflushed CPU writes (`block_cpu_dirty == true`).
pub verified total def shadow_should_overwrite_block?(
  preserve_cpu_dirty: Bool,
  block_cpu_dirty: Bool
) -> res: Bool
  ensures (preserve_cpu_dirty && block_cpu_dirty) ==> !res
  ensures !preserve_cpu_dirty ==> res
  ensures !block_cpu_dirty ==> res

  !(preserve_cpu_dirty && block_cpu_dirty)
end

# Proves an OS write-watch dirty bit may only be cleared when `[range_start, range_end)`
# completely covers `[page_start, page_end)`.
pub verified total def shadow_clear_os_page_safe?(
  range_start: UInt64,
  range_end: UInt64,
  page_start: UInt64,
  page_end: UInt64
) -> res: Bool
  requires range_start <= range_end && page_start <= page_end
  ensures  res == (range_start <= page_start && range_end >= page_end)

  range_start <= page_start && range_end >= page_end
end

# Proves strict submit-sync ordering (`helios-ops` invariant #1):
# `mark_submitted_gpu_writes` (phase 3) is ONLY reachable AFTER `FlushingShadows` (1) -> `EnqueuedSubmit` (2).
pub verified total def shadow_submit_order_valid?(
  from_phase: UInt64,
  to_phase: UInt64
) -> res: Bool
  requires from_phase <= 4_u64 && to_phase <= 4_u64
  ensures  from_phase == to_phase ==> !res
  ensures  (to_phase == 3_u64 ==> (res ==> from_phase == 2_u64))
  ensures  (to_phase == 2_u64 ==> (res ==> from_phase == 1_u64))

  (from_phase == SUBMIT_PHASE_IDLE && to_phase == SUBMIT_PHASE_FLUSHING_SHADOWS) ||
  (from_phase == SUBMIT_PHASE_FLUSHING_SHADOWS && to_phase == SUBMIT_PHASE_ENQUEUED_SUBMIT) ||
  (from_phase == SUBMIT_PHASE_ENQUEUED_SUBMIT && to_phase == SUBMIT_PHASE_MARKED_GPU_WRITES) ||
  (from_phase == SUBMIT_PHASE_MARKED_GPU_WRITES && (to_phase == SUBMIT_PHASE_SYNCING_READBACKS || to_phase == SUBMIT_PHASE_IDLE)) ||
  (from_phase == SUBMIT_PHASE_SYNCING_READBACKS && to_phase == SUBMIT_PHASE_IDLE)
end

# Proves timestamp query gating (`helios-ops` invariant #2): never emit on transfer-only queues.
pub verified total def queue_supports_timestamps?(queue_flags: UInt64) -> res: Bool
  ensures ((queue_flags % 4_u64) == 0_u64) ==> !res
  ensures ((queue_flags % 4_u64) != 0_u64) ==> res

  (queue_flags % 4_u64) != 0_u64
end

# ============================================================================
# 3. Formally Verified `ShadowBlockStateTable` (Proves Non-Clobber & Conservation)
# ============================================================================
# Models up to 64 contiguous 256-byte shadow blocks (16 KiB window) with compile-time proof
# that `apply_host_readback_preserving_dirty!` NEVER clears or clobbers a CPU-dirty block!

pub struct ShadowBlockStateTable
  block_count: UInt64
  cpu_dirty_count: UInt64
  clean_count: UInt64
  # 0 = clean (matches host), 1 = cpu_dirty (unflushed CPU write)
  states: FixedArray[UInt8, 64]
  # Per-block generation counter incremented whenever a block is overwritten by host readback
  host_versions: FixedArray[UInt64, 64]

  invariant @block_count <= 64_u64
  invariant @cpu_dirty_count <= @block_count
  invariant @clean_count <= @block_count
  invariant @cpu_dirty_count + @clean_count == @block_count
end

impl ShadowBlockStateTable
  pub verified total def create(block_count: UInt64) -> res: ShadowBlockStateTable
    requires block_count <= 64_u64
    ensures  res.block_count == block_count
    ensures  res.cpu_dirty_count == 0_u64
    ensures  res.clean_count == block_count

    ShadowBlockStateTable.new(
      block_count: block_count,
      cpu_dirty_count: 0_u64,
      clean_count: block_count,
      states: FixedArray.filled(0_u8),
      host_versions: FixedArray.filled(0_u64)
    )
  end

  pub verified total def cpu_dirty_count -> res: UInt64
    ensures res == @cpu_dirty_count && res <= @block_count
    @cpu_dirty_count
  end

  pub verified total def clean_count -> res: UInt64
    ensures res == @clean_count && res <= @block_count
    @clean_count
  end

  pub verified total def block_dirty?(idx: UInt64) -> res: Bool
    ensures idx >= @block_count ==> !res
    return false if idx >= @block_count
    @states[idx] == 1_u8
  end

  pub verified total def block_host_version(idx: UInt64) -> res: UInt64
    ensures idx >= @block_count ==> res == 0_u64
    return 0_u64 if idx >= @block_count
    @host_versions[idx]
  end

  pub verified total def mark_cpu_dirty!(idx: UInt64) -> res: Bool
    ensures idx >= @block_count ==> !res
    ensures res ==> (idx < @block_count && @states[idx] == 1_u8)

    return false if idx >= @block_count
    if @states[idx] == 0_u8
      return false if @clean_count == 0_u64
      @states[idx] = 1_u8
      @clean_count -= 1_u64
      @cpu_dirty_count += 1_u64
      return true
    end
    @states[idx] == 1_u8
  end

  pub verified total def mark_flushed!(idx: UInt64) -> res: Bool
    ensures idx >= @block_count ==> !res
    ensures res ==> (idx < @block_count && @states[idx] == 0_u8)

    return false if idx >= @block_count
    if @states[idx] == 1_u8
      return false if @cpu_dirty_count == 0_u64
      @states[idx] = 0_u8
      @cpu_dirty_count -= 1_u64
      @clean_count += 1_u64
      return true
    end
    @states[idx] == 0_u8
  end

  # Applies host GPU readback over `[first_blk, end_blk)` with `preserve_cpu_dirty = true`.
  # PROVES:
  #   - Returns exact count of overwritten (clean) blocks `<= end_blk - first_blk`
  #   - Every clean block in `[first_blk, end_blk)` receives `new_version`
  #   - Every CPU-dirty block stays untouched (never overwritten by readback!)
  #   - `@cpu_dirty_count` and `@clean_count` remain strictly conserved!
  pub verified total def apply_readback_preserving_dirty!(
    first_blk: UInt64,
    end_blk: UInt64,
    new_version: UInt64
  ) -> res: UInt64
    requires first_blk <= end_blk && end_blk <= @block_count
    ensures  res <= end_blk - first_blk
    ensures  forall k in first_blk...end_blk: @states[k] == 0_u8 ==> @host_versions[k] == new_version

    written: UInt64 = 0_u64
    i = first_blk
    while i < end_blk && i < 64_u64
      invariant i >= first_blk && i <= end_blk && end_blk <= @block_count
      invariant @block_count <= 64_u64
      invariant @cpu_dirty_count <= @block_count
      invariant @clean_count <= @block_count
      invariant @cpu_dirty_count + @clean_count == @block_count
      invariant written <= i - first_blk
      invariant forall k in first_blk...i: @states[k] == 0_u8 ==> @host_versions[k] == new_version
      decreases end_blk - i

      is_dirty = @states[i] == 1_u8
      if shadow_should_overwrite_block?(true, is_dirty)
        @host_versions[i] = new_version
        written += 1_u64
      end
      i += 1_u64
    end
    written
  end

  # Marks all blocks in `[first_blk, end_blk)` CPU-dirty, proving conservation and
  # loop invariant `forall k in first_blk...i: @states[k] == 1_u8`.
  pub verified total def mark_range_cpu_dirty!(
    first_blk: UInt64,
    end_blk: UInt64
  ) -> res: UInt64
    requires first_blk <= end_blk && end_blk <= @block_count
    ensures  res <= end_blk - first_blk
    ensures  forall k in first_blk...end_blk: @states[k] == 1_u8

    newly_dirty: UInt64 = 0_u64
    i = first_blk
    while i < end_blk && i < 64_u64
      invariant i >= first_blk && i <= end_blk && end_blk <= @block_count
      invariant @block_count <= 64_u64
      invariant @cpu_dirty_count <= @block_count
      invariant @clean_count <= @block_count
      invariant @cpu_dirty_count + @clean_count == @block_count
      invariant newly_dirty <= i - first_blk
      invariant forall k in first_blk...i: @states[k] == 1_u8
      decreases end_blk - i

      if @states[i] == 0_u8 && @clean_count > 0_u64
        @states[i] = 1_u8
        @clean_count -= 1_u64
        @cpu_dirty_count += 1_u64
        newly_dirty += 1_u64
      else
        @states[i] = 1_u8
      end
      i += 1_u64
    end
    newly_dirty
  end

  # Counts CPU-dirty blocks in `[first_blk, end_blk)` with verified upper bound `<= end_blk - first_blk`.
  pub verified total def count_dirty_in_range(
    first_blk: UInt64,
    end_blk: UInt64
  ) -> res: UInt64
    requires first_blk <= end_blk && end_blk <= @block_count
    ensures  res <= end_blk - first_blk

    cnt: UInt64 = 0_u64
    i = first_blk
    while i < end_blk && i < 64_u64
      invariant i >= first_blk && i <= end_blk && end_blk <= @block_count
      invariant cnt <= i - first_blk
      decreases end_blk - i

      if @states[i] == 1_u8
        cnt += 1_u64
      end
      i += 1_u64
    end
    cnt
  end
end

# ============================================================================
# 4. Formally Verified Tier-2 Sub-Page, Buddy Order & ICD Version Kernels
# ============================================================================

# Computes Tier 2 sub-page min slot (`256, 512, 1024, 2048` B) or `None` if `>= 4096` B.
pub verified total def compute_tier2_min_slot_verified(
  max_coherent_align: UInt64,
  min_map_align: UInt64
) -> res: UInt64?
  ensures match res
    when Some(s) then (s == 256_u64 || s == 512_u64 || s == 1024_u64 || s == 2048_u64) && s >= max_coherent_align && s >= min_map_align && s < 4096_u64
    when None    then max_coherent_align > 2048_u64 || min_map_align > 2048_u64
  end

  raw = if max_coherent_align > min_map_align then max_coherent_align else min_map_align end
  if raw <= 256_u64
    Some(256_u64)
  elsif raw <= 512_u64
    Some(512_u64)
  elsif raw <= 1024_u64
    Some(1024_u64)
  elsif raw <= 2048_u64
    Some(2048_u64)
  else
    nil
  end
end

# Exact power-of-two block byte size `4096 << order` for buddy orders `0..=16` (4 KiB ..= 256 MiB).
pub verified total def buddy_block_size_for_order(order: UInt64) -> res: UInt64
  requires order <= 16_u64
  ensures  res >= 4096_u64 && res <= 268435456_u64 && (res % 4096_u64) == 0_u64
  ensures  order == 0_u64 ==> res == 4096_u64
  ensures  order == 12_u64 ==> res == 16777216_u64
  ensures  order == 13_u64 ==> res == 33554432_u64
  ensures  order == 15_u64 ==> res == 134217728_u64
  ensures  order == 16_u64 ==> res == 268435456_u64

  match order
    when 0_u64  then 4096_u64
    when 1_u64  then 8192_u64
    when 2_u64  then 16384_u64
    when 3_u64  then 32768_u64
    when 4_u64  then 65536_u64
    when 5_u64  then 131072_u64
    when 6_u64  then 262144_u64
    when 7_u64  then 524288_u64
    when 8_u64  then 1048576_u64
    when 9_u64  then 2097152_u64
    when 10_u64 then 4194304_u64
    when 11_u64 then 8388608_u64
    when 12_u64 then 16777216_u64
    when 13_u64 then 33554432_u64
    when 14_u64 then 67108864_u64
    when 15_u64 then 134217728_u64
    when _      then 268435456_u64
  end
end

# Computes minimal buddy order `o <= max_order` covering `size_bytes` (`<= 256 MiB`).
pub verified total def buddy_order_for_size_verified(
  size_bytes: UInt64,
  max_order: UInt64
) -> res: UInt64?
  requires max_order <= 16_u64
  ensures match res
    when Some(o) then o <= max_order && buddy_block_size_for_order(o) >= size_bytes
    when None    then size_bytes > buddy_block_size_for_order(max_order)
  end

  o: UInt64 = if size_bytes <= 4096_u64
    0_u64
  elsif size_bytes <= 8192_u64
    1_u64
  elsif size_bytes <= 16384_u64
    2_u64
  elsif size_bytes <= 32768_u64
    3_u64
  elsif size_bytes <= 65536_u64
    4_u64
  elsif size_bytes <= 131072_u64
    5_u64
  elsif size_bytes <= 262144_u64
    6_u64
  elsif size_bytes <= 524288_u64
    7_u64
  elsif size_bytes <= 1048576_u64
    8_u64
  elsif size_bytes <= 2097152_u64
    9_u64
  elsif size_bytes <= 4194304_u64
    10_u64
  elsif size_bytes <= 8388608_u64
    11_u64
  elsif size_bytes <= 16777216_u64
    12_u64
  elsif size_bytes <= 33554432_u64
    13_u64
  elsif size_bytes <= 67108864_u64
    14_u64
  elsif size_bytes <= 134217728_u64
    15_u64
  elsif size_bytes <= 268435456_u64
    16_u64
  else
    return nil
  end
  if o <= max_order then Some(o) else nil end
end

# Khronos Loader-ICD interface version negotiation (supports v5..=v7).
pub verified total def icd_negotiate_version_verified(requested: UInt64) -> res: UInt64?
  ensures match res
    when Some(v) then v >= 5_u64 && v <= 7_u64 && v <= requested
    when None    then requested < 5_u64
  end

  if requested < 5_u64
    nil
  elsif requested > 7_u64
    Some(7_u64)
  else
    Some(requested)
  end
end

# Vulkan `VK_MAKE_API_VERSION(variant, major, minor, patch)`.
pub verified total def vk_make_api_version_verified(
  variant: UInt64,
  major: UInt64,
  minor: UInt64,
  patch: UInt64
) -> res: UInt64
  requires variant <= 7_u64 && major <= 127_u64 && minor <= 1023_u64 && patch <= 4095_u64
  ensures  res <= 4294967295_u64
  ensures  (res % 4096_u64) == patch
  ensures  ((res / 4096_u64) % 1024_u64) == minor

  variant * 536870912_u64 + major * 4194304_u64 + minor * 4096_u64 + patch
end

# C1 fix: valid device slots are strictly 1..=255 (slot 0 is reserved invalid).
pub verified total def device_slot_valid?(slot: UInt64) -> res: Bool
  ensures res == (slot >= 1_u64 && slot <= 255_u64)
  slot >= 1_u64 && slot <= 255_u64
end

# H4 fix: hard cycle-guard bound for Vulkan `pNext` linked-list traversal (`< 64`).
pub verified total def pnext_chain_step_safe?(depth: UInt64) -> res: Bool
  ensures res == (depth < 64_u64)
  depth < 64_u64
end

# ============================================================================
# 5. Fast 64-Bit Word-Mixing 256B Shadow Page Hash (`no_alloc`, matches Rust bit-for-bit)
# ============================================================================

def rotl64(x: UInt64, r: UInt64) -> UInt64
  (x << r) | (x >> (64_u64 - r))
end

# Bit-exact port of Rust `helios_vk_icd::memory::hash_shadow_page` operating on `[addr .. addr + len)`.
pub def hash_shadow_page_addr(addr: UInt64, len: UInt64) -> UInt64
  h: UInt64 = 0xCBF29CE484222325_u64 ^ len
  i: UInt64 = 0_u64
  while i + 8_u64 <= len
    b0 = Mem.volatile_read_u8(addr + i).to_u64
    b1 = Mem.volatile_read_u8(addr + i + 1_u64).to_u64
    b2 = Mem.volatile_read_u8(addr + i + 2_u64).to_u64
    b3 = Mem.volatile_read_u8(addr + i + 3_u64).to_u64
    b4 = Mem.volatile_read_u8(addr + i + 4_u64).to_u64
    b5 = Mem.volatile_read_u8(addr + i + 5_u64).to_u64
    b6 = Mem.volatile_read_u8(addr + i + 6_u64).to_u64
    b7 = Mem.volatile_read_u8(addr + i + 7_u64).to_u64
    w = b0 | (b1 << 8_u64) | (b2 << 16_u64) | (b3 << 24_u64) |
        (b4 << 32_u64) | (b5 << 40_u64) | (b6 << 48_u64) | (b7 << 56_u64)
    h = h ^ w
    h = rotl64(h * 0x9E3779B97F4A7C15_u64, 27_u64)
    i += 8_u64
  end
  if i < len
    tail: UInt64 = 0_u64
    shift: UInt64 = 0_u64
    while i < len
      tail = tail | (Mem.volatile_read_u8(addr + i).to_u64 << shift)
      shift += 8_u64
      i += 1_u64
    end
    h = h ^ tail
    h = rotl64(h * 0x9E3779B97F4A7C15_u64, 27_u64)
  end
  h ^ (h >> 33_u64)
end
