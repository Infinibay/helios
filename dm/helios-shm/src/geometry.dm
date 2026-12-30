# Helios SHM — Layout Geometry Calculator & Disjoint Bounds Proofs (`no_alloc`)
# Owns:    ShmLayoutConfig, QueueRingGeometry, ComputedShmGeometry & super-slab tiling
# Flow:    ShmHostSession.init & ShmGuestSession.attach -> geometry.compute
# Failure: rejects misaligned, overlapping, or oversized SHM configs via ShmGeometryErr
# Debug:   HELIOS_DEBUG=shm (verified by tests/geometry_slab_test.dm)

module HeliosShmGeometry
no_alloc

import constants as c

# ============================================================================
# 1. Formally Verified Geometry, Non-Overlap & Super-Slab Theorems
# ============================================================================

pub verified total def queue_table_bytes(queue_count: UInt64) -> res: UInt64
  requires queue_count >= 1_u64 && queue_count <= 64_u64
  ensures  res >= queue_count * 512_u64 && res <= 32768_u64 && (res % 4096_u64) == 0_u64

  c.align_up_4096_u64(queue_count * 512_u64)
end

pub verified total def max_inline_packet_for_cap(cmd_cap: UInt64) -> res: UInt64
  requires cmd_cap >= 65536_u64 && cmd_cap <= 4294967296_u64
  ensures  res >= 16384_u64 && res <= 262144_u64 && res <= cmd_cap / 4_u64

  quarter = cmd_cap / 4_u64
  if quarter > 262144_u64
    262144_u64
  else
    quarter
  end
end

pub verified total def regions_non_overlapping?(
  a_off: UInt64,
  a_len: UInt64,
  b_off: UInt64,
  b_len: UInt64
) -> res: Bool
  requires a_off <= UInt64::MAX - a_len
  requires b_off <= UInt64::MAX - b_len
  ensures  res == (a_off + a_len <= b_off || b_off + b_len <= a_off)

  a_off + a_len <= b_off || b_off + b_len <= a_off
end

pub verified total def queue_ring_cmd_offset(
  rings_offset: UInt64,
  queue_id: UInt64,
  cmd_cap: UInt64,
  comp_cap: UInt64
) -> res: UInt64
  requires rings_offset <= 65536_u64
  requires queue_id < 64_u64
  requires cmd_cap == 65536_u64 || cmd_cap == 262144_u64 || cmd_cap == 2097152_u64
  requires comp_cap == 65536_u64 || comp_cap == 262144_u64
  ensures  res >= rings_offset
  ensures  (res % 65536_u64) == (rings_offset % 65536_u64)
  ensures  res + cmd_cap + comp_cap <= rings_offset + 64_u64 * (cmd_cap + comp_cap)

  if cmd_cap == 65536_u64
    if comp_cap == 65536_u64
      rings_offset + queue_id * 131072_u64
    else
      rings_offset + queue_id * 327680_u64
    end
  elsif cmd_cap == 262144_u64
    if comp_cap == 65536_u64
      rings_offset + queue_id * 327680_u64
    else
      rings_offset + queue_id * 524288_u64
    end
  else
    if comp_cap == 65536_u64
      rings_offset + queue_id * 2162688_u64
    else
      rings_offset + queue_id * 2359296_u64
    end
  end
end

pub verified total def queue_ring_comp_offset(
  rings_offset: UInt64,
  queue_id: UInt64,
  cmd_cap: UInt64,
  comp_cap: UInt64
) -> res: UInt64
  requires rings_offset <= 65536_u64
  requires queue_id < 64_u64
  requires cmd_cap == 65536_u64 || cmd_cap == 262144_u64 || cmd_cap == 2097152_u64
  requires comp_cap == 65536_u64 || comp_cap == 262144_u64
  ensures  res == queue_ring_cmd_offset(rings_offset, queue_id, cmd_cap, comp_cap) + cmd_cap
  ensures  res + comp_cap <= rings_offset + 64_u64 * (cmd_cap + comp_cap)

  queue_ring_cmd_offset(rings_offset, queue_id, cmd_cap, comp_cap) + cmd_cap
end

pub verified total def adaptive_max_super_slab_size(coherent_heap_size: UInt64) -> res: UInt64
  ensures coherent_heap_size >= 536870912_u64 ==> res == 134217728_u64
  ensures coherent_heap_size < 536870912_u64 ==> res == 33554432_u64
  ensures res >= 33554432_u64 && res <= 134217728_u64

  if coherent_heap_size >= 536870912_u64
    134217728_u64
  else
    33554432_u64
  end
end

pub verified total def super_slab_count_safe(coherent_heap_size: UInt64, slab_size: UInt64) -> res: UInt64
  requires slab_size == 16777216_u64 || slab_size == 33554432_u64 || slab_size == 67108864_u64 || slab_size == 134217728_u64
  requires coherent_heap_size <= 4294967296_u64
  ensures  res <= 256_u64
  ensures  (slab_size == 16777216_u64 ==> (res * 16777216_u64 <= coherent_heap_size && coherent_heap_size - res * 16777216_u64 < 16777216_u64))
  ensures  (slab_size == 33554432_u64 ==> (res * 33554432_u64 <= coherent_heap_size && coherent_heap_size - res * 33554432_u64 < 33554432_u64))
  ensures  (slab_size == 67108864_u64 ==> (res * 67108864_u64 <= coherent_heap_size && coherent_heap_size - res * 67108864_u64 < 67108864_u64))
  ensures  (slab_size == 134217728_u64 ==> (res * 134217728_u64 <= coherent_heap_size && coherent_heap_size - res * 134217728_u64 < 134217728_u64))

  if slab_size == 16777216_u64
    coherent_heap_size / 16777216_u64
  elsif slab_size == 33554432_u64
    coherent_heap_size / 33554432_u64
  elsif slab_size == 67108864_u64
    coherent_heap_size / 67108864_u64
  else
    coherent_heap_size / 134217728_u64
  end
end

pub verified total def super_slab_byte_offset(
  heap_offset: UInt64,
  slab_size: UInt64,
  idx: UInt64,
  count: UInt64
) -> res: UInt64
  requires heap_offset <= 4294967296_u64
  requires slab_size == 16777216_u64 || slab_size == 33554432_u64 || slab_size == 67108864_u64 || slab_size == 134217728_u64
  requires count <= 256_u64 && idx < count
  ensures  res >= heap_offset
  ensures  (slab_size == 16777216_u64 ==> (res + 16777216_u64 <= heap_offset + count * 16777216_u64 && (res - heap_offset) / 16777216_u64 == idx))
  ensures  (slab_size == 33554432_u64 ==> (res + 33554432_u64 <= heap_offset + count * 33554432_u64 && (res - heap_offset) / 33554432_u64 == idx))
  ensures  (slab_size == 67108864_u64 ==> (res + 67108864_u64 <= heap_offset + count * 67108864_u64 && (res - heap_offset) / 67108864_u64 == idx))
  ensures  (slab_size == 134217728_u64 ==> (res + 134217728_u64 <= heap_offset + count * 134217728_u64 && (res - heap_offset) / 134217728_u64 == idx))

  if slab_size == 16777216_u64
    heap_offset + idx * 16777216_u64
  elsif slab_size == 33554432_u64
    heap_offset + idx * 33554432_u64
  elsif slab_size == 67108864_u64
    heap_offset + idx * 67108864_u64
  else
    heap_offset + idx * 134217728_u64
  end
end

pub verified total def super_slab_pair_disjoint?(
  heap_offset: UInt64,
  slab_size: UInt64,
  i: UInt64,
  j: UInt64,
  count: UInt64
) -> res: Bool
  requires heap_offset <= 4294967296_u64
  requires slab_size == 16777216_u64 || slab_size == 33554432_u64 || slab_size == 67108864_u64 || slab_size == 134217728_u64
  requires count <= 256_u64 && i < count && j < count && i != j
  ensures  res == true

  off_i = super_slab_byte_offset(heap_offset, slab_size, i, count)
  off_j = super_slab_byte_offset(heap_offset, slab_size, j, count)
  regions_non_overlapping?(off_i, slab_size, off_j, slab_size)
end

# ============================================================================
# 2. Layout Config, Per-Queue Geometry & Error Code (`no_alloc`)
# ============================================================================

pub enum GeometryError =
  | InvalidQueueCount
  | InvalidTotalSize
  | InvalidCmdRingCap
  | InvalidCompRingCap
  | InvalidCoherentAlign
  | BulkPerQueueTooSmall
  | Overflow
  | ShmTooSmall

pub struct ShmLayoutConfig
  total_shm_size: UInt64
  queue_count: UInt32
  cmd_ring_capacity: UInt64
  comp_ring_capacity: UInt64
  bulk_per_queue_bytes: UInt64
  coherent_heap_align: UInt32
  host_features: UInt64
  doorbell_mode: UInt32
  spin_budget_ns: UInt64
  session_epoch: UInt64
end

impl ShmLayoutConfig
  pub def default -> ShmLayoutConfig
    feats = c.FEAT_COHERENT_SHM |
            c.FEAT_MULTI_QUEUE |
            c.FEAT_ZERO_COPY_PRESENT |
            c.FEAT_VRAM_PRESSURE |
            c.FEAT_TIMELINE_SLOTS |
            c.FEAT_BULK_ARENA
    ShmLayoutConfig.new(
      total_shm_size: c.SHM_DEFAULT_SIZE,
      queue_count: c.DEFAULT_QUEUE_COUNT,
      cmd_ring_capacity: c.DEFAULT_CMD_RING_CAP,
      comp_ring_capacity: c.DEFAULT_COMP_RING_CAP,
      bulk_per_queue_bytes: c.DEFAULT_BULK_PER_QUEUE,
      coherent_heap_align: c.HUGE_PAGE_SIZE.to_u32,
      host_features: feats,
      doorbell_mode: c.DOORBELL_MODE_SPIN_POLL,
      spin_budget_ns: c.DEFAULT_SPIN_BUDGET_NS,
      session_epoch: 1_u64
    )
  end

  pub def compact_for_testing(queue_count: UInt32) -> ShmLayoutConfig
    feats = c.FEAT_COHERENT_SHM |
            c.FEAT_MULTI_QUEUE |
            c.FEAT_VRAM_PRESSURE |
            c.FEAT_TIMELINE_SLOTS |
            c.FEAT_BULK_ARENA
    ShmLayoutConfig.new(
      total_shm_size: 4194304_u64, # 4 MiB
      queue_count: queue_count,
      cmd_ring_capacity: c.MIN_RING_CAPACITY,
      comp_ring_capacity: c.MIN_RING_CAPACITY,
      bulk_per_queue_bytes: 262144_u64, # 256 KiB
      coherent_heap_align: c.PAGE_SIZE.to_u32,
      host_features: feats,
      doorbell_mode: c.DOORBELL_MODE_SPIN_POLL,
      spin_budget_ns: 10000_u64,
      session_epoch: 1_u64
    )
  end

  pub def with_same_kernel_futex -> ShmLayoutConfig
    self with { doorbell_mode: c.DOORBELL_MODE_FUTEX }
  end
end

pub struct QueueRingGeometry
  queue_id: UInt32
  queue_role: UInt32
  cmd_ring_offset: UInt64
  cmd_ring_capacity: UInt64
  comp_ring_offset: UInt64
  comp_ring_capacity: UInt64
  g2h_arena_offset: UInt64
  g2h_arena_capacity: UInt64
  h2g_arena_offset: UInt64
  h2g_arena_capacity: UInt64
end

impl QueueRingGeometry
  pub def zero -> QueueRingGeometry
    QueueRingGeometry.new(
      queue_id: 0_u32,
      queue_role: 0_u32,
      cmd_ring_offset: 0_u64,
      cmd_ring_capacity: 0_u64,
      comp_ring_offset: 0_u64,
      comp_ring_capacity: 0_u64,
      g2h_arena_offset: 0_u64,
      g2h_arena_capacity: 0_u64,
      h2g_arena_offset: 0_u64,
      h2g_arena_capacity: 0_u64
    )
  end
end

# Host-private cached SHM geometry (100% `no_alloc`, up to MAX_QUEUES = 64 queues).
pub struct ComputedShmGeometry
  total_shm_size: UInt64
  queue_count: UInt32
  status_block_offset: UInt64
  status_block_size: UInt64
  queue_table_offset: UInt64
  queue_table_size: UInt64
  rings_offset: UInt64
  rings_size: UInt64
  bulk_arena_offset: UInt64
  bulk_arena_size: UInt64
  coherent_heap_offset: UInt64
  coherent_heap_size: UInt64
  coherent_heap_align: UInt32
  max_inline_packet_bytes: UInt32
  queues: FixedArray[QueueRingGeometry, 64]
end

def validate_layout_config(cfg: ShmLayoutConfig) -> Result[UInt64, GeometryError]
  if cfg.queue_count == 0_u32 || cfg.queue_count > c.MAX_QUEUES
    return Err(GeometryError::InvalidQueueCount)
  end
  if cfg.total_shm_size == 0_u64 || (cfg.total_shm_size % c.PAGE_SIZE) != 0_u64 || cfg.total_shm_size > c.SHM_MAX_SIZE
    return Err(GeometryError::InvalidTotalSize)
  end
  if !c.valid_ring_capacity?(cfg.cmd_ring_capacity)
    return Err(GeometryError::InvalidCmdRingCap)
  end
  if !c.valid_ring_capacity?(cfg.comp_ring_capacity)
    return Err(GeometryError::InvalidCompRingCap)
  end
  coh_align_raw = cfg.coherent_heap_align.to_u64
  coh_align = if coh_align_raw < c.PAGE_SIZE then c.PAGE_SIZE else coh_align_raw end
  if !c.is_pow2_u64?(coh_align)
    return Err(GeometryError::InvalidCoherentAlign)
  end
  Ok(coh_align)
end

def compute_rings_span(
  queue_table_offset: UInt64,
  queue_table_size: UInt64,
  cfg: ShmLayoutConfig
) -> Result[(UInt64, UInt64, UInt64), GeometryError]
  rings_offset = queue_table_offset + queue_table_size
  q_count_u64 = cfg.queue_count.to_u64
  if cfg.cmd_ring_capacity > UInt64::MAX - cfg.comp_ring_capacity
    return Err(GeometryError::Overflow)
  end
  per_queue_rings = cfg.cmd_ring_capacity + cfg.comp_ring_capacity
  if per_queue_rings > UInt64::MAX / q_count_u64
    return Err(GeometryError::Overflow)
  end
  rings_size = per_queue_rings * q_count_u64
  if rings_offset > UInt64::MAX - rings_size
    return Err(GeometryError::Overflow)
  end
  Ok((rings_offset, rings_size, rings_offset + rings_size))
end

def compute_bulk_arena_span(
  cfg: ShmLayoutConfig,
  rings_end: UInt64
) -> Result[(UInt64, UInt64, UInt64, UInt64, UInt64), GeometryError]
  bulk_enabled = (cfg.host_features & c.FEAT_BULK_ARENA) != 0_u64 && cfg.bulk_per_queue_bytes > 0_u64
  if !bulk_enabled
    return Ok((0_u64, 0_u64, 0_u64, 0_u64, rings_end))
  end
  q_count_u64 = cfg.queue_count.to_u64
  g2h = c.align_down_4096_u64(cfg.bulk_per_queue_bytes / 2_u64)
  h2g = c.align_down_4096_u64(cfg.bulk_per_queue_bytes - g2h)
  if g2h < c.BULK_MIN_SUB_ARENA_SIZE || h2g < c.BULK_MIN_SUB_ARENA_SIZE
    return Err(GeometryError::BulkPerQueueTooSmall)
  end
  per_q_bulk = g2h + h2g
  if per_q_bulk > UInt64::MAX / q_count_u64
    return Err(GeometryError::Overflow)
  end
  total_data = per_q_bulk * q_count_u64
  if total_data > UInt64::MAX - c.BULK_ARENA_HEADER_SIZE
    return Err(GeometryError::Overflow)
  end
  arena_size = c.BULK_ARENA_HEADER_SIZE + total_data
  align = if arena_size >= 4194304_u64 && cfg.total_shm_size >= 16777216_u64
    c.HUGE_PAGE_SIZE
  else
    c.PAGE_SIZE
  end
  if rings_end > UInt64::MAX - align
    return Err(GeometryError::Overflow)
  end
  arena_off = c.align_up_u64(rings_end, align)
  if arena_off > UInt64::MAX - arena_size
    return Err(GeometryError::Overflow)
  end
  Ok((arena_off, arena_size, g2h, h2g, arena_off + arena_size))
end

def compute_coherent_heap_span(
  cfg: ShmLayoutConfig,
  after_bulk: UInt64,
  coh_align: UInt64
) -> (UInt64, UInt64)
  if (cfg.host_features & c.FEAT_COHERENT_SHM) == 0_u64 || after_bulk > UInt64::MAX - coh_align
    return (0_u64, 0_u64)
  end
  off = c.align_up_u64(after_bulk, coh_align)
  if off >= cfg.total_shm_size
    return (0_u64, 0_u64)
  end
  size = c.align_down_u64(cfg.total_shm_size - off, coh_align)
  if size >= coh_align then (off, size) else (0_u64, 0_u64) end
end

def build_queue_ring_geometries(
  cfg: ShmLayoutConfig,
  rings_offset: UInt64,
  bulk_enabled: Bool,
  bulk_arena_offset: UInt64,
  g2h_cap: UInt64,
  h2g_cap: UInt64
) -> FixedArray[QueueRingGeometry, 64]
  queues: FixedArray[QueueRingGeometry, 64] = FixedArray.filled(QueueRingGeometry.zero)
  ring_cursor = rings_offset
  arena_cursor = if bulk_enabled then bulk_arena_offset + c.BULK_ARENA_HEADER_SIZE else 0_u64 end
  for qi in 0...cfg.queue_count.to_i64
    q = qi.to_u32
    cmd_off = ring_cursor
    ring_cursor += cfg.cmd_ring_capacity
    comp_off = ring_cursor
    ring_cursor += cfg.comp_ring_capacity
    g2h_off: UInt64 = 0_u64
    h2g_off: UInt64 = 0_u64
    if bulk_enabled
      g2h_off = arena_cursor
      arena_cursor += g2h_cap
      h2g_off = arena_cursor
      arena_cursor += h2g_cap
    end
    role = if q == 0_u32 then c.QUEUE_ROLE_CONTROL else c.QUEUE_ROLE_GENERAL end
    queues[q.to_size] = QueueRingGeometry.new(
      queue_id: q,
      queue_role: role,
      cmd_ring_offset: cmd_off,
      cmd_ring_capacity: cfg.cmd_ring_capacity,
      comp_ring_offset: comp_off,
      comp_ring_capacity: cfg.comp_ring_capacity,
      g2h_arena_offset: g2h_off,
      g2h_arena_capacity: g2h_cap,
      h2g_arena_offset: h2g_off,
      h2g_arena_capacity: h2g_cap
    )
  end
  queues
end

impl ComputedShmGeometry
  pub def compute(cfg: ShmLayoutConfig) -> Result[ComputedShmGeometry, GeometryError]
    coh_align = try validate_layout_config(cfg)

    status_block_offset = 0x1000_u64
    status_block_size = 0x1000_u64
    queue_table_offset = 0x2000_u64
    queue_table_size = queue_table_bytes(cfg.queue_count.to_u64)

    (rings_offset, rings_size, rings_end) = try compute_rings_span(queue_table_offset, queue_table_size, cfg)
    (bulk_arena_offset, bulk_arena_size, g2h_cap, h2g_cap, after_bulk) = try compute_bulk_arena_span(cfg, rings_end)
    if after_bulk > cfg.total_shm_size
      return Err(GeometryError::ShmTooSmall)
    end

    (coherent_heap_offset, coherent_heap_size) = compute_coherent_heap_span(cfg, after_bulk, coh_align)
    max_inline = max_inline_packet_for_cap(cfg.cmd_ring_capacity).to_u32
    bulk_enabled = bulk_arena_size > 0_u64
    queues = build_queue_ring_geometries(cfg, rings_offset, bulk_enabled, bulk_arena_offset, g2h_cap, h2g_cap)

    Ok(ComputedShmGeometry.new(
      total_shm_size: cfg.total_shm_size,
      queue_count: cfg.queue_count,
      status_block_offset: status_block_offset,
      status_block_size: status_block_size,
      queue_table_offset: queue_table_offset,
      queue_table_size: queue_table_size,
      rings_offset: rings_offset,
      rings_size: rings_size,
      bulk_arena_offset: bulk_arena_offset,
      bulk_arena_size: bulk_arena_size,
      coherent_heap_offset: coherent_heap_offset,
      coherent_heap_size: coherent_heap_size,
      coherent_heap_align: coh_align.to_u32,
      max_inline_packet_bytes: max_inline,
      queues: queues
    ))
  end

  pub def queue_at(idx: UInt32) -> Option[QueueRingGeometry]
    return None if idx >= @queue_count
    Some(@queues[idx.to_size])
  end
end

# ============================================================================
# 3. Canonical COHERENT_SHM Super-Slab Geometry Calculation
# ============================================================================

pub struct SuperSlabGeometry
  slab_size: UInt64
  slab_count: UInt32
end

impl SuperSlabGeometry
  pub def empty -> SuperSlabGeometry
    SuperSlabGeometry.new(slab_size: 0_u64, slab_count: 0_u32)
  end

  pub def eq?(other: SuperSlabGeometry) -> Bool
    @slab_size == other.slab_size && @slab_count == other.slab_count
  end
end

pub def compute_super_slab_geometry_aligned(
  coherent_heap_size: UInt64,
  min_host_align: UInt64
) -> SuperSlabGeometry
  max_slab = adaptive_max_super_slab_size(coherent_heap_size)
  min_a = if min_host_align == 0_u64 then 1_u64 else min_host_align end
  p2_align = c.next_pow2_u64(min_a)
  return SuperSlabGeometry.empty if p2_align == 0_u64
  align = if p2_align < c.HUGE_PAGE_SIZE then c.HUGE_PAGE_SIZE else p2_align end
  if coherent_heap_size < c.COHERENT_MIN_SUPER_SLAB_SIZE || align > max_slab
    return SuperSlabGeometry.empty
  end

  largest_pow2 = c.floor_pow2_u64(coherent_heap_size)
  slab_size = if largest_pow2 < c.COHERENT_MIN_SUPER_SLAB_SIZE
    c.COHERENT_MIN_SUPER_SLAB_SIZE
  elsif largest_pow2 > max_slab
    max_slab
  else
    largest_pow2
  end
  if slab_size < align
    slab_size = align
  end
  if slab_size > coherent_heap_size
    return SuperSlabGeometry.empty
  end
  count = (coherent_heap_size / slab_size).to_u32
  if count == 0_u32
    SuperSlabGeometry.empty
  else
    SuperSlabGeometry.new(slab_size: slab_size, slab_count: count)
  end
end

pub def compute_super_slab_geometry(coherent_heap_size: UInt64) -> SuperSlabGeometry
  compute_super_slab_geometry_aligned(coherent_heap_size, c.PAGE_SIZE)
end

# ============================================================================
# 4. Formally Verified COHERENT_SHM Super-Slab Lease Allocator (`SuperSlabLeasePool`)
#    Proves lease conservation, capacity bounds, non-overlap, and zero double-free.
# ============================================================================

pub struct SuperSlabLeasePool
  used: FixedArray[Bool, 64]
  capacity: Size
  free_count: Size
  leased_count: Size
  slab_size: UInt64
  heap_offset: UInt64

  invariant @capacity >= 1_u64 && @capacity <= 64_u64
  invariant @free_count <= @capacity
  invariant @leased_count <= @capacity
  invariant @free_count + @leased_count == @capacity
  invariant @slab_size == 16777216_u64 || @slab_size == 33554432_u64 || @slab_size == 67108864_u64 || @slab_size == 134217728_u64
  invariant @heap_offset <= 4294967296_u64
end

impl SuperSlabLeasePool
  pub verified total def create(heap_offset: UInt64, slab_size: UInt64, slab_count: Size) -> res: SuperSlabLeasePool
    requires heap_offset <= 4294967296_u64
    requires slab_size == 16777216_u64 || slab_size == 33554432_u64 || slab_size == 67108864_u64 || slab_size == 134217728_u64
    requires slab_count >= 1_u64 && slab_count <= 64_u64
    ensures  res.capacity == slab_count
    ensures  res.free_count == slab_count
    ensures  res.leased_count == 0_u64

    SuperSlabLeasePool.new(
      used: FixedArray.filled(false),
      capacity: slab_count,
      free_count: slab_count,
      leased_count: 0_u64,
      slab_size: slab_size,
      heap_offset: heap_offset
    )
  end

  pub verified total def total_pool_bytes -> res: UInt64
    ensures @slab_size == 16777216_u64 ==> res == @capacity * 16777216_u64
    ensures @slab_size == 33554432_u64 ==> res == @capacity * 33554432_u64
    ensures @slab_size == 67108864_u64 ==> res == @capacity * 67108864_u64
    ensures @slab_size == 134217728_u64 ==> res == @capacity * 134217728_u64

    if @slab_size == 16777216_u64
      @capacity * 16777216_u64
    elsif @slab_size == 33554432_u64
      @capacity * 33554432_u64
    elsif @slab_size == 67108864_u64
      @capacity * 67108864_u64
    else
      @capacity * 134217728_u64
    end
  end

  pub verified total def leased_bytes -> res: UInt64
    ensures res <= total_pool_bytes
    ensures @slab_size == 16777216_u64 ==> res == @leased_count * 16777216_u64
    ensures @slab_size == 33554432_u64 ==> res == @leased_count * 33554432_u64
    ensures @slab_size == 67108864_u64 ==> res == @leased_count * 67108864_u64
    ensures @slab_size == 134217728_u64 ==> res == @leased_count * 134217728_u64

    if @slab_size == 16777216_u64
      @leased_count * 16777216_u64
    elsif @slab_size == 33554432_u64
      @leased_count * 33554432_u64
    elsif @slab_size == 67108864_u64
      @leased_count * 67108864_u64
    else
      @leased_count * 134217728_u64
    end
  end

  pub verified total def free_bytes -> res: UInt64
    ensures res + leased_bytes == total_pool_bytes

    if @slab_size == 16777216_u64
      @free_count * 16777216_u64
    elsif @slab_size == 33554432_u64
      @free_count * 33554432_u64
    elsif @slab_size == 67108864_u64
      @free_count * 67108864_u64
    else
      @free_count * 134217728_u64
    end
  end

  pub verified total def slab_offset_for(idx: Size) -> res: UInt64
    requires idx < @capacity
    ensures  res >= @heap_offset
    ensures  res + @slab_size <= @heap_offset + total_pool_bytes

    super_slab_byte_offset(@heap_offset, @slab_size, idx, @capacity)
  end

  pub verified total def acquire! -> res: Size?
    ensures match res
      when Some(idx) then idx < @capacity && @used[idx] && @free_count == old(@free_count) - 1_u64 && @leased_count == old(@leased_count) + 1_u64
      when None      then @free_count == old(@free_count) && @leased_count == old(@leased_count)
    end

    return nil if @free_count == 0_u64
    i: Size = 0_u64
    while i < @capacity
      invariant i <= @capacity
      invariant forall k in 0_u64...i: @used[k]
      decreases @capacity - i

      if !@used[i]
        @used[i] = true
        @free_count -= 1_u64
        @leased_count += 1_u64
        return Some(i)
      end
      i += 1_u64
    end
    nil
  end

  pub verified total def release!(idx: Size) -> res: Bool
    ensures !res ==> (@free_count == old(@free_count) && @leased_count == old(@leased_count))
    ensures res ==> (idx < @capacity && !@used[idx] && @free_count == old(@free_count) + 1_u64 && @leased_count == old(@leased_count) - 1_u64)

    return false if idx >= @capacity
    return false if !@used[idx]
    return false if @leased_count == 0_u64
    @used[idx] = false
    @free_count += 1_u64
    @leased_count -= 1_u64
    true
  end

  pub verified total def leased?(idx: Size) -> res: Bool
    ensures idx >= @capacity ==> !res
    ensures idx < @capacity ==> res == @used[idx]

    return false if idx >= @capacity
    @used[idx]
  end
end
