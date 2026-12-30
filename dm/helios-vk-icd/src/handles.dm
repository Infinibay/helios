# Helios Vulkan ICD — Generational Handle Tables & Submit Order Tracking
# Owns:    DeviceSlotAllocator, DeviceHandleTable, SubmitOrderTracker, fence epochs
# Flow:    VkLiveSession & cdylib_vk -> handles -> helios_proto.handle
# Failure: rejects stale generations or out-of-range slots cleanly
# Debug:   HELIOS_DEBUG=gpu (verified by tests/handles_cmd_test.dm)

module HeliosVkIcdHandles

import helios_proto.handle as ph
import helios_shm.constants as shm_c
import shadow_core as sc

# Upper bound of guest-allocated sync slots (host swapchains allocate from `384..480`).
pub const GUEST_SYNC_SLOT_LIMIT: UInt16 = 384_u16
pub const INVALID_SYNC_SLOT: UInt16 = 0xFFFF_u16

# ============================================================================
# 1. Formally Verified Fence Epoch & Sync-Slot Bounds Kernels
# ============================================================================

# H3 fix: initializes a fence's expected epoch strictly above the current SHM slot value
# (saturating at UInt64::MAX), eliminating ABA races when a sync slot is recycled.
pub verified total def fence_next_expected_epoch(current_slot_val: UInt64) -> res: UInt64
  ensures res >= current_slot_val
  ensures current_slot_val < UInt64::MAX ==> res == current_slot_val + 1_u64
  ensures current_slot_val == UInt64::MAX ==> res == UInt64::MAX

  if current_slot_val == UInt64::MAX
    UInt64::MAX
  else
    current_slot_val + 1_u64
  end
end

pub verified total def sync_slot_in_range?(slot: UInt64, start: UInt64, stop: UInt64) -> res: Bool
  requires start <= stop && stop <= 384_u64
  ensures  res == (slot >= start && slot < stop)
  slot >= start && slot < stop
end

# Proves exact count of valid sync slots in `[start, stop)` within `0..384` via verified loop.
pub verified total def count_valid_sync_slots(start: UInt64, stop: UInt64) -> res: UInt64
  requires start <= stop && stop <= 384_u64
  ensures  res == stop - start

  cnt: UInt64 = 0_u64
  i = start
  while i < stop
    invariant i >= start && i <= stop && stop <= 384_u64
    invariant cnt == i - start
    decreases stop - i

    if sync_slot_in_range?(i, start, stop)
      cnt += 1_u64
    end
    i += 1_u64
  end
  cnt
end

# ============================================================================
# 2. Device Slot Allocator (C1 Fix: Strictly 1..=255, Slot 0 Reserved Invalid)
# ============================================================================

pub struct DeviceSlotAllocator
  next_cursor: UInt8
  # 256-bit occupancy bitmap: bit 0 is always 1 (reserved invalid).
  bitmap: FixedArray[UInt64, 4]
  active_count: UInt64
end

impl DeviceSlotAllocator
  pub def create -> DeviceSlotAllocator
    bm: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
    bm[0] = 1_u64 # bit 0 reserved
    DeviceSlotAllocator.new(next_cursor: 1_u8, bitmap: bm, active_count: 0_u64)
  end

  pub def active_count -> UInt64 = @active_count

  pub def try_alloc! -> Option[UInt8]
    start: UInt64 = if @next_cursor == 0_u8 then 1_u64 else @next_cursor.to_u64 end
    off: UInt64 = 0_u64
    while off < 255_u64
      cand = (((start - 1_u64) + off) % 255_u64) + 1_u64
      word = cand / 64_u64
      bit = 1_u64 << (cand % 64_u64)
      if (@bitmap[word] & bit) == 0_u64
        @bitmap[word] = @bitmap[word] | bit
        @active_count += 1_u64
        nxt = if cand == 255_u64 then 1_u64 else cand + 1_u64 end
        @next_cursor = nxt.to_u8
        return Some(cand.to_u8)
      end
      off += 1_u64
    end
    None
  end

  pub def free!(slot: UInt8)
    return if !sc.device_slot_valid?(slot.to_u64)
    s = slot.to_u64
    word = s / 64_u64
    bit = 1_u64 << (s % 64_u64)
    if (@bitmap[word] & bit) != 0_u64
      @bitmap[word] = @bitmap[word] & (bit ^ 0xFFFFFFFFFFFFFFFF_u64)
      if @active_count > 0_u64
        @active_count -= 1_u64
      end
    end
  end
end

# ============================================================================
# 3. Causal Origin Stamp, Metadata Structs & Quarantined TypeAllocator
# ============================================================================

pub struct OriginStamp
  origin_queue: UInt16
  origin_seq: UInt64
end

impl OriginStamp
  pub def zero -> OriginStamp
    OriginStamp.new(origin_queue: 0_u16, origin_seq: 0_u64)
  end

  pub def eq?(other: OriginStamp) -> Bool
    @origin_queue == other.origin_queue && @origin_seq == other.origin_seq
  end
end

pub struct FenceState
  sync_slot: UInt16
  expected_epoch: UInt64
  signaled_at_create: Bool
  origin: OriginStamp
end

impl FenceState
  pub def create(
    sync_slot: UInt16,
    current_slot_val: UInt64,
    signaled_at_create: Bool,
    origin: OriginStamp
  ) -> FenceState
    FenceState.new(
      sync_slot: sync_slot,
      expected_epoch: fence_next_expected_epoch(current_slot_val),
      signaled_at_create: signaled_at_create,
      origin: origin
    )
  end
end

pub struct BufferMeta
  handle_raw: UInt64
  size: UInt64
  usage: UInt32
  flags: UInt32
  bound_memory_raw: UInt64
  bound_offset: UInt64
  has_device_address: Bool
  cached_device_address: UInt64
  origin: OriginStamp
end

pub struct BufferViewMeta
  handle_raw: UInt64
  buffer_raw: UInt64
  offset: UInt64
  range: UInt64
end

pub struct QuarantinedSlot
  queue_id: UInt16
  slot_index: UInt32
  destroy_seq: UInt64
end

# Per-type generational slab allocator with per-queue quarantine drained by `consumed_cmd_seq`.
pub struct TypeAllocator
  ty: ph.HandleType
  device_slot: UInt8
  max_slots: UInt64
  next_fresh: UInt32
  generations: Array[UInt16]
  free_list: Array[UInt32]
  quarantine: Array[QuarantinedSlot]
end

impl TypeAllocator
  pub def create(ty: ph.HandleType, device_slot: UInt8, max_slots: UInt64) -> TypeAllocator
    TypeAllocator.new(
      ty: ty,
      device_slot: device_slot,
      max_slots: max_slots,
      next_fresh: 0_u32,
      generations: Array[UInt16].new,
      free_list: Array[UInt32].new,
      quarantine: Array[QuarantinedSlot].new
    )
  end

  pub def quarantined_len -> Size = @quarantine.size

  # Drains quarantined slots whose owning queue has consumed up to `destroy_seq`.
  # `consumed_per_queue` maps `queue_id -> consumed_cmd_seq` (entries beyond len default to 0).
  pub def drain_quarantine!(consumed_per_queue: Array[UInt64])
    i = 0
    while i < @quarantine.size.to_i64
      entry = @quarantine[i]
      consumed: UInt64 = if entry.queue_id.to_size < consumed_per_queue.size
        consumed_per_queue[entry.queue_id.to_size]
      else
        0_u64
      end
      if consumed >= entry.destroy_seq
        @free_list.push!(entry.slot_index)
        last = @quarantine.size.to_i64 - 1
        if i != last
          @quarantine[i] = @quarantine[last]
        end
        _ = @quarantine.pop!
      else
        i += 1
      end
    end
  end

  pub def alloc!(consumed_per_queue: Array[UInt64]) -> Option[ph.HeliosHandle]
    drain_quarantine!(consumed_per_queue)
    if !@free_list.empty?
      slot = @free_list.pop!
      gen = @generations[slot.to_size]
      return ph.HeliosHandle.pack(@ty, @device_slot, gen, slot)
    end
    idx = @next_fresh.to_u64
    return None if idx >= @max_slots
    @next_fresh += 1_u32
    @generations.push!(1_u16)
    ph.HeliosHandle.pack(@ty, @device_slot, 1_u16, idx.to_u32)
  end

  pub def free_quarantined!(handle: ph.HeliosHandle, origin_queue: UInt16, destroy_seq: UInt64) -> Bool
    vh = match handle.validate(@ty, @device_slot)
      when Some(v) then v
      when None    then return false
    end
    s_idx = vh.slot_index.to_size
    return false if s_idx >= @generations.size
    return false if @generations[s_idx] != vh.generation
    @generations[s_idx] = ph.next_generation(vh.generation)
    @quarantine.push!(QuarantinedSlot.new(
      queue_id: origin_queue,
      slot_index: vh.slot_index,
      destroy_seq: destroy_seq
    ))
    true
  end
end

# ============================================================================
# 4. Quarantined SharedSyncSlotPool (`0..384`)
# ============================================================================

pub struct QuarantinedSyncSlot
  queue_id: UInt16
  slot: UInt16
  destroy_seq: UInt64
end

pub struct SharedSyncSlotPool
  sync_slot_start: UInt16
  sync_slot_end: UInt16
  free_slots: Array[UInt16]
  quarantined: Array[QuarantinedSyncSlot]
end

impl SharedSyncSlotPool
  pub def create(sync_start: UInt16, sync_end: UInt16) -> SharedSyncSlotPool
    max_lim_u64 = if GUEST_SYNC_SLOT_LIMIT.to_u64 < shm_c.SYNC_SLOT_COUNT
      GUEST_SYNC_SLOT_LIMIT.to_u64
    else
      shm_c.SYNC_SLOT_COUNT
    end
    max_lim = max_lim_u64.to_u16
    cs = if sync_start < max_lim then sync_start else max_lim end
    ce_raw = if sync_end < max_lim then sync_end else max_lim end
    ce = if ce_raw < cs then cs else ce_raw end
    fs = Array[UInt16].with_capacity((ce - cs).to_u64)
    s = ce
    while s > cs
      s -= 1_u16
      fs.push!(s)
    end
    SharedSyncSlotPool.new(
      sync_slot_start: cs,
      sync_slot_end: ce,
      free_slots: take fs,
      quarantined: Array[QuarantinedSyncSlot].new
    )
  end

  def free_contains?(slot: UInt16) -> Bool
    n = @free_slots.size.to_i64
    i = 0
    while i < n
      return true if @free_slots[i] == slot
      i += 1
    end
    false
  end

  pub def drain_quarantine!(consumed_per_queue: Array[UInt64])
    i = 0
    while i < @quarantined.size.to_i64
      entry = @quarantined[i]
      consumed: UInt64 = if entry.queue_id.to_size < consumed_per_queue.size
        consumed_per_queue[entry.queue_id.to_size]
      else
        0_u64
      end
      if consumed >= entry.destroy_seq
        if sync_slot_in_range?(entry.slot.to_u64, @sync_slot_start.to_u64, @sync_slot_end.to_u64) &&
           !free_contains?(entry.slot)
          @free_slots.push!(entry.slot)
        end
        last = @quarantined.size.to_i64 - 1
        if i != last
          @quarantined[i] = @quarantined[last]
        end
        _ = @quarantined.pop!
      else
        i += 1
      end
    end
  end

  pub def alloc! -> UInt16
    return INVALID_SYNC_SLOT if @free_slots.empty?
    @free_slots.pop!
  end

  pub def alloc_with_consumed!(consumed_per_queue: Array[UInt64]) -> UInt16
    drain_quarantine!(consumed_per_queue)
    alloc!
  end

  pub def free_quarantined!(slot: UInt16, destroy_queue: UInt16, destroy_seq: UInt64)
    if sync_slot_in_range?(slot.to_u64, @sync_slot_start.to_u64, @sync_slot_end.to_u64)
      @quarantined.push!(QuarantinedSyncSlot.new(
        queue_id: destroy_queue,
        slot: slot,
        destroy_seq: destroy_seq
      ))
    end
  end

  pub def free_immediate!(slot: UInt16)
    if sync_slot_in_range?(slot.to_u64, @sync_slot_start.to_u64, @sync_slot_end.to_u64) &&
       !free_contains?(slot)
      @free_slots.push!(slot)
    end
  end
end

# ============================================================================
# 5. DeviceHandleTable (Unified Device-Scoped Handle, Sync-Slot & Buffer Registry)
# ============================================================================

pub struct HandleOriginEntry
  handle_raw: UInt64
  stamp: OriginStamp
end

pub struct PoolDescriptorSets
  pool_raw: UInt64
  sets: Array[ph.HeliosHandle]
end

pub struct DeviceHandleTable
  device_slot: UInt8
  mem_alloc: TypeAllocator
  buf_alloc: TypeAllocator
  buf_view_alloc: TypeAllocator
  img_alloc: TypeAllocator
  fence_alloc: TypeAllocator
  sem_alloc: TypeAllocator
  ds_pool_alloc: TypeAllocator
  ds_alloc: TypeAllocator
  cmd_pool_alloc: TypeAllocator
  cmd_buf_alloc: TypeAllocator
  sync_slots: SharedSyncSlotPool
  buffers: Array[BufferMeta]
  buffer_views: Array[BufferViewMeta]
  origins: Array[HandleOriginEntry]
  pool_sets: Array[PoolDescriptorSets]
end

impl DeviceHandleTable
  pub def create(device_slot: UInt8) -> DeviceHandleTable
    DeviceHandleTable.create_with_sync_slot_range(device_slot, 0_u16, GUEST_SYNC_SLOT_LIMIT)
  end

  pub def create_with_sync_slot_range(
    device_slot: UInt8,
    sync_start: UInt16,
    sync_end: UInt16
  ) -> DeviceHandleTable
    DeviceHandleTable.new(
      device_slot: device_slot,
      mem_alloc: TypeAllocator.create(ph.HandleType::DeviceMemory, device_slot, ph.MAX_DEVICE_MEMORY),
      buf_alloc: TypeAllocator.create(ph.HandleType::Buffer, device_slot, ph.MAX_BUFFERS),
      buf_view_alloc: TypeAllocator.create(ph.HandleType::BufferView, device_slot, ph.MAX_BUFFER_VIEWS),
      img_alloc: TypeAllocator.create(ph.HandleType::Image, device_slot, ph.MAX_IMAGES),
      fence_alloc: TypeAllocator.create(ph.HandleType::Fence, device_slot, ph.MAX_FENCES),
      sem_alloc: TypeAllocator.create(ph.HandleType::Semaphore, device_slot, ph.MAX_SEMAPHORES),
      ds_pool_alloc: TypeAllocator.create(ph.HandleType::DescriptorPool, device_slot, ph.MAX_DESCRIPTOR_POOLS),
      ds_alloc: TypeAllocator.create(ph.HandleType::DescriptorSet, device_slot, ph.MAX_DESCRIPTOR_SETS),
      cmd_pool_alloc: TypeAllocator.create(ph.HandleType::CommandPool, device_slot, ph.MAX_COMMAND_POOLS),
      cmd_buf_alloc: TypeAllocator.create(ph.HandleType::CommandBuffer, device_slot, ph.MAX_COMMAND_BUFFERS),
      sync_slots: SharedSyncSlotPool.create(sync_start, sync_end),
      buffers: Array[BufferMeta].new,
      buffer_views: Array[BufferViewMeta].new,
      origins: Array[HandleOriginEntry].new,
      pool_sets: Array[PoolDescriptorSets].new
    )
  end

  pub def device_slot -> UInt8 = @device_slot

  pub def alloc!(ty: ph.HandleType, consumed_per_queue: Array[UInt64]) -> Option[ph.HeliosHandle]
    match ty
      when ph.HandleType::DeviceMemory   then @mem_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::Buffer         then @buf_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::BufferView     then @buf_view_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::Image          then @img_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::Fence          then @fence_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::Semaphore      then @sem_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::DescriptorPool then @ds_pool_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::DescriptorSet  then @ds_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::CommandPool    then @cmd_pool_alloc.alloc!(consumed_per_queue)
      when ph.HandleType::CommandBuffer  then @cmd_buf_alloc.alloc!(consumed_per_queue)
      when _                             then None
    end
  end

  pub def free_quarantined!(
    ty: ph.HandleType,
    handle: ph.HeliosHandle,
    origin_queue: UInt16,
    destroy_seq: UInt64
  ) -> Bool
    remove_origin!(handle.raw)
    match ty
      when ph.HandleType::DeviceMemory   then @mem_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::Buffer         then @buf_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::BufferView     then @buf_view_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::Image          then @img_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::Fence          then @fence_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::Semaphore      then @sem_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::DescriptorPool then @ds_pool_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::DescriptorSet  then @ds_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::CommandPool    then @cmd_pool_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when ph.HandleType::CommandBuffer  then @cmd_buf_alloc.free_quarantined!(handle, origin_queue, destroy_seq)
      when _                             then false
    end
  end

  pub def quarantined_count(ty: ph.HandleType) -> Size
    match ty
      when ph.HandleType::DeviceMemory   then @mem_alloc.quarantined_len
      when ph.HandleType::Buffer         then @buf_alloc.quarantined_len
      when ph.HandleType::BufferView     then @buf_view_alloc.quarantined_len
      when ph.HandleType::Image          then @img_alloc.quarantined_len
      when ph.HandleType::Fence          then @fence_alloc.quarantined_len
      when ph.HandleType::Semaphore      then @sem_alloc.quarantined_len
      when ph.HandleType::DescriptorPool then @ds_pool_alloc.quarantined_len
      when ph.HandleType::DescriptorSet  then @ds_alloc.quarantined_len
      when ph.HandleType::CommandPool    then @cmd_pool_alloc.quarantined_len
      when ph.HandleType::CommandBuffer  then @cmd_buf_alloc.quarantined_len
      when _                             then 0_u64
    end
  end

  pub def alloc_sync_slot! -> UInt16
    @sync_slots.alloc!
  end

  pub def alloc_sync_slot_with_consumed!(consumed_per_queue: Array[UInt64]) -> UInt16
    @sync_slots.alloc_with_consumed!(consumed_per_queue)
  end

  pub def free_sync_slot_quarantined!(slot: UInt16, destroy_queue: UInt16, destroy_seq: UInt64)
    @sync_slots.free_quarantined!(slot, destroy_queue, destroy_seq)
  end

  pub def free_sync_slot!(slot: UInt16)
    @sync_slots.free_immediate!(slot)
  end

  def remove_origin!(raw: UInt64)
    n = @origins.size.to_i64
    i = 0
    while i < n
      if @origins[i].handle_raw == raw
        last = n - 1
        if i != last
          @origins[i] = @origins[last]
        end
        _ = @origins.pop!
        return
      end
      i += 1
    end
  end

  pub def stamp_origin!(handle: ph.HeliosHandle, queue_id: UInt16, seq_id: UInt64)
    return if handle.null?
    st = OriginStamp.new(origin_queue: queue_id, origin_seq: seq_id)
    n = @origins.size.to_i64
    i = 0
    while i < n
      if @origins[i].handle_raw == handle.raw
        @origins[i].stamp = st
        return
      end
      i += 1
    end
    @origins.push!(HandleOriginEntry.new(handle_raw: handle.raw, stamp: st))
  end

  pub def origin_of(handle: ph.HeliosHandle) -> Option[OriginStamp]
    n = @origins.size.to_i64
    i = 0
    while i < n
      return Some(@origins[i].stamp) if @origins[i].handle_raw == handle.raw
      i += 1
    end
    None
  end

  pub def register_buffer!(meta: BufferMeta)
    n = @buffers.size.to_i64
    i = 0
    while i < n
      if @buffers[i].handle_raw == meta.handle_raw
        @buffers[i] = meta
        return
      end
      i += 1
    end
    @buffers.push!(meta)
  end

  pub def bind_buffer_memory!(buffer_raw: UInt64, memory_raw: UInt64, offset: UInt64) -> Bool
    n = @buffers.size.to_i64
    i = 0
    while i < n
      if @buffers[i].handle_raw == buffer_raw
        @buffers[i].bound_memory_raw = memory_raw
        @buffers[i].bound_offset = offset
        return true
      end
      i += 1
    end
    false
  end

  pub def get_buffer(buffer_raw: UInt64) -> Option[BufferMeta]
    n = @buffers.size.to_i64
    i = 0
    while i < n
      return Some(@buffers[i]) if @buffers[i].handle_raw == buffer_raw
      i += 1
    end
    None
  end

  pub def register_buffer_view!(bv: BufferViewMeta)
    n = @buffer_views.size.to_i64
    i = 0
    while i < n
      if @buffer_views[i].handle_raw == bv.handle_raw
        @buffer_views[i] = bv
        return
      end
      i += 1
    end
    @buffer_views.push!(bv)
  end

  pub def get_buffer_view(bv_raw: UInt64) -> Option[BufferViewMeta]
    n = @buffer_views.size.to_i64
    i = 0
    while i < n
      return Some(@buffer_views[i]) if @buffer_views[i].handle_raw == bv_raw
      i += 1
    end
    None
  end

  pub def track_pool_descriptor_set!(pool_handle: ph.HeliosHandle, ds: ph.HeliosHandle)
    n = @pool_sets.size.to_i64
    i = 0
    while i < n
      if @pool_sets[i].pool_raw == pool_handle.raw
        @pool_sets[i].sets.push!(ds)
        return
      end
      i += 1
    end
    arr = Array[ph.HeliosHandle].new
    arr.push!(ds)
    @pool_sets.push!(PoolDescriptorSets.new(pool_raw: pool_handle.raw, sets: take arr))
  end

  # Quarantine-frees all descriptor sets owned by `pool_handle` without leaking.
  pub def release_pool_descriptor_sets!(
    pool_handle: ph.HeliosHandle,
    origin_queue: UInt16,
    destroy_seq: UInt64
  ) -> Size
    n = @pool_sets.size.to_i64
    idx = -1
    i = 0
    while i < n
      if @pool_sets[i].pool_raw == pool_handle.raw
        idx = i
        break
      end
      i += 1
    end
    return 0_u64 if idx < 0

    cnt = @pool_sets[idx].sets.size
    j: Size = 0_u64
    while j < cnt
      _ = free_quarantined!(ph.HandleType::DescriptorSet, @pool_sets[idx].sets[j], origin_queue, destroy_seq)
      j += 1_u64
    end
    last = n - 1
    if idx != last
      @pool_sets[idx] = @pool_sets[last]
    end
    _ = @pool_sets.pop!
    cnt
  end
end
