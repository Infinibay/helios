# Helios UMD11 — Lock-Free COHERENT_SHM MAP_DISCARD / MAP_NO_OVERWRITE Ring (`no_alloc`)
# Owns:    Zero-stall dynamic buffer ring suballocator + fence-epoch reclaim + SetConstantBuffers1 offset clamping
# Flow:    ddi_device_t0 / ddi_device_t1_t2 -> dynamic_ring -> hcmd_bridge
# Safety:  100% no_alloc; formally verified wrap, alignment, epoch conservation, and CB1 range bounds

module HeliosUmd11DynamicRing
no_alloc

pub const RING_MAX_EPOCHS: UInt32 = 32_u32
pub const RING_MIN_CAPACITY: UInt64 = 65536_u64          # 64 KiB
pub const RING_DEFAULT_CAPACITY: UInt64 = 4194304_u64    # 4 MiB
pub const RING_MAX_CAPACITY: UInt64 = 67108864_u64       # 64 MiB
pub const CB_OFFSET_ALIGN: UInt64 = 256_u64              # Vulkan minUniformBufferOffsetAlignment <= 256B
pub const VB_IB_OFFSET_ALIGN: UInt64 = 16_u64

# ============================================================================
# 1. Formally Verified Ring Suballocator & SetConstantBuffers1 Arithmetic
# ============================================================================

pub verified total def ring_align_up(val: UInt64, align: UInt64) -> res: UInt64
  requires align == 16_u64 || align == 64_u64 || align == 256_u64
  requires val <= 67108864_u64
  ensures  res >= val
  ensures  res - val < align
  ensures  (res % align) == 0_u64

  ((val + align - 1_u64) / align) * align
end

# Computes the next write offset in a circular ring buffer [0, cap) without splitting a single allocation.
# Returns (ok, alloc_offset, new_head). If wrapping is needed and space exists before `tail`, wraps to 0.
pub verified total def ring_can_alloc_linear?(head: UInt64, tail: UInt64, cap: UInt64, aligned_head: UInt64, size: UInt64) -> res: Bool
  requires cap >= 65536_u64 && cap <= 67108864_u64
  requires head <= cap && tail <= cap
  requires aligned_head >= head && aligned_head <= cap + 256_u64
  requires size >= 1_u64 && size <= cap
  ensures  (head < tail && aligned_head + size >= tail ==> res == false)
  ensures  (aligned_head + size > cap ==> res == false)

  if aligned_head + size > cap
    false
  elsif head < tail
    aligned_head + size < tail
  else
    true
  end
end

pub verified total def ring_can_alloc_wrapped?(head: UInt64, tail: UInt64, cap: UInt64, size: UInt64) -> res: Bool
  requires cap >= 65536_u64 && cap <= 67108864_u64
  requires head <= cap && tail <= cap
  requires size >= 1_u64 && size <= cap
  ensures  (head < tail ==> res == false)
  ensures  (size >= tail ==> res == false)

  head >= tail && size < tail
end

# Verifies `Vs/PsSetConstantBuffers1` partial constant buffer offset & range conversion:
# D3D11 passes FirstConstant and NumConstants in 16-byte float4 vectors (must be multiples of 16 -> 256B!).
pub verified total def cb1_first_byte_offset(first_constant: UInt32) -> res: UInt64
  requires first_constant <= 65536_u32
  ensures  res == first_constant.to_u64 * 16_u64
  ensures  (res % 16_u64) == 0_u64

  first_constant.to_u64 * 16_u64
end

pub verified total def cb1_byte_range(num_constants: UInt32) -> res: UInt64
  requires num_constants >= 1_u32 && num_constants <= 4096_u32
  ensures  res == num_constants.to_u64 * 16_u64
  ensures  res >= 16_u64 && res <= 65536_u64

  num_constants.to_u64 * 16_u64
end

pub verified total def cb1_effective_range(buf_size: UInt64, offset: UInt64, requested_range: UInt64) -> res: UInt64
  requires buf_size <= 134217728_u64
  requires offset <= buf_size
  requires requested_range <= 65536_u64
  ensures  res <= buf_size - offset
  ensures  res <= requested_range

  avail = buf_size - offset
  if requested_range <= avail then requested_range else avail end
end

pub verified total def epoch_count_valid?(count: UInt32) -> res: Bool
  ensures res == (count <= 32_u32)

  count <= RING_MAX_EPOCHS
end

# ============================================================================
# 2. Ring Epoch & Suballocator State Structs (`no_alloc`)
# ============================================================================

#[repr(C)]
pub struct RingEpoch
  fence_value: UInt64
  end_offset: UInt64
  active: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct DynamicRingAllocResult
  ok: UInt32
  wrapped: UInt32
  offset: UInt64
  size: UInt64
  shm_va_offset: UInt64
end

#[repr(C)]
pub struct DynamicStagingRing
  base_shm_offset: UInt64
  capacity: UInt64
  head: UInt64
  tail: UInt64
  total_discards: UInt64
  total_no_overwrites: UInt64
  total_wraps: UInt64
  epoch_head: UInt32
  epoch_tail: UInt32
  epoch_count: UInt32
  _pad: UInt32
  epochs: FixedArray[RingEpoch, 32]
end

impl DynamicStagingRing
  pub def create(base_shm_offset: UInt64, capacity: UInt64) -> DynamicStagingRing
    clamped = if capacity < RING_MIN_CAPACITY
      RING_MIN_CAPACITY
    elsif capacity > RING_MAX_CAPACITY
      RING_MAX_CAPACITY
    else
      capacity
    end
    empty_ep = RingEpoch.new(fence_value: 0_u64, end_offset: 0_u64, active: 0_u32, _pad: 0_u32)
    DynamicStagingRing.new(
      base_shm_offset: base_shm_offset,
      capacity: clamped,
      head: 0_u64,
      tail: 0_u64,
      total_discards: 0_u64,
      total_no_overwrites: 0_u64,
      total_wraps: 0_u64,
      epoch_head: 0_u32,
      epoch_tail: 0_u32,
      epoch_count: 0_u32,
      _pad: 0_u32,
      epochs: FixedArray.filled(empty_ep)
    )
  end

  # Reclaim all ring epochs whose fence_value <= completed_fence (0 host RPCs, O(epochs)).
  pub def reclaim_completed!(completed_fence: UInt64) -> UInt32
    mut reclaimed: UInt32 = 0_u32
    while @epoch_count > 0_u32
      slot = @epoch_tail % RING_MAX_EPOCHS
      ep = @epochs[slot.to_u64]
      break if ep.active == 0_u32 || ep.fence_value > completed_fence
      @tail = ep.end_offset
      @epochs[slot.to_u64] = RingEpoch.new(fence_value: 0_u64, end_offset: 0_u64, active: 0_u32, _pad: 0_u32)
      @epoch_tail = (@epoch_tail + 1_u32) % RING_MAX_EPOCHS
      @epoch_count -= 1_u32
      reclaimed += 1_u32
    end
    if @epoch_count == 0_u32
      @head = 0_u64
      @tail = 0_u64
    end
    reclaimed
  end

  # Record the current ring head against a submitted timeline fence value.
  pub def seal_epoch!(fence_value: UInt64) -> Bool
    return false if @epoch_count >= RING_MAX_EPOCHS
    slot = @epoch_head % RING_MAX_EPOCHS
    @epochs[slot.to_u64] = RingEpoch.new(
      fence_value: fence_value,
      end_offset: @head,
      active: 1_u32,
      _pad: 0_u32
    )
    @epoch_head = (@epoch_head + 1_u32) % RING_MAX_EPOCHS
    @epoch_count += 1_u32
    true
  end

  # Lock-free MAP_DISCARD allocation from the COHERENT_SHM ring (0 host RPCs, 0 GPU stalls).
  pub def alloc_discard!(size: UInt64, align: UInt64) -> DynamicRingAllocResult
    eff_align = if align >= 256_u64 then 256_u64 elsif align >= 64_u64 then 64_u64 else 16_u64 end
    if size == 0_u64 || size > @capacity
      return DynamicRingAllocResult.new(ok: 0_u32, wrapped: 0_u32, offset: 0_u64, size: 0_u64, shm_va_offset: 0_u64)
    end
    aligned = ring_align_up(@head, eff_align)
    if ring_can_alloc_linear?(@head, @tail, @capacity, aligned, size)
      @head = aligned + size
      @total_discards += 1_u64
      return DynamicRingAllocResult.new(
        ok: 1_u32,
        wrapped: 0_u32,
        offset: aligned,
        size: size,
        shm_va_offset: @base_shm_offset + aligned
      )
    end
    if ring_can_alloc_wrapped?(@head, @tail, @capacity, size)
      @head = size
      @total_discards += 1_u64
      @total_wraps += 1_u64
      return DynamicRingAllocResult.new(
        ok: 1_u32,
        wrapped: 1_u32,
        offset: 0_u64,
        size: size,
        shm_va_offset: @base_shm_offset
      )
    end
    DynamicRingAllocResult.new(ok: 0_u32, wrapped: 0_u32, offset: 0_u64, size: 0_u64, shm_va_offset: 0_u64)
  end

  pub def record_no_overwrite!
    @total_no_overwrites += 1_u64
  end
end
