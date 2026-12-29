# Helios Vulkan 1.3 ICD — HostShadow 256B Coherency Engine & COHERENT_SHM Buddy/Tier-2 Allocator
#
# Faithfully ports:
# - `helios/crates/helios-vk-icd/src/memory/shadow_sync.rs` (256B `HostShadow` hashing,
#   `write_shadow_range_preserving_cpu_dirty` [prevents `NVRM: Xid 109`], gap=0 when pending
#   readbacks exist, partial boundary OS page dirty-bit preservation)
# - `helios/crates/helios-vk-icd/src/memory/buddy.rs` (Tier-1 power-of-2 buddy allocator)
# - `helios/crates/helios-vk-icd/src/memory/manager.rs` (Tier-2 sub-page bins, per-queue
#   quarantine, warm-2 dynamic chunk retention, strict submit-order state machine)

module HeliosVkIcdMemory

import std.os.ffi as ffi
import shadow_core as sc

# ============================================================================
# 1. Byte Ranges, Coalescing & Overlap Extraction (`shadow_sync.rs`)
# ============================================================================

pub struct ByteRange
  offset: UInt64
  size: UInt64
end

impl ByteRange
  pub def create(offset: UInt64, size: UInt64) -> ByteRange
    ByteRange.new(offset: offset, size: size)
  end

  pub def end_offset -> UInt64
    if @offset <= UInt64::MAX - @size then @offset + @size else UInt64::MAX end
  end
end

# Inserts `new_range` into sorted non-overlapping `ranges`, merging any entries within `gap` bytes.
pub def merge_byte_range!(mut ranges: Array[ByteRange], new_range: ByteRange, gap: UInt64)
  return if new_range.size == 0_u64
  start = new_range.offset
  end_pos = new_range.end_offset

  mut out = Array[ByteRange].with_capacity(ranges.size + 1_u64)
  inserted = false
  cur_start = start
  cur_end = end_pos

  i: Size = 0_u64
  while i < ranges.size
    r = ranges[i]
    r_start = r.offset
    r_end = r.end_offset
    r_end_gap = if r_end <= UInt64::MAX - gap then r_end + gap else UInt64::MAX end
    cur_end_gap = if cur_end <= UInt64::MAX - gap then cur_end + gap else UInt64::MAX end

    if r_end_gap < cur_start
      out.push!(r)
    elsif cur_end_gap < r_start
      if !inserted
        out.push!(ByteRange.create(cur_start, cur_end - cur_start))
        inserted = true
      end
      out.push!(r)
    else
      if r_start < cur_start
        cur_start = r_start
      end
      if r_end > cur_end
        cur_end = r_end
      end
    end
    i += 1_u64
  end

  if !inserted
    out.push!(ByteRange.create(cur_start, cur_end - cur_start))
  end

  ranges.clear!
  j: Size = 0_u64
  while j < out.size
    ranges.push!(out[j])
    j += 1_u64
  end
end

# Extracts sub-ranges overlapping `[offset, offset + size)`, leaving non-overlapping tails intact.
pub def take_overlapping_ranges!(
  mut ranges: Array[ByteRange],
  offset: UInt64,
  size: UInt64
) -> Array[ByteRange]
  mut taken = Array[ByteRange].new
  return taken if size == 0_u64 || ranges.empty?
  q_end = if offset <= UInt64::MAX - size then offset + size else UInt64::MAX end

  mut remaining = Array[ByteRange].with_capacity(ranges.size)
  i: Size = 0_u64
  while i < ranges.size
    r = ranges[i]
    r_start = r.offset
    r_end = r.end_offset
    if r_end <= offset || r_start >= q_end
      remaining.push!(r)
    else
      ov_start = if r_start > offset then r_start else offset end
      ov_end = if r_end < q_end then r_end else q_end end
      if ov_end > ov_start
        taken.push!(ByteRange.create(ov_start, ov_end - ov_start))
      end
      if r_start < ov_start
        remaining.push!(ByteRange.create(r_start, ov_start - r_start))
      end
      if r_end > ov_end
        remaining.push!(ByteRange.create(ov_end, r_end - ov_end))
      end
    end
    i += 1_u64
  end

  ranges.clear!
  j: Size = 0_u64
  while j < remaining.size
    ranges.push!(remaining[j])
    j += 1_u64
  end
  taken
end

# ============================================================================
# 2. 256-Byte Shadow Block Hashing (Bit-Exact Parity with `shadow_core.hash_shadow_page_addr`)
# ============================================================================

def rotl64_mem(x: UInt64, r: UInt64) -> UInt64
  (x << r) | (x >> (64_u64 - r))
end

pub def hash_shadow_page_bytes(buf: Array[UInt8], start: UInt64, end_pos: UInt64) -> UInt64
  safe_end = if end_pos <= buf.size.to_u64 then end_pos else buf.size.to_u64 end
  return 0xCBF29CE484222325_u64 ^ (0xCBF29CE484222325_u64 >> 33_u64) if start >= safe_end

  len = safe_end - start
  h: UInt64 = 0xCBF29CE484222325_u64 ^ len
  base_ptr = buf.as_ptr
  i: UInt64 = 0_u64
  while i + 32_u64 <= len
    p = Ffi.ptr_add(base_ptr, (start + i).to_i64)
    w0 = Mem.volatile_read_u64(p)
    w1 = Mem.volatile_read_u64(Ffi.ptr_add(p, 8))
    w2 = Mem.volatile_read_u64(Ffi.ptr_add(p, 16))
    w3 = Mem.volatile_read_u64(Ffi.ptr_add(p, 24))
    h = rotl64_mem((h ^ w0) * 0x9E3779B97F4A7C15_u64, 27_u64)
    h = rotl64_mem((h ^ w1) * 0x9E3779B97F4A7C15_u64, 27_u64)
    h = rotl64_mem((h ^ w2) * 0x9E3779B97F4A7C15_u64, 27_u64)
    h = rotl64_mem((h ^ w3) * 0x9E3779B97F4A7C15_u64, 27_u64)
    i += 32_u64
  end
  while i + 8_u64 <= len
    word = Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, (start + i).to_i64))
    h = h ^ word
    h = rotl64_mem(h * 0x9E3779B97F4A7C15_u64, 27_u64)
    i += 8_u64
  end

  if i < len
    tail: UInt64 = 0_u64
    shift: UInt64 = 0_u64
    while i < len
      tail = tail | (Mem.volatile_read_u8(Ffi.ptr_add(base_ptr, (start + i).to_i64)).to_u64 << shift)
      shift += 8_u64
      i += 1_u64
    end
    h = h ^ tail
    h = rotl64_mem(h * 0x9E3779B97F4A7C15_u64, 27_u64)
  end
  h ^ (h >> 33_u64)
end

pub def compute_zero_page_hashes(buf_len: UInt64) -> Array[UInt64]
  return Array[UInt64].new if buf_len == 0_u64
  safe_len = if buf_len <= 1073741824_u64 then buf_len else 1073741824_u64 end
  cnt = sc.shadow_block_count(safe_len)
  # Precompute hash of a full 256-byte zero block
  mut full_zero = Array[UInt8].with_capacity(sc.SHADOW_PAGE_SIZE.to_size)
  full_zero.resize!(sc.SHADOW_PAGE_SIZE.to_size, 0_u8)
  full_zero_hash = hash_shadow_page_bytes(full_zero, 0_u64, sc.SHADOW_PAGE_SIZE)

  mut hashes = Array[UInt64].with_capacity(cnt.to_size)
  i: UInt64 = 0_u64
  while i < cnt
    blk_start = sc.shadow_block_start(i)
    blk_end = sc.shadow_block_end(i, safe_len)
    blk_len = blk_end - blk_start
    if blk_len == sc.SHADOW_PAGE_SIZE
      hashes.push!(full_zero_hash)
    else
      hashes.push!(hash_shadow_page_bytes(full_zero, 0_u64, blk_len))
    end
    i += 1_u64
  end
  hashes
end

pub def compute_page_hashes(buf: Array[UInt8]) -> Array[UInt64]
  buf_len = buf.size.to_u64
  return Array[UInt64].new if buf_len == 0_u64 || buf_len > 1073741824_u64
  cnt = sc.shadow_block_count(buf_len)
  mut hashes = Array[UInt64].with_capacity(cnt.to_size)
  base_ptr = buf.as_ptr
  i: UInt64 = 0_u64
  while i < cnt
    s = sc.shadow_block_start(i)
    e = sc.shadow_block_end(i, buf_len)
    if i + 1_u64 < cnt
      Mem.prefetch_read(Ffi.ptr_add(base_ptr, (s + sc.SHADOW_PAGE_SIZE).to_i64), 3)
    end
    hashes.push!(hash_shadow_page_bytes(buf, s, e))
    i += 1_u64
  end
  hashes
end

pub def update_page_hashes_range!(
  buf: Array[UInt8],
  mut hashes: Array[UInt64],
  offset: UInt64,
  len: UInt64
)
  buf_len = buf.size.to_u64
  return if buf_len == 0_u64 || len == 0_u64 || offset >= buf_len || buf_len > 1073741824_u64
  end_pos = if offset <= buf_len - len then offset + len else buf_len end
  first_blk = sc.shadow_block_index(offset)
  last_blk = sc.shadow_block_index(end_pos - 1_u64)
  blk = first_blk
  while blk <= last_blk && blk < hashes.size.to_u64
    s = sc.shadow_block_start(blk)
    e = sc.shadow_block_end(blk, buf_len)
    hashes[blk.to_size] = hash_shadow_page_bytes(buf, s, e)
    blk += 1_u64
  end
end

# ============================================================================
# 3. `ShadowAllocation` — Full 256B HostShadow Coherency & Xid-109 Protection
# ============================================================================

pub struct ShadowAllocation
  mem_handle_raw: UInt64
  size: UInt64
  coherent: Bool
  mapped: Bool
  use_write_watch: Bool
  bytes: Array[UInt8]
  page_hashes: Array[UInt64]
  os_dirty_pages: Array[Bool]
  pending_gpu_readback: Array[ByteRange]
end

impl ShadowAllocation
  pub def create(
    mem_handle_raw: UInt64,
    size: UInt64,
    coherent: Bool,
    use_write_watch: Bool
  ) -> ShadowAllocation
    safe_sz = if size <= 1073741824_u64 then size else 1073741824_u64 end
    mut data = Array[UInt8].with_capacity(safe_sz.to_size)
    data.resize!(safe_sz.to_size, 0_u8)
    os_pages = if safe_sz == 0_u64 then 0_u64 else (safe_sz + sc.DEFAULT_OS_PAGE_SIZE - 1_u64) / sc.DEFAULT_OS_PAGE_SIZE end
    mut dirty_os = Array[Bool].with_capacity(os_pages.to_size)
    dirty_os.resize!(os_pages.to_size, false)
    ShadowAllocation.new(
      mem_handle_raw: mem_handle_raw,
      size: safe_sz,
      coherent: coherent,
      mapped: false,
      use_write_watch: use_write_watch,
      bytes: data,
      page_hashes: compute_zero_page_hashes(safe_sz),
      os_dirty_pages: dirty_os,
      pending_gpu_readback: Array[ByteRange].new
    )
  end

  pub def set_mapped!(mapped: Bool)
    @mapped = mapped
  end

  pub def pending_readback_count -> UInt64
    @pending_gpu_readback.size.to_u64
  end

  pub def os_page_dirty?(os_page_idx: UInt64) -> Bool
    return false if os_page_idx >= @os_dirty_pages.size.to_u64
    @os_dirty_pages[os_page_idx.to_size]
  end

  # Simulates CPU writing mapped memory into local guest shadow RAM.
  # Marks touched 4 KiB OS write-watch pages dirty.
  pub def cpu_write!(offset: UInt64, data: Array[UInt8]) -> Bool
    len = data.size.to_u64
    return true if len == 0_u64
    return false if offset > @size || len > @size - offset
    trusted(reason: "bounds-checked ShadowAllocation cpu_write! copy") do
      ffi.memmove!(Ffi.ptr_add(@bytes.as_mut_ptr, offset.to_i64), data.as_ptr, len)
    end
    first_os = offset / sc.DEFAULT_OS_PAGE_SIZE
    last_os = (offset + len - 1_u64) / sc.DEFAULT_OS_PAGE_SIZE
    p = first_os
    while p <= last_os && p < @os_dirty_pages.size.to_u64
      @os_dirty_pages[p.to_size] = true
      p += 1_u64
    end
    true
  end

  pub def cpu_read(offset: UInt64, len: UInt64) -> Array[UInt8]
    mut out = Array[UInt8].new
    return out if len == 0_u64 || offset >= @size
    actual = if len <= @size - offset then len else @size - offset end
    out.extend_bytes!(@bytes.as_bytes.slice(offset.to_size, (offset + actual).to_size))
    out
  end

  # Records an exact GPU write range (from CmdRecorder) as pending host readback.
  pub def mark_gpu_written!(offset: UInt64, size: UInt64)
    return if @size == 0_u64 || offset >= @size
    eff = match sc.shadow_effective_range_len(@size, offset, size)
      when Some(v) then v
      when None    then return
    end
    return if eff == 0_u64
    merge_byte_range!(mut @pending_gpu_readback, ByteRange.create(offset, eff), 0_u64)
  end

  pub def take_pending_readback_ranges!(offset: UInt64, size: UInt64) -> Array[ByteRange]
    return Array[ByteRange].new if @size == 0_u64 || offset >= @size
    eff = match sc.shadow_effective_range_len(@size, offset, size)
      when Some(v) then v
      when None    then return Array[ByteRange].new
    end
    take_overlapping_ranges!(mut @pending_gpu_readback, offset, eff)
  end

  # Collects CPU-dirty 256B blocks in `[offset, offset + size)` ready to flush to host GPU.
  # Enforces:
  #  1. `eff_gap = shadow_effective_merge_gap(requested_gap, pending_readback_count)` -> forces
  #     gap = 0 whenever pending GPU readbacks exist so clean GPU-written gaps are NEVER overwritten!
  #  2. Clears OS write-watch dirty bit ONLY when `shadow_clear_os_page_safe?` holds (full OS page
  #     covered), preserving untouched sibling 256B blocks in partial boundary OS pages!
  pub def collect_dirty_ranges!(
    offset: UInt64,
    size: UInt64,
    requested_gap: UInt64
  ) -> Array[ByteRange]
    mut dirty = Array[ByteRange].new
    return dirty if @size == 0_u64 || offset >= @size
    eff_len = match sc.shadow_effective_range_len(@size, offset, size)
      when Some(v) then v
      when None    then return dirty
    end
    return dirty if eff_len == 0_u64

    range_start = offset
    range_end = offset + eff_len
    eff_gap = sc.shadow_effective_merge_gap(requested_gap, @pending_gpu_readback.size.to_u64)

    first_blk = sc.shadow_block_index(range_start)
    last_blk = sc.shadow_block_index(range_end - 1_u64)
    blk = first_blk
    while blk <= last_blk && blk < @page_hashes.size.to_u64
      blk_start = sc.shadow_block_start(blk)
      blk_end = sc.shadow_block_end(blk, @size)
      os_idx = blk_start / sc.DEFAULT_OS_PAGE_SIZE
      should_scan = if @use_write_watch
        os_idx < @os_dirty_pages.size.to_u64 && @os_dirty_pages[os_idx.to_size]
      else
        true
      end
      if should_scan
        cur_hash = hash_shadow_page_bytes(@bytes, blk_start, blk_end)
        if cur_hash != @page_hashes[blk.to_size]
          @page_hashes[blk.to_size] = cur_hash
          # Clamp flushed range to the requested `[range_start, range_end)` intersection if gap == 0,
          # or exact 256B block bounds inside `[0, @size)`.
          seg_start = if blk_start > range_start then blk_start else range_start end
          seg_end = if blk_end < range_end then blk_end else range_end end
          if seg_end > seg_start
            merge_byte_range!(mut dirty, ByteRange.create(seg_start, seg_end - seg_start), eff_gap)
          end
        end
      end
      blk += 1_u64
    end

    # Clear OS write-watch dirty bits ONLY for OS pages completely covered by `[range_start, range_end)`
    if @use_write_watch && !@os_dirty_pages.empty?
      first_os = range_start / sc.DEFAULT_OS_PAGE_SIZE
      last_os = (range_end - 1_u64) / sc.DEFAULT_OS_PAGE_SIZE
      p = first_os
      while p <= last_os && p < @os_dirty_pages.size.to_u64
        p_start = p * sc.DEFAULT_OS_PAGE_SIZE
        p_end_raw = p_start + sc.DEFAULT_OS_PAGE_SIZE
        p_end = if p_end_raw < @size then p_end_raw else @size end
        if sc.shadow_clear_os_page_safe?(range_start, range_end, p_start, p_end)
          @os_dirty_pages[p.to_size] = false
        end
        p += 1_u64
      end
    end

    dirty
  end

  # Writes host GPU readback bytes into local shadow RAM at `[offset, offset + host_data.size)`.
  # When `preserve_cpu_dirty == true` (the `NVRM: Xid 109` fix):
  #   - Any 256-byte block whose current shadow hash != `@page_hashes[blk]` has unflushed CPU
  #     writes (e.g., Frame N+1 UBOs/descriptors) and is NEVER overwritten!
  #   - Clean blocks ARE updated with the fresh host GPU data and their `@page_hashes[blk]`
  #     recomputed so future flushes know they match host.
  # Returns the count of 256-byte blocks overwritten.
  pub def write_range_preserving_cpu_dirty!(
    offset: UInt64,
    host_data: Array[UInt8],
    preserve_cpu_dirty: Bool
  ) -> UInt64
    len = host_data.size.to_u64
    return 0_u64 if @size == 0_u64 || len == 0_u64 || offset >= @size
    actual = if len <= @size - offset then len else @size - offset end
    end_pos = offset + actual

    first_blk = sc.shadow_block_index(offset)
    last_blk = sc.shadow_block_index(end_pos - 1_u64)
    overwritten: UInt64 = 0_u64

    blk = first_blk
    while blk <= last_blk && blk < @page_hashes.size.to_u64
      blk_start = sc.shadow_block_start(blk)
      blk_end = sc.shadow_block_end(blk, @size)
      cur_hash = hash_shadow_page_bytes(@bytes, blk_start, blk_end)
      is_cpu_dirty = cur_hash != @page_hashes[blk.to_size]

      if sc.shadow_should_overwrite_block?(preserve_cpu_dirty, is_cpu_dirty)
        copy_start = if blk_start > offset then blk_start else offset end
        copy_end = if blk_end < end_pos then blk_end else end_pos end
        if copy_end > copy_start
          trusted(reason: "bounds-checked HostShadow readback block copy") do
            ffi.memmove!(
              Ffi.ptr_add(@bytes.as_mut_ptr, copy_start.to_i64),
              Ffi.ptr_add(host_data.as_ptr, (copy_start - offset).to_i64),
              copy_end - copy_start
            )
          end
        end
        @page_hashes[blk.to_size] = hash_shadow_page_bytes(@bytes, blk_start, blk_end)
        overwritten += 1_u64
      end
      blk += 1_u64
    end

    overwritten
  end
end

# ============================================================================
# 4. Tier-1 Power-of-2 Super-Slab Buddy Allocator (`buddy.rs`)
# ============================================================================

pub struct SuperSlabBuddy
  capacity: UInt64
  max_order: UInt64
  used: UInt64
  # free_lists[order] holds byte offsets of free blocks of size (4096 << order)
  free_lists: Array[Array[UInt64]]
end

impl SuperSlabBuddy
  pub def create(capacity_bytes: UInt64) -> Option[SuperSlabBuddy]
    return None if capacity_bytes < sc.BUDDY_MIN_BLOCK || capacity_bytes > 1073741824_u64
    # Must be power-of-2 multiple of 4096
    if (capacity_bytes & (capacity_bytes - 1_u64)) != 0_u64
      return None
    end
    order: UInt64 = 0_u64
    sz: UInt64 = sc.BUDDY_MIN_BLOCK
    while sz < capacity_bytes && order < sc.BUDDY_MAX_ORDER
      sz = sz << 1_u64
      order += 1_u64
    end
    return None if sz != capacity_bytes

    mut lists = Array[Array[UInt64]].with_capacity((order + 1_u64).to_size)
    k: UInt64 = 0_u64
    while k <= order
      lists.push!(Array[UInt64].new)
      k += 1_u64
    end
    lists[order.to_size].push!(0_u64)

    Some(SuperSlabBuddy.new(
      capacity: capacity_bytes,
      max_order: order,
      used: 0_u64,
      free_lists: lists
    ))
  end

  pub def capacity_bytes -> UInt64 = @capacity
  pub def used_bytes -> UInt64 = @used
  pub def free_bytes -> UInt64 = if @capacity >= @used then @capacity - @used else 0_u64 end
  pub def max_order -> UInt64 = @max_order
  pub def empty? -> Bool = @used == 0_u64

  pub def order_for_size(size: UInt64, alignment: UInt64) -> Option[UInt64]
    eff_sz = if size > alignment then size else alignment end
    return None if eff_sz == 0_u64 || eff_sz > 1073741824_u64
    sc.buddy_order_for_size_verified(eff_sz, @max_order)
  end

  pub def alloc!(size: UInt64, alignment: UInt64) -> Option[UInt64]
    target_order = match order_for_size(size, alignment)
      when Some(o) then o
      when None    then return None
    end

    # Find smallest available order >= target_order
    found: Option[UInt64] = None
    cur = target_order
    while cur <= @max_order
      if !@free_lists[cur.to_size].empty?
        found = Some(cur)
        break
      end
      cur += 1_u64
    end
    avail_order = match found
      when Some(o) then o
      when None    then return None
    end

    offset = @free_lists[avail_order.to_size].pop!
    split_ord = avail_order
    while split_ord > target_order
      split_ord -= 1_u64
      half_sz = sc.buddy_block_size_for_order(split_ord)
      buddy_off = offset + half_sz
      @free_lists[split_ord.to_size].push!(buddy_off)
    end

    @used += sc.buddy_block_size_for_order(target_order)
    Some(offset)
  end

  pub def free!(offset: UInt64, size: UInt64, alignment: UInt64) -> Bool
    target_order = match order_for_size(size, alignment)
      when Some(o) then o
      when None    then return false
    end
    blk_sz = sc.buddy_block_size_for_order(target_order)
    return false if offset >= @capacity || (offset % blk_sz) != 0_u64 || @used < blk_sz

    @used -= blk_sz
    cur_off = offset
    cur_ord = target_order

    while cur_ord < @max_order
      cur_sz = sc.buddy_block_size_for_order(cur_ord)
      buddy_off = cur_off ^ cur_sz
      # Search free_lists[cur_ord] for buddy_off
      buddy_idx: Option[Size] = None
      i: Size = 0_u64
      while i < @free_lists[cur_ord.to_size].size
        if @free_lists[cur_ord.to_size][i] == buddy_off
          buddy_idx = Some(i)
          break
        end
        i += 1_u64
      end
      if idx = buddy_idx
        # Remove buddy_off via swap-remove
        last = @free_lists[cur_ord.to_size].pop!
        if idx < @free_lists[cur_ord.to_size].size
          @free_lists[cur_ord.to_size][idx] = last
        end
        cur_off = if buddy_off < cur_off then buddy_off else cur_off end
        cur_ord += 1_u64
      else
        break
      end
    end

    @free_lists[cur_ord.to_size].push!(cur_off)
    true
  end
end

# ============================================================================
# 5. Tier-2 Sub-Page Bin Allocator (`256 / 512 / 1024 / 2048 B` slots in 4 KiB)
# ============================================================================

pub struct SubPageBin
  page_offset: UInt64
  slot_size: UInt64
  slot_count: UInt64
  free_slots: Array[UInt64]
end

impl SubPageBin
  pub def create(page_offset: UInt64, slot_size: UInt64) -> Option[SubPageBin]
    if !(slot_size == 256_u64 || slot_size == 512_u64 || slot_size == 1024_u64 || slot_size == 2048_u64)
      return None
    end
    cnt = sc.DEFAULT_OS_PAGE_SIZE / slot_size
    mut free = Array[UInt64].with_capacity(cnt.to_size)
    # Push in reverse order so pop! yields ascending offsets
    i = cnt
    while i > 0_u64
      i -= 1_u64
      free.push!(page_offset + i * slot_size)
    end
    Some(SubPageBin.new(
      page_offset: page_offset,
      slot_size: slot_size,
      slot_count: cnt,
      free_slots: free
    ))
  end

  pub def alloc_slot! -> Option[UInt64]
    return None if @free_slots.empty?
    Some(@free_slots.pop!)
  end

  pub def free_slot!(slot_offset: UInt64) -> Bool
    return false if slot_offset < @page_offset || slot_offset >= @page_offset + sc.DEFAULT_OS_PAGE_SIZE
    rel = slot_offset - @page_offset
    return false if (rel % @slot_size) != 0_u64
    return false if @free_slots.size.to_u64 >= @slot_count
    @free_slots.push!(slot_offset)
    true
  end

  pub def used_slots -> UInt64
    @slot_count - @free_slots.size.to_u64
  end

  pub def empty? -> Bool
    @free_slots.size.to_u64 == @slot_count
  end
end

# ============================================================================
# 6. Quarantined Dynamic SHM Pool (`SharedShmPool` with Warm-2 Retention)
# ============================================================================

pub struct QuarantinedShmFree
  chunk_id: UInt64
  offset: UInt64
  size: UInt64
  alignment: UInt64
  origin_queue: UInt32
  origin_cmd_seq: UInt64
end

pub struct DynamicShmChunk
  chunk_id: UInt64
  slab_idx: UInt32
  base_offset: UInt64
  buddy: SuperSlabBuddy
end

pub struct ShmSubAlloc
  chunk_id: UInt64
  slab_idx: UInt32
  local_offset: UInt64
  global_offset: UInt64
  size: UInt64
  alignment: UInt64
end

pub struct SharedShmPool
  chunks: Array[DynamicShmChunk]
  quarantine: Array[QuarantinedShmFree]
end

impl SharedShmPool
  pub def create -> SharedShmPool
    SharedShmPool.new(
      chunks: Array[DynamicShmChunk].new,
      quarantine: Array[QuarantinedShmFree].new
    )
  end

  pub def add_chunk!(chunk_id: UInt64, slab_idx: UInt32, base_offset: UInt64, capacity: UInt64) -> Bool
    buddy = match SuperSlabBuddy.create(capacity)
      when Some(b) then b
      when None    then return false
    end
    @chunks.push!(DynamicShmChunk.new(
      chunk_id: chunk_id,
      slab_idx: slab_idx,
      base_offset: base_offset,
      buddy: buddy
    ))
    true
  end

  pub def chunk_count -> UInt64 = @chunks.size.to_u64
  pub def quarantined_count -> UInt64 = @quarantine.size.to_u64

  pub def alloc!(size: UInt64, alignment: UInt64) -> Option[ShmSubAlloc]
    i: Size = 0_u64
    while i < @chunks.size
      if off = @chunks[i].buddy.alloc!(size, alignment)
        return Some(ShmSubAlloc.new(
          chunk_id: @chunks[i].chunk_id,
          slab_idx: @chunks[i].slab_idx,
          local_offset: off,
          global_offset: @chunks[i].base_offset + off,
          size: size,
          alignment: alignment
        ))
      end
      i += 1_u64
    end
    None
  end

  # Quarantines a freed SHM allocation until `origin_queue` reaches `origin_cmd_seq`.
  pub def free_quarantined!(
    alloc: ShmSubAlloc,
    origin_queue: UInt32,
    origin_cmd_seq: UInt64
  )
    @quarantine.push!(QuarantinedShmFree.new(
      chunk_id: alloc.chunk_id,
      offset: alloc.local_offset,
      size: alloc.size,
      alignment: alloc.alignment,
      origin_queue: origin_queue,
      origin_cmd_seq: origin_cmd_seq
    ))
  end

  # Drains quarantined frees for `queue_idx` whose `origin_cmd_seq <= consumed_cmd_seq`.
  pub def drain_quarantine!(queue_idx: UInt32, consumed_cmd_seq: UInt64) -> UInt64
    mut kept = Array[QuarantinedShmFree].with_capacity(@quarantine.size)
    freed: UInt64 = 0_u64
    i: Size = 0_u64
    while i < @quarantine.size
      q = @quarantine[i]
      if q.origin_queue == queue_idx && q.origin_cmd_seq <= consumed_cmd_seq
        c: Size = 0_u64
        while c < @chunks.size
          if @chunks[c].chunk_id == q.chunk_id
            _ = @chunks[c].buddy.free!(q.offset, q.size, q.alignment)
            break
          end
          c += 1_u64
        end
        freed += 1_u64
      else
        kept.push!(q)
      end
      i += 1_u64
    end
    @quarantine = kept
    freed
  end

  # Returns chunk IDs of excess empty chunks beyond `SHM_WARM_EMPTY_CHUNKS_MAX` (2)
  # that have zero pending quarantined frees and can be returned to `helios-guest-agent`.
  pub def reclaimable_empty_chunks -> Array[UInt64]
    mut empty_ids = Array[UInt64].new
    i: Size = 0_u64
    while i < @chunks.size
      cid = @chunks[i].chunk_id
      if @chunks[i].buddy.empty?
        # Ensure no quarantined free references this chunk
        has_q = false
        q: Size = 0_u64
        while q < @quarantine.size
          if @quarantine[q].chunk_id == cid
            has_q = true
            break
          end
          q += 1_u64
        end
        if !has_q
          empty_ids.push!(cid)
        end
      end
      i += 1_u64
    end

    mut reclaim = Array[UInt64].new
    if empty_ids.size.to_u64 > sc.SHM_WARM_EMPTY_CHUNKS_MAX
      excess = empty_ids.size.to_u64 - sc.SHM_WARM_EMPTY_CHUNKS_MAX
      k: Size = 0_u64
      while k < excess.to_size
        reclaim.push!(empty_ids[k])
        k += 1_u64
      end
    end
    reclaim
  end
end

# ============================================================================
# 7. Guest Memory Manager + Strict Flush-Before-Submit Ordering State Machine
# ============================================================================

pub struct GuestMemoryManager
  submit_phase: UInt64
  shadows: Array[ShadowAllocation]
  shm_pool: SharedShmPool
end

impl GuestMemoryManager
  pub def create -> GuestMemoryManager
    GuestMemoryManager.new(
      submit_phase: sc.SUBMIT_PHASE_IDLE,
      shadows: Array[ShadowAllocation].new,
      shm_pool: SharedShmPool.create
    )
  end

  pub def submit_phase -> UInt64 = @submit_phase
  pub def shadow_count -> UInt64 = @shadows.size.to_u64

  pub def allocate_shadow!(
    mem_handle_raw: UInt64,
    size: UInt64,
    coherent: Bool,
    use_write_watch: Bool
  ) -> Bool
    i: Size = 0_u64
    while i < @shadows.size
      return false if @shadows[i].mem_handle_raw == mem_handle_raw
      i += 1_u64
    end
    @shadows.push!(ShadowAllocation.create(mem_handle_raw, size, coherent, use_write_watch))
    true
  end

  pub def free_shadow!(mem_handle_raw: UInt64) -> Bool
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].mem_handle_raw == mem_handle_raw
        last = @shadows.pop!
        if i < @shadows.size
          @shadows[i] = last
        end
        return true
      end
      i += 1_u64
    end
    false
  end

  pub def cpu_write_shadow!(mem_handle_raw: UInt64, offset: UInt64, data: Array[UInt8]) -> Bool
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].mem_handle_raw == mem_handle_raw
        return @shadows[i].cpu_write!(offset, data)
      end
      i += 1_u64
    end
    false
  end

  pub def cpu_read_shadow(mem_handle_raw: UInt64, offset: UInt64, len: UInt64) -> Option[Array[UInt8]]
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].mem_handle_raw == mem_handle_raw
        return Some(@shadows[i].cpu_read(offset, len))
      end
      i += 1_u64
    end
    None
  end

  pub def mark_shadow_gpu_written!(mem_handle_raw: UInt64, offset: UInt64, size: UInt64) -> Bool
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].mem_handle_raw == mem_handle_raw
        @shadows[i].mark_gpu_written!(offset, size)
        return true
      end
      i += 1_u64
    end
    false
  end

  # Strict submit-order state machine transitions (verified via `sc.shadow_submit_order_valid?`).
  pub def advance_submit_phase!(next_phase: UInt64) -> Bool
    return false if @submit_phase > 4_u64 || next_phase > 4_u64
    return false if !sc.shadow_submit_order_valid?(@submit_phase, next_phase)
    @submit_phase = next_phase
    true
  end

  # Phase 0 -> 1: Flushes all dirty coherent shadow allocations before queue submit.
  # Returns total count of dirty byte ranges flushed across all coherent allocations.
  pub def flush_all_coherent_before_submit!(requested_gap: UInt64) -> Option[UInt64]
    return None if !advance_submit_phase!(sc.SUBMIT_PHASE_FLUSHING_SHADOWS)
    total_ranges: UInt64 = 0_u64
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].coherent && @shadows[i].size > 0_u64
        dirty = @shadows[i].collect_dirty_ranges!(0_u64, @shadows[i].size, requested_gap)
        total_ranges += dirty.size.to_u64
      end
      i += 1_u64
    end
    Some(total_ranges)
  end

  # Phase 3 -> 4: Applies host GPU readback preserving any newer CPU-dirty 256B blocks.
  pub def apply_post_wait_readback!(
    mem_handle_raw: UInt64,
    offset: UInt64,
    host_data: Array[UInt8]
  ) -> Option[UInt64]
    return None if @submit_phase != sc.SUBMIT_PHASE_MARKED_GPU_WRITES && @submit_phase != sc.SUBMIT_PHASE_SYNCING_READBACKS
    if @submit_phase == sc.SUBMIT_PHASE_MARKED_GPU_WRITES
      return None if !advance_submit_phase!(sc.SUBMIT_PHASE_SYNCING_READBACKS)
    end
    i: Size = 0_u64
    while i < @shadows.size
      if @shadows[i].mem_handle_raw == mem_handle_raw
        written = @shadows[i].write_range_preserving_cpu_dirty!(offset, host_data, true)
        return Some(written)
      end
      i += 1_u64
    end
    None
  end
end
