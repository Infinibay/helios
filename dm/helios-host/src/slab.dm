# Helios Host — Bounded Chunked Generational Handle Slab (`GenSlab`)
#
# Exact parity with `helios/crates/helios-host/src/slab.rs`:
# - Chunked backing (`CHUNK_SIZE = 1024`) so empty/lightly-used devices never pre-allocate huge tables
# - Strict per-type handle cap (`max_live_cap` / `MAX_SLAB_CAP`)
# - Generational ABA prevention (generation increments on free/poison, skips 0 on wrap)
# - `poison!` prevents ABA reuse while allowing immediate resource release on error/destroy
# - Deterministic `drain_live!` for device teardown without leaks

module HeliosHostSlab

import helios_proto.handle as handle

# ============================================================================
# 1. Constants & Error Types
# ============================================================================

pub const SLAB_CHUNK_SIZE: UInt64 = 1024_u64
pub const SLAB_MAX_CAP: UInt64 = 1048576_u64  # 2^20 matches HeliosHandle 20-bit slot index

pub const VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = -1_i32
pub const VK_ERROR_DEVICE_LOST: Int32 = -4_i32
pub const VK_ERROR_UNKNOWN: Int32 = -13_i32

pub enum SlabError =
  | CapExceeded(UInt64)
  | TypeMismatch(UInt8, UInt8)
  | DeviceMismatch(UInt8, UInt8)
  | InvalidSlot(UInt32)
  | StaleGeneration(UInt16, UInt16)
  | Poisoned(UInt32)
  | NullHandle

pub def slab_error_vk_result(err: SlabError) -> Int32
  match err
    when SlabError::CapExceeded(_)      then VK_ERROR_OUT_OF_HOST_MEMORY
    when SlabError::Poisoned(_)         then VK_ERROR_DEVICE_LOST
    when SlabError::TypeMismatch(_, _)  then VK_ERROR_UNKNOWN
    when SlabError::DeviceMismatch(_, _) then VK_ERROR_UNKNOWN
    when SlabError::InvalidSlot(_)      then VK_ERROR_UNKNOWN
    when SlabError::StaleGeneration(_, _) then VK_ERROR_UNKNOWN
    when SlabError::NullHandle          then VK_ERROR_UNKNOWN
  end
end

# ============================================================================
# 2. Formally Verified Slab Geometry & Generation Kernels
# ============================================================================

pub verified total def slab_chunk_index(slot: UInt64) -> res: UInt64
  requires slot < 1048576_u64
  ensures  res < 1024_u64
  ensures  res * 1024_u64 <= slot && slot < (res + 1_u64) * 1024_u64

  slot / SLAB_CHUNK_SIZE
end

pub verified total def slab_local_index(slot: UInt64) -> res: UInt64
  requires slot < 1048576_u64
  ensures  res < 1024_u64
  ensures  (slot / 1024_u64) * 1024_u64 + res == slot

  slot % SLAB_CHUNK_SIZE
end

pub verified total def slab_slot_from_coords(chunk_idx: UInt64, local_idx: UInt64) -> res: UInt64
  requires chunk_idx < 1024_u64 && local_idx < 1024_u64
  ensures  res < 1048576_u64
  ensures  res / 1024_u64 == chunk_idx
  ensures  res % 1024_u64 == local_idx

  chunk_idx * SLAB_CHUNK_SIZE + local_idx
end

pub verified total def slab_clamp_cap(requested_cap: UInt64) -> res: UInt64
  ensures res >= 1_u64 && res <= 1048576_u64
  ensures (requested_cap >= 1_u64 && requested_cap <= 1048576_u64 ==> res == requested_cap)
  ensures (requested_cap == 0_u64 ==> res == 1_u64)
  ensures (requested_cap > 1048576_u64 ==> res == 1048576_u64)

  if requested_cap == 0_u64
    1_u64
  elsif requested_cap > SLAB_MAX_CAP
    SLAB_MAX_CAP
  else
    requested_cap
  end
end

pub verified total def slab_can_allocate?(live_count: UInt64, cap: UInt64) -> res: Bool
  requires cap >= 1_u64 && cap <= 1048576_u64
  ensures  res == (live_count < cap)

  live_count < cap
end

pub verified total def slab_next_live_after_insert(live_count: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 1_u64 && cap <= 1048576_u64
  requires live_count < cap
  ensures  res == live_count + 1_u64
  ensures  res <= cap

  live_count + 1_u64
end

pub verified total def slab_next_live_after_remove(live_count: UInt64) -> res: UInt64
  requires live_count >= 1_u64
  ensures  res + 1_u64 == live_count

  live_count - 1_u64
end

pub verified total def slab_advance_generation(gen: UInt16) -> res: UInt16
  requires gen >= 1_u16
  ensures  res >= 1_u16
  ensures  res != gen
  ensures  (gen < 65535_u16 ==> res == gen + 1_u16)
  ensures  (gen == 65535_u16 ==> res == 1_u16)

  handle.next_generation(gen)
end

pub verified total def slab_chunks_needed(total_slots: UInt64) -> res: UInt64
  requires total_slots <= 1048576_u64
  ensures  res <= 1024_u64
  ensures  res * 1024_u64 >= total_slots
  ensures  (total_slots == 0_u64 ==> res == 0_u64)

  if total_slots == 0_u64
    0_u64
  else
    (total_slots + SLAB_CHUNK_SIZE - 1_u64) / SLAB_CHUNK_SIZE
  end
end

# Formally verified chunk scan: finds the first free (`!used[i]`) slot in a 1024-slot chunk,
# proving every earlier index `0...idx` is occupied (or all 1024 slots are occupied when `None`).
pub verified total def slab_find_first_free_slot(used: FixedArray[Bool, 1024]) -> res: Option[Size]
  ensures match res
    when Some(idx) then idx < 1024_u64 && !used[idx] && (forall k in 0_u64...idx: used[k])
    when None      then forall k in 0_u64...1024_u64: used[k]
  end

  mut i: Size = 0_u64
  while i < 1024_u64
    invariant i <= 1024_u64
    invariant forall k in 0_u64...i: used[k]
    decreases 1024_u64 - i

    if !used[i]
      return Some(i)
    end
    i += 1_u64
  end
  None
end

# Formally verified chunk live-slot counter bounded by `SLAB_CHUNK_SIZE = 1024`.
pub verified total def slab_count_live_in_chunk(used: FixedArray[Bool, 1024]) -> res: Size
  ensures res <= 1024_u64

  mut cnt: Size = 0_u64
  mut i: Size = 0_u64
  while i < 1024_u64
    invariant i <= 1024_u64
    invariant cnt <= i
    decreases 1024_u64 - i

    if used[i]
      cnt += 1_u64
    end
    i += 1_u64
  end
  cnt
end

# Formally verified batch slot reservation loop preserving `live <= cap` at every step.
pub verified total def slab_batch_reserve_live(initial_live: UInt64, count: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 1_u64 && cap <= 1048576_u64
  requires initial_live <= cap
  requires count <= cap - initial_live
  ensures  res == initial_live + count
  ensures  res <= cap

  mut live = initial_live
  mut i: UInt64 = 0_u64
  while i < count
    invariant i <= count
    invariant live == initial_live + i
    invariant live <= cap
    decreases count - i

    live = slab_next_live_after_insert(live, cap)
    i += 1_u64
  end
  live
end

# ============================================================================
# 3. Generational Slot State & Chunked `GenSlab[T]`
# ============================================================================

pub const SLOT_EMPTY: UInt8 = 0_u8
pub const SLOT_LIVE: UInt8 = 1_u8
pub const SLOT_POISONED: UInt8 = 2_u8

struct SlabCoords
  chunk_idx: UInt64
  local_idx: UInt64
  gen: UInt16
end

pub struct SlabEntry[T]
  handle: handle.HeliosHandle
  value: T
end

struct SlabSlot[T]
  state: UInt8
  generation: UInt16
  value: Option[T]
end

pub struct GenSlab[T: Clone]
  expected_type: handle.HandleType
  device_slot: UInt8
  max_cap: UInt64
  live_count: UInt64
  poisoned_count: UInt64
  total_slots: UInt64
  chunks: Array[Array[SlabSlot[T]]]
  free_list: Array[UInt32]
end

impl[T: Clone] GenSlab[T]
  pub def create(ty: handle.HandleType, device_slot: UInt8, cap: UInt64) -> GenSlab[T]
    clamped_cap = slab_clamp_cap(cap)
    GenSlab[T].new(
      expected_type: ty,
      device_slot: device_slot,
      max_cap: clamped_cap,
      live_count: 0_u64,
      poisoned_count: 0_u64,
      total_slots: 0_u64,
      chunks: Array[Array[SlabSlot[T]]].new,
      free_list: Array[UInt32].new
    )
  end

  pub def create_default(ty: handle.HandleType, device_slot: UInt8) -> GenSlab[T]
    cap = handle.handle_cap_for_type(ty)
    GenSlab[T].create(ty, device_slot, cap)
  end

  pub def live_len -> UInt64 = @live_count
  pub def poisoned_len -> UInt64 = @poisoned_count
  pub def cap -> UInt64 = @max_cap
  pub def chunk_count -> UInt64 = @chunks.size.to_u64

  def grow_chunk! -> Result[Unit, SlabError]
    if @total_slots >= @max_cap
      return Err(SlabError::CapExceeded(@max_cap))
    end
    rem = @max_cap - @total_slots
    chunk_len = if rem < SLAB_CHUNK_SIZE then rem else SLAB_CHUNK_SIZE end
    mut chunk = Array[SlabSlot[T]].with_capacity(chunk_len)
    for i in 0_u64...chunk_len
      chunk.push!(SlabSlot[T].new(state: SLOT_EMPTY, generation: 1_u16, value: None))
    end
    base_slot = @total_slots
    @chunks.push!(take chunk)
    @total_slots = @total_slots + chunk_len
    # Push indices in reverse so pop! yields ascending slots (0, 1, 2, ...)
    mut k = chunk_len
    while k > 0_u64
      k -= 1_u64
      @free_list.push!((base_slot + k).to_u32)
    end
    Ok(Unit)
  end

  def validate_handle(h: handle.HeliosHandle) -> Result[SlabCoords, SlabError]
    if h.null?
      return Err(SlabError::NullHandle)
    end
    actual_ty = h.type_tag_raw
    exp_ty = handle.handle_type_to_u8(@expected_type)
    if actual_ty != exp_ty
      return Err(SlabError::TypeMismatch(exp_ty, actual_ty))
    end
    actual_dev = h.device_slot
    if actual_dev != @device_slot
      return Err(SlabError::DeviceMismatch(@device_slot, actual_dev))
    end
    slot = h.slot_index
    slot_u64 = slot.to_u64
    if slot_u64 >= @total_slots
      return Err(SlabError::InvalidSlot(slot))
    end
    c_idx = slab_chunk_index(slot_u64)
    l_idx = slab_local_index(slot_u64)
    Ok(SlabCoords.new(chunk_idx: c_idx, local_idx: l_idx, gen: h.generation))
  end

  pub def insert!(val: T) -> Result[handle.HeliosHandle, SlabError]
    if !slab_can_allocate?(@live_count, @max_cap)
      return Err(SlabError::CapExceeded(@max_cap))
    end
    if @free_list.empty?
      try grow_chunk!
    end
    if @free_list.empty?
      return Err(SlabError::CapExceeded(@max_cap))
    end
    slot_u32 = @free_list[@free_list.size - 1]
    _ = @free_list.pop!
    slot_u64 = slot_u32.to_u64
    c_idx = slab_chunk_index(slot_u64)
    l_idx = slab_local_index(slot_u64)
    gen = @chunks[c_idx][l_idx].generation
    @chunks[c_idx][l_idx].state = SLOT_LIVE
    @chunks[c_idx][l_idx].value = Some(val.clone)
    @live_count = slab_next_live_after_insert(@live_count, @max_cap)
    match handle.HeliosHandle.pack(@expected_type, @device_slot, gen, slot_u32)
      when Some(packed) then Ok(packed)
      when None then Err(SlabError::InvalidSlot(slot_u32))
    end
  end

  pub def contains?(h: handle.HeliosHandle) -> Bool
    match validate_handle(h)
      when Err(_) then false
      when Ok(coords)
        c_idx = coords.chunk_idx
        l_idx = coords.local_idx
        gen = coords.gen
        @chunks[c_idx][l_idx].state == SLOT_LIVE && @chunks[c_idx][l_idx].generation == gen
    end
  end

  pub def get_clone(h: handle.HeliosHandle) -> Result[T, SlabError]
    coords = try validate_handle(h)
    c_idx = coords.chunk_idx
    l_idx = coords.local_idx
    gen = coords.gen
    st = @chunks[c_idx][l_idx].state
    cur_gen = @chunks[c_idx][l_idx].generation
    if st == SLOT_POISONED
      return Err(SlabError::Poisoned(h.slot_index))
    end
    if st != SLOT_LIVE || cur_gen != gen
      return Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    match @chunks[c_idx][l_idx].value
      when Some(v) then Ok(v.clone)
      when None then Err(SlabError::StaleGeneration(cur_gen, gen))
    end
  end

  pub def replace!(h: handle.HeliosHandle, val: T) -> Result[T, SlabError]
    coords = try validate_handle(h)
    c_idx = coords.chunk_idx
    l_idx = coords.local_idx
    gen = coords.gen
    st = @chunks[c_idx][l_idx].state
    cur_gen = @chunks[c_idx][l_idx].generation
    if st == SLOT_POISONED
      return Err(SlabError::Poisoned(h.slot_index))
    end
    if st != SLOT_LIVE || cur_gen != gen
      return Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    old_res: Result[T, SlabError] = match @chunks[c_idx][l_idx].value
      when Some(old_v) then Ok(old_v.clone)
      when None then Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    @chunks[c_idx][l_idx].value = Some(val.clone)
    old_res
  end

  pub def remove!(h: handle.HeliosHandle) -> Result[T, SlabError]
    coords = try validate_handle(h)
    c_idx = coords.chunk_idx
    l_idx = coords.local_idx
    gen = coords.gen
    st = @chunks[c_idx][l_idx].state
    cur_gen = @chunks[c_idx][l_idx].generation
    if st == SLOT_POISONED
      return Err(SlabError::Poisoned(h.slot_index))
    end
    if st != SLOT_LIVE || cur_gen != gen
      return Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    old_res: Result[T, SlabError] = match @chunks[c_idx][l_idx].value
      when Some(v) then Ok(v.clone)
      when None then Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    @chunks[c_idx][l_idx].value = None
    @chunks[c_idx][l_idx].state = SLOT_EMPTY
    @chunks[c_idx][l_idx].generation = slab_advance_generation(cur_gen)
    @live_count = slab_next_live_after_remove(@live_count)
    @free_list.push!(h.slot_index)
    old_res
  end

  # Poisons a live handle: removes its value and advances generation WITHOUT returning
  # the slot to `free_list`, ensuring future accesses fail with `SlabError::Poisoned`.
  pub def poison!(h: handle.HeliosHandle) -> Result[T, SlabError]
    coords = try validate_handle(h)
    c_idx = coords.chunk_idx
    l_idx = coords.local_idx
    gen = coords.gen
    st = @chunks[c_idx][l_idx].state
    cur_gen = @chunks[c_idx][l_idx].generation
    if st == SLOT_POISONED
      return Err(SlabError::Poisoned(h.slot_index))
    end
    if st != SLOT_LIVE || cur_gen != gen
      return Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    old_res: Result[T, SlabError] = match @chunks[c_idx][l_idx].value
      when Some(v) then Ok(v.clone)
      when None then Err(SlabError::StaleGeneration(cur_gen, gen))
    end
    @chunks[c_idx][l_idx].value = None
    @chunks[c_idx][l_idx].state = SLOT_POISONED
    @chunks[c_idx][l_idx].generation = slab_advance_generation(cur_gen)
    @live_count = slab_next_live_after_remove(@live_count)
    @poisoned_count += 1_u64
    old_res
  end

  # Deterministically drains every live entry (used on VkDevice/session teardown).
  pub def drain_live! -> Array[SlabEntry[T]]
    mut out = Array[SlabEntry[T]].with_capacity(@live_count)
    for c_idx in 0_u64...@chunks.size.to_u64
      for l_idx in 0_u64...@chunks[c_idx].size.to_u64
        if @chunks[c_idx][l_idx].state == SLOT_LIVE
          gen = @chunks[c_idx][l_idx].generation
          slot_u32 = slab_slot_from_coords(c_idx, l_idx).to_u32
          h_opt = handle.HeliosHandle.pack(@expected_type, @device_slot, gen, slot_u32)
          match @chunks[c_idx][l_idx].value
            when Some(v)
              match h_opt
                when Some(h) then out.push!(SlabEntry[T].new(handle: h, value: v.clone))
                when None then ()
              end
            when None then ()
          end
          @chunks[c_idx][l_idx].value = None
          @chunks[c_idx][l_idx].state = SLOT_EMPTY
          @chunks[c_idx][l_idx].generation = slab_advance_generation(gen)
          @free_list.push!(slot_u32)
        end
      end
    end
    @live_count = 0_u64
    out
  end
end
