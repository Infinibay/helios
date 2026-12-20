//! Client-side `COHERENT_SHM` dynamic `16..=64 MiB` super-slab buddy + alignment-clamped
//! Tier 2 sub-page slab allocator (with `consumed_cmd_seq` quarantine) and transparent
//! dirty-range shadow-buffer fallback (Spec 03 §2).

use helios_proto::handle::HeliosHandle;
use std::collections::{HashMap, VecDeque};

pub const SLAB_GRANULARITY: u64 = 4096;
pub const MIN_SUPER_SLAB_SIZE: u64 = 16 * 1024 * 1024;
pub const MAX_SUPER_SLAB_SIZE: u64 = 64 * 1024 * 1024;

/// Computes the canonical `COHERENT_SHM` `super_slab_size` (`16..=64 MiB`, power-of-two)
/// and count for a given `coherent_heap_size` (Spec 03 §2.1.1 & `00-SPEC-REVIEW-SIGN-OFF.md` §2.4).
/// Returns `(0, 0)` if `coherent_heap_size < 16 MiB` (disabling `COHERENT_SHM` cleanly).
pub fn compute_super_slab_geometry(coherent_heap_size: u64) -> (u64, u32) {
    if coherent_heap_size < MIN_SUPER_SLAB_SIZE {
        return (0, 0);
    }
    let largest_pow2 = 1u64 << (63 - coherent_heap_size.leading_zeros());
    let slab_size = largest_pow2.clamp(MIN_SUPER_SLAB_SIZE, MAX_SUPER_SLAB_SIZE);
    let count = (coherent_heap_size / slab_size) as u32;
    (slab_size, count)
}

/// Computes the Tier 2 sub-page minimum slot size clamped to driver alignment constraints
/// (preventing `VUID-vkBindBufferMemory-memoryOffset-01036`, Spec 03 §2.2).
/// Returns `None` if Tier 2 must be disabled (`min_slot >= SLAB_GRANULARITY`).
pub fn compute_tier2_min_slot(
    max_coherent_buffer_alignment: u64,
    min_memory_map_alignment: u64,
) -> Option<u64> {
    let raw = 256u64
        .max(max_coherent_buffer_alignment)
        .max(min_memory_map_alignment);
    let pow2 = raw.checked_next_power_of_two()?;
    if pow2 >= SLAB_GRANULARITY {
        None
    } else {
        Some(pow2)
    }
}

/// One power-of-two buddy allocator governing a single `super_slab_size` (`16..=64 MiB`) slab.
#[derive(Debug)]
struct SuperSlabBuddy {
    slab_id: u16,
    slab_size: u64,
    max_order: usize,
    /// `free_lists[order]` holds byte offsets within this super-slab for blocks of size `4096 << order`.
    free_lists: Vec<Vec<u64>>,
}

impl SuperSlabBuddy {
    fn new(slab_id: u16, slab_size: u64) -> Self {
        debug_assert!(slab_size.is_power_of_two() && slab_size >= SLAB_GRANULARITY);
        let max_order = (slab_size / SLAB_GRANULARITY).trailing_zeros() as usize;
        let mut free_lists = vec![Vec::new(); max_order + 1];
        free_lists[max_order].push(0);
        Self {
            slab_id,
            slab_size,
            max_order,
            free_lists,
        }
    }

    fn order_for_size(&self, size: u64) -> Option<usize> {
        let pages = size.max(SLAB_GRANULARITY).div_ceil(SLAB_GRANULARITY);
        let order = pages.next_power_of_two().trailing_zeros() as usize;
        if order <= self.max_order {
            Some(order)
        } else {
            None
        }
    }

    fn alloc(&mut self, size: u64) -> Option<(u64, usize)> {
        let target = self.order_for_size(size)?;
        let mut found = None;
        for (o, list) in self
            .free_lists
            .iter()
            .enumerate()
            .take(self.max_order + 1)
            .skip(target)
        {
            if !list.is_empty() {
                found = Some(o);
                break;
            }
        }
        let mut cur = found?;
        let offset = self.free_lists[cur].pop()?;
        while cur > target {
            cur -= 1;
            let buddy_offset = offset + (SLAB_GRANULARITY << cur);
            self.free_lists[cur].push(buddy_offset);
        }
        Some((offset, target))
    }

    fn free(&mut self, mut offset: u64, mut order: usize) {
        debug_assert!(offset < self.slab_size);
        while order < self.max_order {
            let block_size = SLAB_GRANULARITY << order;
            let buddy = offset ^ block_size;
            if let Some(pos) = self.free_lists[order].iter().position(|&x| x == buddy) {
                self.free_lists[order].swap_remove(pos);
                offset = offset.min(buddy);
                order += 1;
            } else {
                break;
            }
        }
        self.free_lists[order].push(offset);
    }

    #[cfg(test)]
    fn is_fully_coalesced(&self) -> bool {
        self.free_lists[self.max_order].len() == 1
            && self.free_lists[self.max_order][0] == 0
            && self.free_lists[..self.max_order]
                .iter()
                .all(|l| l.is_empty())
    }
}

/// One 4 KiB page carved into fixed-size Tier 2 sub-page slots (`min_slot..=2048 B`).
#[derive(Debug)]
struct SubPageBin {
    slab_id: u16,
    page_offset: u64,
    slot_size: u64,
    total_slots: u16,
    free_slots: Vec<u16>,
}

impl SubPageBin {
    fn new(slab_id: u16, page_offset: u64, slot_size: u64) -> Self {
        let total_slots = (SLAB_GRANULARITY / slot_size) as u16;
        let free_slots = (0..total_slots).rev().collect();
        Self {
            slab_id,
            page_offset,
            slot_size,
            total_slots,
            free_slots,
        }
    }

    fn alloc_slot(&mut self) -> Option<(u16, u64)> {
        let idx = self.free_slots.pop()?;
        Some((idx, self.page_offset + (idx as u64) * self.slot_size))
    }

    fn free_slot(&mut self, idx: u16) -> bool {
        self.free_slots.push(idx);
        self.free_slots.len() == self.total_slots as usize
    }
}

#[derive(Clone, Copy, Debug)]
enum ShmBlockKind {
    Buddy {
        slab_id: u16,
        offset: u64,
        order: usize,
    },
    SubPage {
        slab_id: u16,
        page_offset: u64,
        slot_size: u64,
        slot_idx: u16,
    },
}

/// A live guest `VkDeviceMemory` allocation record (either zero-copy `COHERENT_SHM` or host VRAM/shadow).
#[derive(Debug)]
enum GuestMemoryBacking {
    CoherentShm {
        heap_offset: u64,
        size: u64,
        block: ShmBlockKind,
        mapped: bool,
    },
    HostShadow {
        size: u64,
        host_visible: bool,
        storage_writable: bool,
        pending_gpu_readback: bool,
        shadow: Option<Box<[u8]>>,
        mapped_offset: u64,
        mapped_size: u64,
    },
}

/// Manages all guest `COHERENT_SHM` buddy/sub-page allocations (with `consumed_cmd_seq`
/// quarantine) plus transparent shadow-buffer fallback for non-SHM `HOST_VISIBLE` allocations.
pub struct GuestMemoryManager {
    heap_base: *mut u8,
    heap_len: usize,
    super_slab_size: u64,
    slab_id_base: u16,
    coherent_shm_active: bool,
    coherent_memory_type_index: u32,
    tier2_min_slot: Option<u64>,
    buddies: Vec<SuperSlabBuddy>,
    /// Keyed by `slot_size` (`256`, `512`, `1024`, `2048`).
    sub_bins: HashMap<u64, Vec<SubPageBin>>,
    quarantine_by_queue: HashMap<u16, VecDeque<(ShmBlockKind, u64)>>, // queue -> (block, destroy_seq)
    allocations: HashMap<u64, GuestMemoryBacking>,
}

// SAFETY: `GuestMemoryManager` is always accessed behind a `Mutex` on `IcdDeviceInner`;
// `heap_base` stays valid for the lifetime of the `ShmGuestSession` held by the same device.
unsafe impl Send for GuestMemoryManager {}

impl GuestMemoryManager {
    pub fn new(
        heap_raw: Option<(*mut u8, usize)>,
        coherent_shm_active: bool,
        coherent_memory_type_index: u32,
        requested_slab_size: u64,
        requested_slab_count: u32,
        max_coherent_buffer_alignment: u64,
        min_memory_map_alignment: u64,
    ) -> Self {
        Self::new_with_slab_base(
            heap_raw,
            coherent_shm_active,
            coherent_memory_type_index,
            requested_slab_size,
            0,
            requested_slab_count,
            max_coherent_buffer_alignment,
            min_memory_map_alignment,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_slab_base(
        heap_raw: Option<(*mut u8, usize)>,
        coherent_shm_active: bool,
        coherent_memory_type_index: u32,
        requested_slab_size: u64,
        slab_id_base: u16,
        requested_slab_count: u32,
        max_coherent_buffer_alignment: u64,
        min_memory_map_alignment: u64,
    ) -> Self {
        let (heap_base, heap_len) = heap_raw.unwrap_or((core::ptr::null_mut(), 0));
        let (slab_size, slab_count, eff_base) =
            if coherent_shm_active && !heap_base.is_null() && heap_len > 0 {
                if requested_slab_size >= MIN_SUPER_SLAB_SIZE
                    && requested_slab_size.is_power_of_two()
                    && requested_slab_count > 0
                    && requested_slab_size
                        .saturating_mul((slab_id_base as u64).saturating_add(requested_slab_count as u64))
                        <= heap_len as u64
                {
                    (requested_slab_size, requested_slab_count, slab_id_base)
                } else if slab_id_base == 0 {
                    let (sz, cnt) = compute_super_slab_geometry(heap_len as u64);
                    (sz, cnt, 0)
                } else {
                    (0, 0, slab_id_base)
                }
            } else {
                (0, 0, slab_id_base)
            };

        let active = slab_size > 0 && slab_count > 0;
        let buddies = if active {
            (0..slab_count as u16)
                .map(|i| SuperSlabBuddy::new(eff_base.saturating_add(i), slab_size))
                .collect()
        } else {
            Vec::new()
        };

        let tier2_min_slot = if active {
            compute_tier2_min_slot(max_coherent_buffer_alignment, min_memory_map_alignment)
        } else {
            None
        };

        Self {
            heap_base,
            heap_len,
            super_slab_size: slab_size,
            slab_id_base: eff_base,
            coherent_shm_active: active,
            coherent_memory_type_index,
            tier2_min_slot,
            buddies,
            sub_bins: HashMap::new(),
            quarantine_by_queue: HashMap::new(),
            allocations: HashMap::new(),
        }
    }

    #[inline]
    pub fn is_coherent_shm_active(&self) -> bool {
        self.coherent_shm_active
    }

    #[inline]
    pub fn coherent_memory_type_index(&self) -> u32 {
        self.coherent_memory_type_index
    }

    #[inline]
    pub fn super_slab_size(&self) -> u64 {
        self.super_slab_size
    }

    #[inline]
    pub fn tier2_min_slot(&self) -> Option<u64> {
        self.tier2_min_slot
    }

    fn drain_quarantine(&mut self, mut consumed_fn: impl FnMut(u16) -> u64) {
        let mut ready = Vec::new();
        self.quarantine_by_queue.retain(|&q, deque| {
            let consumed = consumed_fn(q);
            while let Some(&(block, destroy_seq)) = deque.front() {
                if consumed >= destroy_seq {
                    deque.pop_front();
                    ready.push(block);
                } else {
                    break;
                }
            }
            !deque.is_empty()
        });
        for block in ready {
            self.release_block_now(block);
        }
    }

    fn release_block_now(&mut self, block: ShmBlockKind) {
        match block {
            ShmBlockKind::Buddy {
                slab_id,
                offset,
                order,
            } => {
                if let Some(idx) = slab_id.checked_sub(self.slab_id_base) {
                    if let Some(b) = self.buddies.get_mut(idx as usize) {
                        b.free(offset, order);
                    }
                }
            }
            ShmBlockKind::SubPage {
                slab_id,
                page_offset,
                slot_size,
                slot_idx,
            } => {
                let mut recycle_page = false;
                if let Some(bins) = self.sub_bins.get_mut(&slot_size) {
                    if let Some(pos) = bins
                        .iter()
                        .position(|b| b.slab_id == slab_id && b.page_offset == page_offset)
                    {
                        if bins[pos].free_slot(slot_idx) {
                            bins.swap_remove(pos);
                            recycle_page = true;
                        }
                    }
                }
                if recycle_page {
                    if let Some(idx) = slab_id.checked_sub(self.slab_id_base) {
                        if let Some(b) = self.buddies.get_mut(idx as usize) {
                            b.free(page_offset, 0);
                        }
                    }
                }
            }
        }
    }

    /// Attempts to allocate `size` bytes from `COHERENT_SHM`. Returns `(super_slab_id, slab_offset)`
    /// on success and records the allocation under `handle`.
    pub fn try_alloc_shm(
        &mut self,
        handle: HeliosHandle,
        size: u64,
        consumed_fn: impl FnMut(u16) -> u64,
    ) -> Option<(u16, u64)> {
        if !self.coherent_shm_active || size == 0 || size > self.super_slab_size {
            return None;
        }
        self.drain_quarantine(consumed_fn);

        // Tier 2 sub-page slab fast path for small allocations (`<= 2048 B`).
        if let Some(min_slot) = self.tier2_min_slot {
            if size <= SLAB_GRANULARITY / 2 {
                let slot_size = size.max(min_slot).next_power_of_two();
                if slot_size < SLAB_GRANULARITY {
                    let bins = self.sub_bins.entry(slot_size).or_default();
                    for bin in bins.iter_mut() {
                        if let Some((slot_idx, slab_offset)) = bin.alloc_slot() {
                            let slab_id = bin.slab_id;
                            let heap_offset = (slab_id as u64) * self.super_slab_size + slab_offset;
                            self.allocations.insert(
                                handle.raw(),
                                GuestMemoryBacking::CoherentShm {
                                    heap_offset,
                                    size,
                                    block: ShmBlockKind::SubPage {
                                        slab_id,
                                        page_offset: bin.page_offset,
                                        slot_size,
                                        slot_idx,
                                    },
                                    mapped: false,
                                },
                            );
                            return Some((slab_id, slab_offset));
                        }
                    }
                    // Carve a fresh 4 KiB page from any super-slab buddy.
                    for buddy in &mut self.buddies {
                        if let Some((page_offset, _)) = buddy.alloc(SLAB_GRANULARITY) {
                            let slab_id = buddy.slab_id;
                            let mut new_bin = SubPageBin::new(slab_id, page_offset, slot_size);
                            let (slot_idx, slab_offset) = new_bin.alloc_slot()?;
                            bins.push(new_bin);
                            let heap_offset = (slab_id as u64) * self.super_slab_size + slab_offset;
                            self.allocations.insert(
                                handle.raw(),
                                GuestMemoryBacking::CoherentShm {
                                    heap_offset,
                                    size,
                                    block: ShmBlockKind::SubPage {
                                        slab_id,
                                        page_offset,
                                        slot_size,
                                        slot_idx,
                                    },
                                    mapped: false,
                                },
                            );
                            return Some((slab_id, slab_offset));
                        }
                    }
                    return None;
                }
            }
        }

        // Tier 1 power-of-two buddy allocation (`4 KiB ..= super_slab_size`).
        for buddy in &mut self.buddies {
            if let Some((slab_offset, order)) = buddy.alloc(size) {
                let slab_id = buddy.slab_id;
                let heap_offset = (slab_id as u64) * self.super_slab_size + slab_offset;
                self.allocations.insert(
                    handle.raw(),
                    GuestMemoryBacking::CoherentShm {
                        heap_offset,
                        size,
                        block: ShmBlockKind::Buddy {
                            slab_id,
                            offset: slab_offset,
                            order,
                        },
                        mapped: false,
                    },
                );
                return Some((slab_id, slab_offset));
            }
        }
        None
    }

    /// Registers a non-SHM (host VRAM or shadow-buffered `HOST_VISIBLE`) allocation.
    pub fn register_host_alloc(
        &mut self,
        handle: HeliosHandle,
        size: u64,
        _memory_type_index: u32,
        host_visible: bool,
    ) {
        self.allocations.insert(
            handle.raw(),
            GuestMemoryBacking::HostShadow {
                size,
                host_visible,
                storage_writable: false,
                pending_gpu_readback: false,
                shadow: None,
                mapped_offset: 0,
                mapped_size: 0,
            },
        );
    }

    /// Maps `memory` at `[offset .. offset + size)` into guest CPU virtual memory.
    /// For `COHERENT_SHM`, returns a direct pointer into the `ivshmem` BAR2 mapping (zero copies!).
    pub fn map_memory(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
    ) -> Result<(*mut u8, bool), i32> {
        let Some(entry) = self.allocations.get_mut(&handle.raw()) else {
            return Err(ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw());
        };
        match entry {
            GuestMemoryBacking::CoherentShm {
                heap_offset,
                size: alloc_size,
                mapped,
                ..
            } => {
                let eff_size = if size == ash::vk::WHOLE_SIZE {
                    alloc_size.saturating_sub(offset)
                } else {
                    size
                };
                if offset
                    .checked_add(eff_size)
                    .is_none_or(|end| end > *alloc_size)
                {
                    return Err(ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw());
                }
                let ptr_off_u64 = heap_offset
                    .checked_add(offset)
                    .ok_or_else(|| ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw())?;
                let ptr_off = usize::try_from(ptr_off_u64)
                    .map_err(|_| ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw())?;
                let eff_len = usize::try_from(eff_size)
                    .map_err(|_| ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw())?;
                if ptr_off
                    .checked_add(eff_len)
                    .is_none_or(|end| end > self.heap_len)
                    || self.heap_base.is_null()
                {
                    return Err(ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw());
                }
                *mapped = true;
                // SAFETY: `ptr_off + eff_len <= self.heap_len` verified above against mapped BAR2.
                let ptr = unsafe { self.heap_base.add(ptr_off) };
                Ok((ptr, true))
            }
            GuestMemoryBacking::HostShadow {
                size: alloc_size,
                host_visible,
                shadow,
                mapped_offset,
                mapped_size,
                ..
            } => {
                if !*host_visible {
                    return Err(ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw());
                }
                let eff_size = if size == ash::vk::WHOLE_SIZE {
                    alloc_size.saturating_sub(offset)
                } else {
                    size
                };
                if offset
                    .checked_add(eff_size)
                    .is_none_or(|end| end > *alloc_size)
                {
                    return Err(ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw());
                }
                let alloc_usize = usize::try_from(*alloc_size)
                    .map_err(|_| ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw())?;
                let off_usize = usize::try_from(offset)
                    .map_err(|_| ash::vk::Result::ERROR_MEMORY_MAP_FAILED.as_raw())?;
                let buf = shadow.get_or_insert_with(|| vec![0u8; alloc_usize].into_boxed_slice());
                *mapped_offset = offset;
                *mapped_size = eff_size;
                // SAFETY: `off_usize <= alloc_usize == buf.len()` verified above.
                let ptr = unsafe { buf.as_mut_ptr().add(off_usize) };
                Ok((ptr, false))
            }
        }
    }

    /// Unmaps `memory`. Returns `Some((offset, bytes_to_flush))` if a shadow-mapped buffer needs flushing.
    pub fn unmap_memory(&mut self, handle: HeliosHandle) -> Option<(u64, Vec<u8>)> {
        let entry = self.allocations.get_mut(&handle.raw())?;
        match entry {
            GuestMemoryBacking::CoherentShm { mapped, .. } => {
                *mapped = false;
                None
            }
            GuestMemoryBacking::HostShadow {
                shadow,
                mapped_offset,
                mapped_size,
                ..
            } => {
                let off = *mapped_offset;
                let sz = *mapped_size;
                *mapped_offset = 0;
                *mapped_size = 0;
                if sz == 0 {
                    return None;
                }
                let start = usize::try_from(off).ok()?;
                let end = off.checked_add(sz).and_then(|e| usize::try_from(e).ok())?;
                let slice = shadow.as_ref()?.get(start..end)?;
                Some((off, slice.to_vec()))
            }
        }
    }

    /// Extracts dirty bytes for `vkFlushMappedMemoryRanges` on a shadow allocation.
    /// Returns `None` for `COHERENT_SHM` (already hardware-coherent -> 0 wire traffic!).
    pub fn read_shadow_range(
        &self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
    ) -> Option<(u64, Vec<u8>)> {
        match self.allocations.get(&handle.raw())? {
            GuestMemoryBacking::CoherentShm { .. } => None,
            GuestMemoryBacking::HostShadow {
                size: alloc_size,
                shadow,
                ..
            } => {
                let eff_size = if size == ash::vk::WHOLE_SIZE {
                    alloc_size.saturating_sub(offset)
                } else {
                    size
                };
                let start = usize::try_from(offset).ok()?;
                let end = offset
                    .checked_add(eff_size)
                    .and_then(|e| usize::try_from(e).ok())?;
                let slice = shadow.as_ref()?.get(start..end)?;
                Some((offset, slice.to_vec()))
            }
        }
    }

    /// Writes freshly invalidated host bytes into a shadow allocation (`vkInvalidateMappedMemoryRanges`).
    pub fn write_shadow_range(&mut self, handle: HeliosHandle, offset: u64, data: &[u8]) {
        if let Some(GuestMemoryBacking::HostShadow {
            shadow: Some(buf), ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            if let Some((start, end)) = usize::try_from(offset)
                .ok()
                .and_then(|s| s.checked_add(data.len()).map(|e| (s, e)))
            {
                if let Some(dst) = buf.get_mut(start..end) {
                    dst.copy_from_slice(data);
                }
            }
        }
    }

    /// Marks a `HostShadow` allocation as bound to a storage resource (`STORAGE_BUFFER` /
    /// `STORAGE_TEXEL_BUFFER` / `VkImage`) so compute dispatches can flag it for readback.
    pub fn mark_storage_writable(&mut self, handle: HeliosHandle) {
        if let Some(GuestMemoryBacking::HostShadow {
            storage_writable, ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            *storage_writable = true;
        }
    }

    /// Flags a `HostShadow` allocation as having a pending GPU write from a submitted transfer
    /// (`vkCmdCopyImageToBuffer`, `vkCmdCopyBuffer`, `vkCmdFillBuffer`).
    pub fn mark_pending_gpu_readback(&mut self, handle: HeliosHandle) {
        if let Some(GuestMemoryBacking::HostShadow {
            host_visible: true,
            pending_gpu_readback,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            *pending_gpu_readback = true;
        }
    }

    /// Flags all storage-writable `HostShadow` allocations as having a pending GPU write
    /// when a command buffer containing a compute dispatch is submitted.
    pub fn mark_storage_shadows_pending_readback(&mut self) {
        for backing in self.allocations.values_mut() {
            if let GuestMemoryBacking::HostShadow {
                host_visible: true,
                storage_writable: true,
                pending_gpu_readback,
                ..
            } = backing
            {
                *pending_gpu_readback = true;
            }
        }
    }

    /// If `handle` is a mapped `HostShadow` with a pending GPU write, returns `(mapped_offset, mapped_size)`
    /// so `vkMapMemory` pulls fresh host data. Only clears `pending_gpu_readback` when the full
    /// allocation was mapped (`mapped_offset == 0 && mapped_size >= size`) so subsequent maps of
    /// sibling sub-ranges never miss their GPU readback!
    pub fn take_shadow_readback_on_map(&mut self, handle: HeliosHandle) -> Option<(u64, u64)> {
        match self.allocations.get_mut(&handle.raw())? {
            GuestMemoryBacking::CoherentShm { .. } => None,
            GuestMemoryBacking::HostShadow {
                size,
                pending_gpu_readback,
                mapped_offset,
                mapped_size,
                ..
            } if *pending_gpu_readback && *mapped_size > 0 => {
                if *mapped_offset == 0 && *mapped_size >= *size {
                    *pending_gpu_readback = false;
                }
                Some((*mapped_offset, *mapped_size))
            }
            GuestMemoryBacking::HostShadow { .. } => None,
        }
    }

    /// Takes all currently-mapped `HostShadow` ranges with pending GPU writes, clearing each
    /// pending flag when the full allocation is covered so upload-only uniform/vertex buffers
    /// are NEVER overwritten with stale host data and partial maps don't lose unread sub-ranges.
    pub fn take_pending_gpu_readback_shadows(&mut self) -> Vec<(HeliosHandle, u64, u64)> {
        let mut out = Vec::new();
        for (&raw_handle, backing) in &mut self.allocations {
            if let GuestMemoryBacking::HostShadow {
                size,
                pending_gpu_readback,
                shadow: Some(_),
                mapped_offset,
                mapped_size,
                ..
            } = backing
            {
                if *pending_gpu_readback && *mapped_size > 0 {
                    if *mapped_offset == 0 && *mapped_size >= *size {
                        *pending_gpu_readback = false;
                    }
                    out.push((HeliosHandle(raw_handle), *mapped_offset, *mapped_size));
                }
            }
        }
        out
    }

    /// Collects all currently mapped `HostShadow` ranges so persistent `HOST_COHERENT` mappings
    /// (which may never call `vkFlushMappedMemoryRanges` or `vkUnmapMemory`) are synchronized
    /// to the host before `vkQueueSubmit` / `vkQueueSubmit2` (H8 fix).
    ///
    /// Skips allocations with `pending_gpu_readback == true` so stale CPU shadow buffers NEVER
    /// overwrite fresh GPU-written transfer/compute output buffers before readback completes!
    pub fn flush_all_mapped_shadows(&self) -> Vec<(HeliosHandle, u64, Vec<u8>)> {
        let mut out = Vec::new();
        for (&raw_handle, backing) in &self.allocations {
            if let GuestMemoryBacking::HostShadow {
                pending_gpu_readback: false,
                shadow: Some(buf),
                mapped_offset,
                mapped_size,
                ..
            } = backing
            {
                if *mapped_size > 0 {
                    if let (Ok(start), Some(end)) = (
                        usize::try_from(*mapped_offset),
                        mapped_offset
                            .checked_add(*mapped_size)
                            .and_then(|e| usize::try_from(e).ok()),
                    ) {
                        if let Some(slice) = buf.get(start..end) {
                            out.push((HeliosHandle(raw_handle), *mapped_offset, slice.to_vec()));
                        }
                    }
                }
            }
        }
        out
    }

    /// Returns a validated raw read pointer into a `COHERENT_SHM` allocation for `[offset..offset+len)`
    /// after an `Acquire` memory fence, without ever forming `&[u8]` over `MAP_SHARED`.
    ///
    /// # Safety
    /// Caller must ensure host GPU writes to `[offset .. offset + len)` have completed and must
    /// not dereference the returned pointer after releasing the lock on `GuestMemoryManager`.
    pub unsafe fn coherent_shm_read_ptr(
        &self,
        handle: HeliosHandle,
        offset: u64,
        len: usize,
    ) -> Option<*const u8> {
        let Some(GuestMemoryBacking::CoherentShm {
            heap_offset,
            size: alloc_size,
            ..
        }) = self.allocations.get(&handle.raw())
        else {
            return None;
        };
        if offset.checked_add(len as u64).is_none_or(|end| end > *alloc_size) {
            return None;
        }
        let start = heap_offset.checked_add(offset)?;
        let start_usize = usize::try_from(start).ok()?;
        if start_usize.checked_add(len).is_none_or(|end| end > self.heap_len)
            || self.heap_base.is_null()
        {
            return None;
        }
        core::sync::atomic::fence(core::sync::atomic::Ordering::Acquire);
        // SAFETY: Bounds `[start_usize .. start_usize + len)` verified against `self.heap_len`.
        Some(unsafe { self.heap_base.add(start_usize) as *const u8 })
    }

    /// Copies bytes out of a `COHERENT_SHM` allocation into a guest-private buffer using a
    /// fenced SIMD `copy_nonoverlapping` raw-pointer transfer (never forms `&[u8]` over `MAP_SHARED`).
    ///
    /// # Safety
    /// Caller must ensure host GPU writes to `[offset .. offset + dst.len())` have completed.
    pub unsafe fn copy_from_coherent_shm(
        &self,
        handle: HeliosHandle,
        offset: u64,
        dst: &mut [u8],
    ) -> bool {
        let len = dst.len();
        // SAFETY: Caller guarantees host GPU writes completed; `coherent_shm_read_ptr` validates bounds & fences.
        let Some(src) = (unsafe { self.coherent_shm_read_ptr(handle, offset, len) }) else {
            return false;
        };
        if len > 0 {
            // SAFETY: Validated non-overlapping SHM `src` and private `dst` of `len` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), len);
            }
        }
        true
    }

    /// Frees `handle`, placing `COHERENT_SHM` blocks in `consumed_cmd_seq` quarantine before reuse.
    pub fn free_memory(
        &mut self,
        handle: HeliosHandle,
        origin_queue: u16,
        destroy_seq: u64,
    ) -> bool {
        let Some(entry) = self.allocations.remove(&handle.raw()) else {
            return false;
        };
        if let GuestMemoryBacking::CoherentShm { block, .. } = entry {
            self.quarantine_by_queue
                .entry(origin_queue)
                .or_default()
                .push_back((block, destroy_seq));
        }
        true
    }

    #[cfg(test)]
    pub fn is_fully_coalesced(&self) -> bool {
        self.quarantine_by_queue.is_empty()
            && self.sub_bins.values().all(|v| v.is_empty())
            && self.buddies.iter().all(|b| b.is_fully_coalesced())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_proto::handle::HandleType;

    #[test]
    fn super_slab_geometry_handles_64m_and_256m_shm() {
        // 36 MiB heap inside a 64 MiB SHM -> 1 x 32 MiB slab (fixes Spec 03 F5!)
        assert_eq!(compute_super_slab_geometry(36 * 1024 * 1024), (32 * 1024 * 1024, 1));
        // 24 MiB heap -> 1 x 16 MiB slab
        assert_eq!(compute_super_slab_geometry(24 * 1024 * 1024), (16 * 1024 * 1024, 1));
        // 228 MiB heap inside a 256 MiB SHM -> 3 x 64 MiB slabs
        assert_eq!(compute_super_slab_geometry(228 * 1024 * 1024), (64 * 1024 * 1024, 3));
        // < 16 MiB disables COHERENT_SHM cleanly
        assert_eq!(compute_super_slab_geometry(8 * 1024 * 1024), (0, 0));
    }

    #[test]
    fn tier2_alignment_clamping_respects_driver_limits() {
        assert_eq!(compute_tier2_min_slot(64, 64), Some(256));
        assert_eq!(compute_tier2_min_slot(512, 64), Some(512));
        assert_eq!(compute_tier2_min_slot(4096, 64), None);
    }

    #[test]
    fn buddy_and_subpage_alloc_quarantine_and_coalesce() {
        let mut backing = vec![0u8; 32 * 1024 * 1024];
        let mut mgr = GuestMemoryManager::new(
            Some((backing.as_mut_ptr(), backing.len())),
            true,
            0,
            16 * 1024 * 1024,
            2,
            256,
            64,
        );
        assert!(mgr.is_coherent_shm_active());
        assert_eq!(mgr.tier2_min_slot(), Some(256));

        let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 0);
        let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 1);
        let h3 = HeliosHandle::pack(HandleType::DeviceMemory, 0, 1, 2);

        // Sub-page allocations (Tier 2)
        let (s1, o1) = mgr.try_alloc_shm(h1, 128, |_| 0).unwrap();
        let (s2, o2) = mgr.try_alloc_shm(h2, 200, |_| 0).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(o1, 0);
        assert_eq!(o2, 256);

        // Map & write directly into COHERENT_SHM
        let (ptr, is_shm) = mgr.map_memory(h1, 0, 128).unwrap();
        assert!(is_shm);
        // SAFETY: `ptr` points to 128 valid bytes inside `backing`.
        unsafe { core::ptr::write_bytes(ptr, 0xAB, 128) };
        assert_eq!(backing[0], 0xAB);

        // Buddy allocation (Tier 1: 8 MiB)
        let (s3, o3) = mgr.try_alloc_shm(h3, 8 * 1024 * 1024, |_| 0).unwrap();
        assert_eq!(s3, 0);
        assert_eq!(o3, 8 * 1024 * 1024);

        // Free all at destroy_seq = 50 -> quarantined until consumed >= 50
        assert!(mgr.free_memory(h1, 0, 50));
        assert!(mgr.free_memory(h2, 0, 50));
        assert!(mgr.free_memory(h3, 0, 50));
        assert!(!mgr.is_fully_coalesced());

        // Drain quarantine with consumed_seq = 50 -> full coalescing back to 2 x 16 MiB
        mgr.drain_quarantine(|_| 50);
        assert!(mgr.is_fully_coalesced());
    }

    #[test]
    fn volatile_shm_read_and_persistent_shadow_flush() {
        let mut backing = vec![0u8; 16 * 1024 * 1024];
        let mut mgr = GuestMemoryManager::new(
            Some((backing.as_mut_ptr(), backing.len())),
            true,
            1,
            16 * 1024 * 1024,
            1,
            256,
            64,
        );
        let h_shm = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let (_, _) = mgr.try_alloc_shm(h_shm, 64, |_| 0).unwrap();
        let (ptr, is_shm) = mgr.map_memory(h_shm, 0, 64).unwrap();
        assert!(is_shm);
        // SAFETY: `ptr` points into `backing[0..64]`.
        unsafe {
            for i in 0..64usize {
                core::ptr::write_volatile(ptr.add(i), (i as u8).wrapping_mul(3));
            }
        }
        let mut copy = vec![0u8; 64];
        // SAFETY: Test-local buffer writes completed above.
        assert!(unsafe { mgr.copy_from_coherent_shm(h_shm, 0, &mut copy) });
        for (i, &b) in copy.iter().enumerate() {
            assert_eq!(b, (i as u8).wrapping_mul(3));
        }

        // Persistent HostShadow mapping flushes without calling vkUnmapMemory
        let h_shadow = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
        mgr.register_host_alloc(h_shadow, 128, 2, true);
        let (sptr, is_shm2) = mgr.map_memory(h_shadow, 16, 32).unwrap();
        assert!(!is_shm2);
        // SAFETY: `sptr` points to 32 valid bytes in the shadow buffer.
        unsafe { core::ptr::write_bytes(sptr, 0x5A, 32) };
        let flushes = mgr.flush_all_mapped_shadows();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].0, h_shadow);
        assert_eq!(flushes[0].1, 16);
        assert_eq!(flushes[0].2, vec![0x5Au8; 32]);
    }

    #[test]
    fn brokered_nonzero_slab_base_preserves_global_slab_id_and_heap_offset() {
        const SLAB_SZ: usize = 16 * 1024 * 1024;
        let mut backing = vec![0u8; 3 * SLAB_SZ];
        let mut mgr = GuestMemoryManager::new_with_slab_base(
            Some((backing.as_mut_ptr(), backing.len())),
            true,
            1,
            SLAB_SZ as u64,
            1, // leased super-slab #1 out of 0..3
            1,
            256,
            64,
        );
        assert!(mgr.is_coherent_shm_active());
        let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let (slab_id, offset) = mgr.try_alloc_shm(h1, 256, |_| 0).unwrap();
        assert_eq!(slab_id, 1);
        assert_eq!(offset, 0);

        let (ptr, is_shm) = mgr.map_memory(h1, 0, 256).unwrap();
        assert!(is_shm);
        // SAFETY: `ptr` points into super-slab 1 (`backing[SLAB_SZ..SLAB_SZ + 256]`).
        unsafe { core::ptr::write_bytes(ptr, 0xCC, 256) };
        assert_eq!(backing[0], 0);
        assert_eq!(backing[SLAB_SZ], 0xCC);
        assert_eq!(backing[SLAB_SZ + 255], 0xCC);

        assert!(mgr.free_memory(h1, 0, 10));
        mgr.drain_quarantine(|_| 10);
        assert!(mgr.is_fully_coalesced());
    }

    #[test]
    fn shadow_flush_does_not_clobber_pending_gpu_readback_buffer() {
        let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
        let h_ubo = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let h_gpu_out = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 1);
        mgr.register_host_alloc(h_ubo, 64, 0, true);
        mgr.register_host_alloc(h_gpu_out, 64, 0, true);
        let _ = mgr.map_memory(h_ubo, 0, 64).unwrap();
        let _ = mgr.map_memory(h_gpu_out, 0, 64).unwrap();

        // Mark `h_gpu_out` as having pending GPU-written results waiting for readback.
        mgr.mark_pending_gpu_readback(h_gpu_out);

        // `flush_all_mapped_shadows` must flush `h_ubo` but skip `h_gpu_out` so stale CPU
        // bytes never overwrite GPU-produced output on the host!
        let flushes = mgr.flush_all_mapped_shadows();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].0, h_ubo);

        // Pending GPU readback list still returns `h_gpu_out`.
        let readbacks = mgr.take_pending_gpu_readback_shadows();
        assert_eq!(readbacks.len(), 1);
        assert_eq!(readbacks[0].0, h_gpu_out);
    }
}
