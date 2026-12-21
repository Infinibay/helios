//! Per-device guest memory backing (`CoherentShm` + `HostShadow`) and dirty-block tracking.

use super::buddy::{SharedShmPool, ShmBlockKind};
use super::*;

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
        /// Sorted, coalesced `[start, end)` byte ranges bound to storage-writable resources
        /// (`STORAGE_BUFFER` / `STORAGE_TEXEL_BUFFER` / `VkImage`).
        storage_writable_ranges: Vec<(u64, u64)>,
        /// Sorted, coalesced `[start, end)` byte ranges targeted by a submitted GPU transfer,
        /// query copy, or compute dispatch awaiting host->guest shadow readback.
        pending_readback_ranges: Vec<(u64, u64)>,
        shadow: Option<Box<[u8]>>,
        /// 4 KiB page hashes for zero-waste dirty-range synchronization.
        page_hashes: Vec<u64>,
        /// For small `<= 64 KiB` buffers, flush once on first submit even if written all-zeros.
        initial_flush_pending: bool,
        mapped_offset: u64,
        mapped_size: u64,
    },
}

/// Manages all guest `COHERENT_SHM` buddy/sub-page allocations (backed by a process-shared
/// `SharedShmPool` with `consumed_cmd_seq` quarantine) plus page-granular dirty-range shadow
/// fallback for non-SHM `HOST_VISIBLE` allocations.
pub struct GuestMemoryManager {
    heap_base: *mut u8,
    heap_len: usize,
    super_slab_size: u64,
    coherent_shm_active: bool,
    coherent_memory_type_index: u32,
    tier2_min_slot: Option<u64>,
    shm_pool: Option<Arc<Mutex<SharedShmPool>>>,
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
                    && requested_slab_size.saturating_mul(
                        (slab_id_base as u64).saturating_add(requested_slab_count as u64),
                    ) <= heap_len as u64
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
        let shm_pool = active.then(|| {
            Arc::new(Mutex::new(SharedShmPool::new(
                slab_size,
                eff_base,
                slab_count,
                max_coherent_buffer_alignment,
                min_memory_map_alignment,
            )))
        });
        Self::new_with_shared_pool(heap_raw, coherent_memory_type_index, shm_pool)
    }

    pub fn new_with_shared_pool(
        heap_raw: Option<(*mut u8, usize)>,
        coherent_memory_type_index: u32,
        shm_pool: Option<Arc<Mutex<SharedShmPool>>>,
    ) -> Self {
        let (heap_base, heap_len) = heap_raw.unwrap_or((core::ptr::null_mut(), 0));
        let (active, super_slab_size, tier2_min_slot, shm_pool) = match shm_pool {
            Some(pool) if !heap_base.is_null() && heap_len > 0 => {
                let (ss, t2) = {
                    let g = pool.lock();
                    (g.super_slab_size, g.tier2_min_slot)
                };
                (ss > 0, ss, t2, Some(pool))
            }
            _ => (false, 0, None, None),
        };
        Self {
            heap_base,
            heap_len,
            super_slab_size,
            coherent_shm_active: active,
            coherent_memory_type_index,
            tier2_min_slot,
            shm_pool,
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

    pub fn drain_quarantine(&mut self, consumed_fn: impl FnMut(u16) -> u64) {
        if let Some(ref pool) = self.shm_pool {
            pool.lock().drain_quarantine(consumed_fn);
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
        let pool = self.shm_pool.as_ref()?;
        let (slab_id, slab_offset, block) = pool.lock().alloc_block(size, consumed_fn)?;
        let heap_offset = (slab_id as u64) * self.super_slab_size + slab_offset;
        self.allocations.insert(
            handle.raw(),
            GuestMemoryBacking::CoherentShm {
                heap_offset,
                size,
                block,
                mapped: false,
            },
        );
        Some((slab_id, slab_offset))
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
                storage_writable_ranges: Vec::new(),
                pending_readback_ranges: Vec::new(),
                shadow: None,
                page_hashes: Vec::new(),
                initial_flush_pending: size > 0 && size <= 64 * 1024,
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
                page_hashes,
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
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf);
                }
                *mapped_offset = offset;
                *mapped_size = eff_size;
                // SAFETY: `off_usize <= alloc_usize == buf.len()` verified above.
                let ptr = unsafe { buf.as_mut_ptr().add(off_usize) };
                Ok((ptr, false))
            }
        }
    }

    /// Unmaps `memory`. Returns dirty `(offset, bytes)` page ranges that changed since the last sync.
    pub fn unmap_memory(&mut self, handle: HeliosHandle) -> Vec<(u64, Vec<u8>)> {
        let Some(entry) = self.allocations.get_mut(&handle.raw()) else {
            return Vec::new();
        };
        match entry {
            GuestMemoryBacking::CoherentShm { mapped, .. } => {
                *mapped = false;
                Vec::new()
            }
            GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                shadow,
                page_hashes,
                initial_flush_pending,
                mapped_offset,
                mapped_size,
                ..
            } => {
                let off = *mapped_offset;
                let sz = *mapped_size;
                *mapped_offset = 0;
                *mapped_size = 0;
                if sz == 0 {
                    return Vec::new();
                }
                let (Ok(start), Some(end)) = (
                    usize::try_from(off),
                    off.checked_add(sz).and_then(|e| usize::try_from(e).ok()),
                ) else {
                    return Vec::new();
                };
                let Some(buf) = shadow.as_ref() else {
                    return Vec::new();
                };
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf);
                }
                let dirty = collect_dirty_shadow_ranges(buf, page_hashes, start, end);
                if !dirty.is_empty() {
                    *initial_flush_pending = false;
                    return dirty;
                }
                if *initial_flush_pending && pending_readback_ranges.is_empty() {
                    *initial_flush_pending = false;
                    if let Some(slice) = buf.get(start..end) {
                        return vec![(off, slice.to_vec())];
                    }
                }
                Vec::new()
            }
        }
    }

    /// Extracts dirty bytes for `vkFlushMappedMemoryRanges` on a shadow allocation and updates
    /// page hashes so the flushed range is not redundantly re-sent on the next `vkQueueSubmit`.
    /// Returns `None` for `COHERENT_SHM` (already hardware-coherent -> 0 wire traffic!).
    pub fn read_shadow_range(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
    ) -> Option<(u64, Vec<u8>)> {
        match self.allocations.get_mut(&handle.raw())? {
            GuestMemoryBacking::CoherentShm { .. } => None,
            GuestMemoryBacking::HostShadow {
                size: alloc_size,
                shadow,
                page_hashes,
                initial_flush_pending,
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
                let buf = shadow.as_ref()?;
                let slice = buf.get(start..end)?;
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf);
                } else {
                    update_page_hashes_range(buf, page_hashes, start, end);
                }
                *initial_flush_pending = false;
                Some((offset, slice.to_vec()))
            }
        }
    }

    /// Writes freshly invalidated host bytes into a shadow allocation (`vkInvalidateMappedMemoryRanges`)
    /// and refreshes block hashes so GPU-produced bytes are never falsely re-uploaded on submit.
    pub fn write_shadow_range(&mut self, handle: HeliosHandle, offset: u64, data: &[u8]) {
        self.write_shadow_range_inner(handle, offset, data, false);
    }

    /// Writes host GPU-readback bytes into a shadow allocation during automatic fence/wait sync
    /// (`sync_mapped_shadows_from_host`), **skipping** any 256-byte block that has newer unflushed
    /// CPU writes (`hash != page_hashes[b]`) so concurrent ring-buffer CPU writes (e.g. DXVK CS
    /// thread writing Frame N+1 UBOs while Frame N's fence completes) are never clobbered.
    pub fn write_shadow_range_preserving_cpu_dirty(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        data: &[u8],
    ) {
        self.write_shadow_range_inner(handle, offset, data, true);
    }

    fn write_shadow_range_inner(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        data: &[u8],
        preserve_cpu_dirty: bool,
    ) {
        if let Some(GuestMemoryBacking::HostShadow {
            shadow: Some(buf),
            page_hashes,
            initial_flush_pending,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            if data.is_empty() {
                return;
            }
            if let Some((start, end)) = usize::try_from(offset)
                .ok()
                .and_then(|s| s.checked_add(data.len()).map(|e| (s, e)))
            {
                if end > buf.len() {
                    return;
                }
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf);
                }
                if !preserve_cpu_dirty {
                    buf[start..end].copy_from_slice(data);
                    update_page_hashes_range(buf, page_hashes, start, end);
                    *initial_flush_pending = false;
                    return;
                }
                let first_block = start / SHADOW_PAGE_SIZE;
                let last_block = (end - 1) / SHADOW_PAGE_SIZE;
                for b in first_block..=last_block.min(page_hashes.len().saturating_sub(1)) {
                    let bs = b * SHADOW_PAGE_SIZE;
                    let be = (bs + SHADOW_PAGE_SIZE).min(buf.len());
                    // If the CPU modified this 256-byte block since the last sync, do NOT
                    // overwrite it with older host GPU bytes — leave it dirty for next submit!
                    if hash_shadow_page(&buf[bs..be]) != page_hashes[b] {
                        continue;
                    }
                    let cs = start.max(bs);
                    let ce = end.min(be);
                    buf[cs..ce].copy_from_slice(&data[cs - start..ce - start]);
                    page_hashes[b] = hash_shadow_page(&buf[bs..be]);
                }
                *initial_flush_pending = false;
            }
        }
    }

    /// Marks a specific `[offset .. offset + len)` sub-range of a `HostShadow` allocation as bound
    /// to a storage-writable resource (`STORAGE_BUFFER` / `STORAGE_TEXEL_BUFFER`) so compute
    /// dispatches read back ONLY storage-writable ranges without clobbering sibling uploads.
    pub fn mark_storage_writable_range(&mut self, handle: HeliosHandle, offset: u64, len: u64) {
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            storage_writable_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            let end = offset.saturating_add(len).min(*size);
            merge_byte_range(storage_writable_ranges, offset.min(*size), end);
        }
    }

    /// Marks the entire `HostShadow` allocation as bound to a storage resource (`VkImage` or
    /// full-allocation storage buffer) so compute dispatches flag it for readback.
    pub fn mark_storage_writable(&mut self, handle: HeliosHandle) {
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            storage_writable_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            merge_byte_range(storage_writable_ranges, 0, *size);
        }
    }

    /// Flags a specific `[offset .. offset + len)` sub-range of a `HostShadow` allocation as
    /// having a pending GPU write from a submitted transfer or query copy
    /// (`vkCmdCopyImageToBuffer`, `vkCmdCopyBuffer`, `vkCmdFillBuffer`, `vkCmdUpdateBuffer`,
    /// `vkCmdCopyQueryPoolResults`).
    pub fn mark_pending_gpu_readback_range(&mut self, handle: HeliosHandle, offset: u64, len: u64) {
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            host_visible: true,
            pending_readback_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            let end = offset.saturating_add(len).min(*size);
            merge_byte_range(pending_readback_ranges, offset.min(*size), end);
        }
    }

    /// Flags the entire `HostShadow` allocation as having a pending GPU write.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn mark_pending_gpu_readback(&mut self, handle: HeliosHandle) {
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            host_visible: true,
            pending_readback_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            merge_byte_range(pending_readback_ranges, 0, *size);
        }
    }

    /// Flags all storage-writable ranges inside `HostShadow` allocations as having a pending GPU
    /// write when a command buffer containing a compute dispatch is submitted.
    pub fn mark_storage_shadows_pending_readback(&mut self) {
        for backing in self.allocations.values_mut() {
            if let GuestMemoryBacking::HostShadow {
                host_visible: true,
                storage_writable_ranges,
                pending_readback_ranges,
                ..
            } = backing
            {
                for &(s, e) in storage_writable_ranges.iter() {
                    merge_byte_range(pending_readback_ranges, s, e);
                }
            }
        }
    }

    /// If `handle` is a mapped `HostShadow` with pending GPU writes intersecting its mapped window,
    /// returns the exact `(offset, size)` sub-ranges to pull from host memory, preserving any
    /// pending ranges outside the mapped window for subsequent sub-range maps.
    pub fn take_shadow_readback_on_map(&mut self, handle: HeliosHandle) -> Vec<(u64, u64)> {
        match self.allocations.get_mut(&handle.raw()) {
            Some(GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                mapped_offset,
                mapped_size,
                ..
            }) if !pending_readback_ranges.is_empty() && *mapped_size > 0 => {
                let win_end = mapped_offset.saturating_add(*mapped_size);
                take_overlapping_ranges(pending_readback_ranges, *mapped_offset, win_end)
            }
            _ => Vec::new(),
        }
    }

    /// Takes all currently-mapped `HostShadow` sub-ranges with pending GPU writes, pulling ONLY
    /// the exact GPU-written buffers (e.g. a 64 B query copy or 4 KiB readback) instead of the
    /// entire 32–64 MiB DXVK memory chunk so sibling upload buffers are never clobbered or stalled.
    pub fn take_pending_gpu_readback_shadows(&mut self) -> Vec<(HeliosHandle, u64, u64)> {
        let mut out = Vec::new();
        for (&raw_handle, backing) in &mut self.allocations {
            if let GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                shadow: Some(_),
                mapped_offset,
                mapped_size,
                ..
            } = backing
            {
                if !pending_readback_ranges.is_empty() && *mapped_size > 0 {
                    let win_end = mapped_offset.saturating_add(*mapped_size);
                    for (off, sz) in
                        take_overlapping_ranges(pending_readback_ranges, *mapped_offset, win_end)
                    {
                        out.push((HeliosHandle(raw_handle), off, sz));
                    }
                }
            }
        }
        out
    }

    /// Collects only the 4 KiB pages that actually changed across all currently mapped `HostShadow`
    /// allocations so persistent `HOST_COHERENT` mappings (e.g. 16–64 MiB DXVK/Unity staging rings)
    /// synchronize with minimal wire traffic before `vkQueueSubmit` / `vkQueueSubmit2`.
    ///
    /// Because untouched pages are skipped automatically, GPU-written pages with
    /// pending readback ranges are never overwritten by stale shadow bytes, while sibling
    /// CPU-written sub-allocations inside the same `VkDeviceMemory` chunk are still flushed cleanly!
    pub fn flush_all_mapped_shadows(&mut self) -> Vec<(HeliosHandle, u64, Vec<u8>)> {
        let mut out = Vec::new();
        for (&raw_handle, backing) in &mut self.allocations {
            if let GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                shadow: Some(buf),
                page_hashes,
                initial_flush_pending,
                mapped_offset,
                mapped_size,
                ..
            } = backing
            {
                if *mapped_size == 0 {
                    continue;
                }
                let (Ok(start), Some(end)) = (
                    usize::try_from(*mapped_offset),
                    mapped_offset
                        .checked_add(*mapped_size)
                        .and_then(|e| usize::try_from(e).ok()),
                ) else {
                    continue;
                };
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf);
                }
                let dirty = collect_dirty_shadow_ranges(buf, page_hashes, start, end);
                if !dirty.is_empty() {
                    *initial_flush_pending = false;
                    for (off, data) in dirty {
                        out.push((HeliosHandle(raw_handle), off, data));
                    }
                } else if *initial_flush_pending && pending_readback_ranges.is_empty() {
                    *initial_flush_pending = false;
                    if let Some(slice) = buf.get(start..end) {
                        out.push((HeliosHandle(raw_handle), *mapped_offset, slice.to_vec()));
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
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > *alloc_size)
        {
            return None;
        }
        let start = heap_offset.checked_add(offset)?;
        let start_usize = usize::try_from(start).ok()?;
        if start_usize
            .checked_add(len)
            .is_none_or(|end| end > self.heap_len)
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
                crate::wsi::stream_copy_from_shm(src, dst.as_mut_ptr(), len, false);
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
            if let Some(ref pool) = self.shm_pool {
                pool.lock()
                    .quarantine_block(block, origin_queue, destroy_seq);
            }
        }
        true
    }

    #[cfg(test)]
    pub fn is_fully_coalesced(&self) -> bool {
        self.shm_pool
            .as_ref()
            .is_none_or(|p| p.lock().is_fully_coalesced())
    }
}

impl Drop for GuestMemoryManager {
    fn drop(&mut self) {
        // Release any still-live COHERENT_SHM blocks back to the process-shared pool when
        // this VkDevice is destroyed so sibling VkDevices in the same process reclaim the space.
        if let Some(ref pool) = self.shm_pool {
            let mut g = pool.lock();
            for (_, backing) in self.allocations.drain() {
                if let GuestMemoryBacking::CoherentShm { block, .. } = backing {
                    g.release_block_now(block);
                }
            }
        }
    }
}
