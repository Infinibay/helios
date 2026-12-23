//! Per-device guest memory backing (`CoherentShm` + `HostShadow`) and dirty-block tracking.

use super::buddy::{SharedShmPool, ShmBlockKind};
use super::write_watch::ShadowBuffer;
use super::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Process-wide count of live `HostShadow { host_visible: true }` allocations across all
/// `GuestMemoryManager` instances. When 0 (the common case under `COHERENT_SHM`), hot submit,
/// descriptor-update, and sync-wait paths bypass `dev.memory.lock()` / `dev.handles.lock()` in ~1 ns.
static ACTIVE_HOST_SHADOW_COUNT: AtomicUsize = AtomicUsize::new(0);

/// A live guest `VkDeviceMemory` allocation record (either zero-copy `COHERENT_SHM` or host VRAM/shadow).
#[derive(Debug)]
pub(super) enum GuestMemoryBacking {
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
        shadow: Option<ShadowBuffer>,
        /// 256-byte block hashes for zero-waste dirty-range synchronization (anti-false-sharing).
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
    pub(super) allocations: HashMap<u64, GuestMemoryBacking>,
    /// Compact indices of active `HostShadow` handles so hot submit/fence/compute paths are
    /// O(active shadows) — ~2 ns when all mapped buffers live in zero-copy `COHERENT_SHM`.
    pub(super) mapped_shadow_handles: Vec<u64>,
    pub(super) storage_shadow_handles: Vec<u64>,
    pub(super) pending_readback_handles: Vec<u64>,
    /// Shared scratch buffer reused across `GetWriteWatch` calls (zero per-flush heap churn).
    pub(super) ww_scratch: Vec<*mut c_void>,
    /// Live count of `HostShadow { host_visible: true }` allocations owned by this manager,
    /// kept in exact sync with [`ACTIVE_HOST_SHADOW_COUNT`] across register, free, and `Drop`.
    live_host_shadow_count: usize,
}

#[inline]
pub(super) fn track_handle(list: &mut Vec<u64>, raw: u64) {
    if !list.contains(&raw) {
        list.push(raw);
    }
}

#[inline]
pub(super) fn untrack_handle(list: &mut Vec<u64>, raw: u64) {
    if let Some(pos) = list.iter().position(|&h| h == raw) {
        list.swap_remove(pos);
    }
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
            mapped_shadow_handles: Vec::new(),
            storage_shadow_handles: Vec::new(),
            pending_readback_handles: Vec::new(),
            ww_scratch: Vec::new(),
            live_host_shadow_count: 0,
        }
    }

    /// Lock-free (~1 ns) process-wide check for whether ANY `HOST_VISIBLE` `HostShadow` fallback
    /// allocation exists. When `false`, all `HOST_VISIBLE` memory is backed by hardware-coherent
    /// `COHERENT_SHM` and hot paths can skip shadow flush/readback/storage tracking without locking.
    #[inline]
    pub fn any_host_shadow_active() -> bool {
        ACTIVE_HOST_SHADOW_COUNT.load(Ordering::Acquire) > 0
    }

    #[inline]
    pub fn has_mapped_shadows(&self) -> bool {
        !self.mapped_shadow_handles.is_empty()
    }

    #[inline]
    pub fn has_pending_gpu_readbacks(&self) -> bool {
        !self.pending_readback_handles.is_empty()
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
        if host_visible {
            self.live_host_shadow_count += 1;
            ACTIVE_HOST_SHADOW_COUNT.fetch_add(1, Ordering::Release);
        }
        let prev = self.allocations.insert(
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
        if let Some(GuestMemoryBacking::HostShadow {
            host_visible: true, ..
        }) = prev
        {
            self.live_host_shadow_count -= 1;
            ACTIVE_HOST_SHADOW_COUNT.fetch_sub(1, Ordering::Release);
        }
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
                let buf = shadow.get_or_insert_with(|| ShadowBuffer::new(alloc_usize));
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_zero_page_hashes(buf.len());
                }
                *mapped_offset = offset;
                *mapped_size = eff_size;
                // SAFETY: `off_usize <= alloc_usize == buf.len()` verified above.
                let ptr = unsafe { buf.as_mut_ptr().add(off_usize) };
                if eff_size > 0 {
                    track_handle(&mut self.mapped_shadow_handles, handle.raw());
                } else {
                    untrack_handle(&mut self.mapped_shadow_handles, handle.raw());
                }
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
                untrack_handle(&mut self.mapped_shadow_handles, handle.raw());
                if sz == 0 {
                    return Vec::new();
                }
                let (Ok(start), Some(end)) = (
                    usize::try_from(off),
                    off.checked_add(sz).and_then(|e| usize::try_from(e).ok()),
                ) else {
                    return Vec::new();
                };
                let Some(buf) = shadow.as_mut() else {
                    return Vec::new();
                };
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf.as_slice());
                }
                let dirty = if buf.is_write_watch_active() {
                    buf.drain_dirty_os_pages(&mut self.ww_scratch);
                    buf.collect_dirty_ranges_write_watch(page_hashes, start, end, 0)
                } else {
                    collect_dirty_shadow_ranges(buf.as_slice(), page_hashes, start, end, 0)
                };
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
        match entry {
            GuestMemoryBacking::CoherentShm { block, .. } => {
                if let Some(ref pool) = self.shm_pool {
                    pool.lock()
                        .quarantine_block(block, origin_queue, destroy_seq);
                }
            }
            GuestMemoryBacking::HostShadow { host_visible, .. } => {
                if host_visible {
                    self.live_host_shadow_count -= 1;
                    ACTIVE_HOST_SHADOW_COUNT.fetch_sub(1, Ordering::Release);
                }
                let raw = handle.raw();
                untrack_handle(&mut self.mapped_shadow_handles, raw);
                untrack_handle(&mut self.storage_shadow_handles, raw);
                untrack_handle(&mut self.pending_readback_handles, raw);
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

    #[cfg(test)]
    pub(super) fn enable_simulated_write_watch(&mut self, handle: HeliosHandle) {
        if let Some(GuestMemoryBacking::HostShadow {
            shadow: Some(buf), ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            buf.enable_simulated_write_watch();
        }
    }

    #[cfg(test)]
    pub(super) fn mark_simulated_dirty_range(
        &mut self,
        handle: HeliosHandle,
        start: usize,
        end: usize,
    ) {
        if let Some(GuestMemoryBacking::HostShadow {
            shadow: Some(buf), ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            buf.mark_simulated_dirty_range(start, end);
        }
    }
}

impl Drop for GuestMemoryManager {
    fn drop(&mut self) {
        if self.live_host_shadow_count > 0 {
            ACTIVE_HOST_SHADOW_COUNT.fetch_sub(self.live_host_shadow_count, Ordering::Release);
            self.live_host_shadow_count = 0;
        }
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
