//! `HostShadow` read/write synchronization, GPU readback tracking, and dirty-page flushing.

use super::manager::{track_handle, untrack_handle, GuestMemoryBacking};
use super::*;

impl GuestMemoryManager {
    /// Returns validated `(offset, effective_size)` for a `HostShadow` range without cloning or
    /// hashing any bytes (`None` for `COHERENT_SHM` or invalid ranges). Used by
    /// `vkInvalidateMappedMemoryRanges`.
    pub fn shadow_range_bounds(
        &self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
    ) -> Option<(u64, u64)> {
        match self.allocations.get(&handle.raw())? {
            GuestMemoryBacking::CoherentShm { .. } => None,
            GuestMemoryBacking::HostShadow {
                size: alloc_size,
                shadow: Some(buf),
                ..
            } => {
                let eff_size = if size == ash::vk::WHOLE_SIZE {
                    alloc_size.saturating_sub(offset)
                } else {
                    size
                };
                let end = offset.checked_add(eff_size)?;
                if end <= buf.len() as u64 {
                    Some((offset, eff_size))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Returns `(total_mapped_shadows, write_watch_active_count)` for profiling diagnostics.
    pub fn mapped_shadow_stats(&self) -> (usize, usize) {
        let mut total = 0usize;
        let mut ww = 0usize;
        for &raw in &self.mapped_shadow_handles {
            if let Some(GuestMemoryBacking::HostShadow {
                shadow: Some(buf),
                mapped_size,
                ..
            }) = self.allocations.get(&raw)
            {
                if *mapped_size > 0 {
                    total += 1;
                    if buf.is_write_watch_active() {
                        ww += 1;
                    }
                }
            }
        }
        (total, ww)
    }

    /// Returns whether `handle`'s `HostShadow` buffer is backed by hardware `MEM_WRITE_WATCH`.
    pub fn is_shadow_write_watch_active(&self, handle: HeliosHandle) -> Option<(u64, bool)> {
        match self.allocations.get(&handle.raw())? {
            GuestMemoryBacking::HostShadow {
                size,
                shadow: Some(buf),
                ..
            } => Some((*size, buf.is_write_watch_active())),
            _ => None,
        }
    }

    /// Extracts ONLY modified 256 B / 4 KiB blocks within `[offset..offset+size)` for
    /// `vkFlushMappedMemoryRanges` using `MEM_WRITE_WATCH` (or block hashes), so flushing
    /// `VK_WHOLE_SIZE` on a 32–64 MiB chunk never uploads untouched zeros over `AF_VSOCK`.
    /// Returns `Vec::new()` for `COHERENT_SHM` (0 wire traffic!).
    pub fn flush_shadow_range(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
    ) -> Vec<(u64, Vec<u8>)> {
        self.flush_shadow_range_coalesced(handle, offset, size, 0)
    }

    /// Same as [`Self::flush_shadow_range`], additionally coalescing gaps up to `max_merge_gap`
    /// bytes when `pending_readback_ranges` is empty (safe because untouched shadow blocks match
    /// host memory and bridging collapses fragmented stream uploads into contiguous LZ4 chunks).
    pub fn flush_shadow_range_coalesced(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        size: u64,
        max_merge_gap: usize,
    ) -> Vec<(u64, Vec<u8>)> {
        let Some(GuestMemoryBacking::HostShadow {
            size: alloc_size,
            pending_readback_ranges,
            shadow: Some(buf),
            page_hashes,
            initial_flush_pending,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        else {
            return Vec::new();
        };
        let eff_size = if size == ash::vk::WHOLE_SIZE {
            alloc_size.saturating_sub(offset)
        } else {
            size
        };
        let (Ok(start), Some(end)) = (
            usize::try_from(offset),
            offset
                .checked_add(eff_size)
                .and_then(|e| usize::try_from(e).ok()),
        ) else {
            return Vec::new();
        };
        if start >= end || end > buf.len() {
            return Vec::new();
        }
        if page_hashes.is_empty() && !buf.is_empty() {
            *page_hashes = compute_page_hashes(buf.as_slice());
        }
        let eff_gap = if pending_readback_ranges.is_empty() {
            max_merge_gap
        } else {
            0
        };
        let dirty = if buf.is_write_watch_active() {
            buf.drain_dirty_os_pages(&mut self.ww_scratch);
            buf.collect_dirty_ranges_write_watch(page_hashes, start, end, eff_gap)
        } else {
            collect_dirty_shadow_ranges(buf.as_slice(), page_hashes, start, end, eff_gap)
        };
        if !dirty.is_empty() {
            *initial_flush_pending = false;
            return dirty;
        }
        if *initial_flush_pending && pending_readback_ranges.is_empty() {
            *initial_flush_pending = false;
            if let Some(slice) = buf.get(start..end) {
                return vec![(offset, slice.to_vec())];
            }
        }
        Vec::new()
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
                let buf = shadow.as_mut()?;
                if buf.is_write_watch_active() {
                    buf.drain_dirty_os_pages(&mut self.ww_scratch);
                }
                let slice_vec = buf.get(start..end)?.to_vec();
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf.as_slice());
                } else {
                    update_page_hashes_range(buf.as_slice(), page_hashes, start, end);
                }
                buf.clear_fully_covered_os_pages(start, end);
                *initial_flush_pending = false;
                Some((offset, slice_vec))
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
                if buf.is_write_watch_active() {
                    // Drain pending hardware dirty pages BEFORE checking/writing so no concurrent
                    // CPU write is ever lost or clobbered.
                    buf.drain_dirty_os_pages(&mut self.ww_scratch);
                }
                if page_hashes.is_empty() && !buf.is_empty() {
                    *page_hashes = compute_page_hashes(buf.as_slice());
                }
                if !preserve_cpu_dirty {
                    buf.as_mut_slice()[start..end].copy_from_slice(data);
                    update_page_hashes_range(buf.as_slice(), page_hashes, start, end);
                    *initial_flush_pending = false;
                    return;
                }
                buf.write_range_preserving_cpu_dirty(page_hashes, start, data);
                *initial_flush_pending = false;
            }
        }
    }

    /// Marks a specific `[offset .. offset + len)` sub-range of a `HostShadow` allocation as bound
    /// to a storage-writable resource (`STORAGE_BUFFER` / `STORAGE_TEXEL_BUFFER`) so compute
    /// dispatches read back ONLY storage-writable ranges without clobbering sibling uploads.
    pub fn mark_storage_writable_range(&mut self, handle: HeliosHandle, offset: u64, len: u64) {
        let mut added = false;
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            storage_writable_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            let end = offset.saturating_add(len).min(*size);
            merge_byte_range(storage_writable_ranges, offset.min(*size), end);
            added = !storage_writable_ranges.is_empty();
        }
        if added {
            track_handle(&mut self.storage_shadow_handles, handle.raw());
        }
    }

    /// Marks the entire `HostShadow` allocation as bound to a storage resource (`VkImage` or
    /// full-allocation storage buffer) so compute dispatches flag it for readback.
    pub fn mark_storage_writable(&mut self, handle: HeliosHandle) {
        let mut added = false;
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            storage_writable_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            merge_byte_range(storage_writable_ranges, 0, *size);
            added = !storage_writable_ranges.is_empty();
        }
        if added {
            track_handle(&mut self.storage_shadow_handles, handle.raw());
        }
    }

    /// Flags a specific `[offset .. offset + len)` sub-range of a `HostShadow` allocation as
    /// having a pending GPU write from a submitted transfer or query copy
    /// (`vkCmdCopyImageToBuffer`, `vkCmdCopyBuffer`, `vkCmdFillBuffer`, `vkCmdUpdateBuffer`,
    /// `vkCmdCopyQueryPoolResults`).
    pub fn mark_pending_gpu_readback_range(&mut self, handle: HeliosHandle, offset: u64, len: u64) {
        let mut added = false;
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            host_visible: true,
            pending_readback_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            let end = offset.saturating_add(len).min(*size);
            merge_byte_range(pending_readback_ranges, offset.min(*size), end);
            added = !pending_readback_ranges.is_empty();
        }
        if added {
            track_handle(&mut self.pending_readback_handles, handle.raw());
        }
    }

    /// Flags the entire `HostShadow` allocation as having a pending GPU write.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn mark_pending_gpu_readback(&mut self, handle: HeliosHandle) {
        let mut added = false;
        if let Some(GuestMemoryBacking::HostShadow {
            size,
            host_visible: true,
            pending_readback_ranges,
            ..
        }) = self.allocations.get_mut(&handle.raw())
        {
            merge_byte_range(pending_readback_ranges, 0, *size);
            added = !pending_readback_ranges.is_empty();
        }
        if added {
            track_handle(&mut self.pending_readback_handles, handle.raw());
        }
    }

    /// Flags all storage-writable ranges inside `HostShadow` allocations as having a pending GPU
    /// write when a command buffer containing a compute dispatch is submitted.
    pub fn mark_storage_shadows_pending_readback(&mut self) {
        if self.storage_shadow_handles.is_empty() {
            return;
        }
        for i in 0..self.storage_shadow_handles.len() {
            let raw = self.storage_shadow_handles[i];
            let mut added = false;
            if let Some(GuestMemoryBacking::HostShadow {
                host_visible: true,
                storage_writable_ranges,
                pending_readback_ranges,
                ..
            }) = self.allocations.get_mut(&raw)
            {
                for &(s, e) in storage_writable_ranges.iter() {
                    merge_byte_range(pending_readback_ranges, s, e);
                }
                added = !pending_readback_ranges.is_empty();
            }
            if added {
                track_handle(&mut self.pending_readback_handles, raw);
            }
        }
    }

    /// If `handle` is a mapped `HostShadow` with pending GPU writes intersecting its mapped window,
    /// returns the exact `(offset, size)` sub-ranges to pull from host memory, preserving any
    /// pending ranges outside the mapped window for subsequent sub-range maps.
    pub fn take_shadow_readback_on_map(&mut self, handle: HeliosHandle) -> Vec<(u64, u64)> {
        let (ranges, emptied) = match self.allocations.get_mut(&handle.raw()) {
            Some(GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                mapped_offset,
                mapped_size,
                ..
            }) if !pending_readback_ranges.is_empty() && *mapped_size > 0 => {
                let win_end = mapped_offset.saturating_add(*mapped_size);
                let taken =
                    take_overlapping_ranges(pending_readback_ranges, *mapped_offset, win_end);
                (taken, pending_readback_ranges.is_empty())
            }
            _ => return Vec::new(),
        };
        if emptied {
            untrack_handle(&mut self.pending_readback_handles, handle.raw());
        }
        ranges
    }

    /// Takes all currently-mapped `HostShadow` sub-ranges with pending GPU writes, pulling ONLY
    /// the exact GPU-written buffers (e.g. a 64 B query copy or 4 KiB readback) instead of the
    /// entire 32–64 MiB DXVK memory chunk so sibling upload buffers are never clobbered or stalled.
    pub fn take_pending_gpu_readback_shadows(&mut self) -> Vec<(HeliosHandle, u64, u64)> {
        if self.pending_readback_handles.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut idx = 0;
        while idx < self.pending_readback_handles.len() {
            let raw_handle = self.pending_readback_handles[idx];
            let still_pending = match self.allocations.get_mut(&raw_handle) {
                Some(GuestMemoryBacking::HostShadow {
                    pending_readback_ranges,
                    shadow,
                    mapped_offset,
                    mapped_size,
                    ..
                }) => {
                    if shadow.is_some() && !pending_readback_ranges.is_empty() && *mapped_size > 0 {
                        let win_end = mapped_offset.saturating_add(*mapped_size);
                        for (off, sz) in take_overlapping_ranges(
                            pending_readback_ranges,
                            *mapped_offset,
                            win_end,
                        ) {
                            out.push((HeliosHandle(raw_handle), off, sz));
                        }
                    }
                    !pending_readback_ranges.is_empty()
                }
                _ => false,
            };
            if still_pending {
                idx += 1;
            } else {
                self.pending_readback_handles.swap_remove(idx);
            }
        }
        out
    }

    /// Collects only the dirty 256-byte blocks across all currently mapped `HostShadow`
    /// allocations so persistent `HOST_COHERENT` mappings (e.g. 16–64 MiB DXVK/Unity staging rings)
    /// synchronize with minimal wire traffic before `vkQueueSubmit` / `vkQueueSubmit2`.
    ///
    /// Because untouched blocks are skipped automatically, GPU-written blocks with
    /// pending readback ranges are never overwritten by stale shadow bytes, while sibling
    /// CPU-written sub-allocations inside the same `VkDeviceMemory` chunk are still flushed cleanly!
    pub fn flush_all_mapped_shadows(&mut self) -> Vec<(HeliosHandle, u64, Vec<u8>)> {
        self.flush_all_mapped_shadows_coalesced(0)
    }

    /// Same as [`Self::flush_all_mapped_shadows`], additionally bridging gaps up to
    /// `max_merge_gap` bytes on allocations with NO pending GPU readbacks (used on `AF_VSOCK`/TCP
    /// to collapse hundreds of fragmented 256 B dirty runs into a few compressible contiguous writes).
    pub fn flush_all_mapped_shadows_coalesced(
        &mut self,
        max_merge_gap: usize,
    ) -> Vec<(HeliosHandle, u64, Vec<u8>)> {
        if self.mapped_shadow_handles.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..self.mapped_shadow_handles.len() {
            let raw_handle = self.mapped_shadow_handles[i];
            let Some(GuestMemoryBacking::HostShadow {
                pending_readback_ranges,
                shadow: Some(buf),
                page_hashes,
                initial_flush_pending,
                mapped_offset,
                mapped_size,
                ..
            }) = self.allocations.get_mut(&raw_handle)
            else {
                continue;
            };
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
                *page_hashes = compute_page_hashes(buf.as_slice());
            }
            // Strictly enforce `gap = 0` whenever any pending GPU readback exists on this memory.
            let eff_gap = if pending_readback_ranges.is_empty() {
                max_merge_gap
            } else {
                0
            };
            let dirty = if buf.is_write_watch_active() {
                buf.drain_dirty_os_pages(&mut self.ww_scratch);
                buf.collect_dirty_ranges_write_watch(page_hashes, start, end, eff_gap)
            } else {
                collect_dirty_shadow_ranges(buf.as_slice(), page_hashes, start, end, eff_gap)
            };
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
        out
    }
}
