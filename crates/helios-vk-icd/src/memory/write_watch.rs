//! Hardware dirty-page tracking (`MEM_WRITE_WATCH` + `GetWriteWatch`) for `HostShadow` buffers.
//!
//! On Windows, `HostShadow` allocations are backed by `VirtualAlloc(..., MEM_WRITE_WATCH)` so
//! persistent `HOST_VISIBLE` mappings (e.g. 32–64 MiB vkd3d-proton / DXVK upload heaps) scan ONLY
//! the OS 4 KiB pages actually written by the CPU since the last flush (`O(dirty pages)` ~1 µs
//! instead of `O(mapped bytes)` software hashing), while preserving 256-byte (`SHADOW_PAGE_SIZE`)
//! block hashes to prevent 4 KiB false sharing during concurrent GPU readbacks.

use super::{hash_shadow_page, SHADOW_PAGE_SIZE};
use std::ffi::c_void;

pub(super) const DEFAULT_OS_PAGE_SIZE: usize = 4096;

enum ShadowStorage {
    #[cfg(target_os = "windows")]
    WriteWatch {
        ptr: *mut u8,
        len: usize,
        alloc_len: usize,
    },
    Heap(Box<[u8]>),
}

impl std::fmt::Debug for ShadowStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(target_os = "windows")]
            Self::WriteWatch { len, alloc_len, .. } => f
                .debug_struct("WriteWatch")
                .field("len", len)
                .field("alloc_len", alloc_len)
                .finish(),
            Self::Heap(b) => f.debug_tuple("Heap").field(&b.len()).finish(),
        }
    }
}

/// Safe RAII backing buffer for `GuestMemoryBacking::HostShadow`.
///
/// Uses Windows `VirtualAlloc(MEM_WRITE_WATCH)` when available, falling back seamlessly to
/// heap `Box<[u8]>` on non-Windows or if `VirtualAlloc` declines.
#[derive(Debug)]
pub(super) struct ShadowBuffer {
    storage: ShadowStorage,
    os_page_size: usize,
    /// Compact bitset (1 bit per OS page) accumulating drained dirty OS pages.
    dirty_os_page_bits: Vec<u64>,
    /// True when `dirty_os_page_bits` is authoritative (hardware `MEM_WRITE_WATCH` or test sim).
    write_watch_active: bool,
}

// SAFETY: `ShadowBuffer` uniquely owns its `VirtualAlloc` / `Box<[u8]>` memory and is accessed
// exclusively under `GuestMemoryManager`'s `Mutex`.
unsafe impl Send for ShadowBuffer {}

impl Drop for ShadowBuffer {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        if let ShadowStorage::WriteWatch { ptr, .. } = self.storage {
            if !ptr.is_null() {
                // SAFETY: `ptr` was returned by `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH)`.
                unsafe {
                    let _ = win32_vm::VirtualFree(ptr.cast::<c_void>(), 0, win32_vm::MEM_RELEASE);
                }
            }
        }
    }
}

impl ShadowBuffer {
    pub(super) fn new(len: usize) -> Self {
        if len == 0 {
            return Self {
                storage: ShadowStorage::Heap(Box::new([])),
                os_page_size: DEFAULT_OS_PAGE_SIZE,
                dirty_os_page_bits: Vec::new(),
                write_watch_active: false,
            };
        }

        #[cfg(target_os = "windows")]
        if let Some(alloc_len) = len.checked_next_multiple_of(DEFAULT_OS_PAGE_SIZE) {
            // SAFETY: Valid Win32 `VirtualAlloc` request for a private zero-initialized RW region.
            let raw = unsafe {
                win32_vm::VirtualAlloc(
                    core::ptr::null_mut(),
                    alloc_len,
                    win32_vm::MEM_RESERVE | win32_vm::MEM_COMMIT | win32_vm::MEM_WRITE_WATCH,
                    win32_vm::PAGE_READWRITE,
                )
            };
            if !raw.is_null() {
                // Reset initial write-watch state so freshly zero-committed pages do not trigger
                // a full-buffer scan on the first submit.
                // SAFETY: `raw` is a live `MEM_WRITE_WATCH` allocation of `alloc_len` bytes.
                let reset_ok = unsafe { win32_vm::ResetWriteWatch(raw, alloc_len) } == 0;
                if reset_ok {
                    let num_pages = alloc_len / DEFAULT_OS_PAGE_SIZE;
                    return Self {
                        storage: ShadowStorage::WriteWatch {
                            ptr: raw.cast::<u8>(),
                            len,
                            alloc_len,
                        },
                        os_page_size: DEFAULT_OS_PAGE_SIZE,
                        dirty_os_page_bits: vec![0u64; num_pages.div_ceil(64)],
                        write_watch_active: true,
                    };
                }
                // `ResetWriteWatch` failed unexpectedly; free and fall back to heap buffer.
                unsafe {
                    let _ = win32_vm::VirtualFree(raw, 0, win32_vm::MEM_RELEASE);
                }
            }
        }

        Self {
            storage: ShadowStorage::Heap(vec![0u8; len].into_boxed_slice()),
            os_page_size: DEFAULT_OS_PAGE_SIZE,
            dirty_os_page_bits: Vec::new(),
            write_watch_active: false,
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match &self.storage {
            #[cfg(target_os = "windows")]
            ShadowStorage::WriteWatch { len, .. } => *len,
            ShadowStorage::Heap(b) => b.len(),
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match &self.storage {
            #[cfg(target_os = "windows")]
            ShadowStorage::WriteWatch { ptr, len, .. } => {
                // SAFETY: `ptr` owns `len` readable bytes for the lifetime of `self`.
                unsafe { core::slice::from_raw_parts(*ptr, *len) }
            }
            ShadowStorage::Heap(b) => b,
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.storage {
            #[cfg(target_os = "windows")]
            ShadowStorage::WriteWatch { ptr, len, .. } => {
                // SAFETY: `ptr` uniquely owns `len` writable bytes for the lifetime of `self`.
                unsafe { core::slice::from_raw_parts_mut(*ptr, *len) }
            }
            ShadowStorage::Heap(b) => b,
        }
    }

    #[inline]
    pub(super) fn as_mut_ptr(&mut self) -> *mut u8 {
        match &mut self.storage {
            #[cfg(target_os = "windows")]
            ShadowStorage::WriteWatch { ptr, .. } => *ptr,
            ShadowStorage::Heap(b) => b.as_mut_ptr(),
        }
    }

    #[inline]
    pub(super) fn get(&self, range: core::ops::Range<usize>) -> Option<&[u8]> {
        self.as_slice().get(range)
    }

    #[inline]
    pub(super) fn is_write_watch_active(&self) -> bool {
        self.write_watch_active
    }

    #[inline]
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    pub(super) fn set_os_page_dirty(&mut self, os_page: usize) {
        let word = os_page / 64;
        if let Some(slot) = self.dirty_os_page_bits.get_mut(word) {
            *slot |= 1u64 << (os_page % 64);
        }
    }

    #[inline]
    pub(super) fn clear_os_page_dirty(&mut self, os_page: usize) {
        let word = os_page / 64;
        if let Some(slot) = self.dirty_os_page_bits.get_mut(word) {
            *slot &= !(1u64 << (os_page % 64));
        }
    }

    #[inline]
    pub(super) fn is_os_page_dirty(&self, os_page: usize) -> bool {
        let word = os_page / 64;
        self.dirty_os_page_bits
            .get(word)
            .is_some_and(|&bits| (bits & (1u64 << (os_page % 64))) != 0)
    }

    /// Marks every OS page in `dirty_os_page_bits` dirty (used as a fail-safe if `GetWriteWatch`
    /// ever returns an error or unexpected granularity change).
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    fn mark_all_os_pages_dirty(&mut self) {
        let total_pages = self.len().div_ceil(self.os_page_size);
        let words = total_pages.div_ceil(64);
        if self.dirty_os_page_bits.len() != words {
            self.dirty_os_page_bits.resize(words, 0);
        }
        self.dirty_os_page_bits.fill(u64::MAX);
        let rem = total_pages % 64;
        if rem != 0 {
            if let Some(last) = self.dirty_os_page_bits.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
    }

    /// Drains pending hardware dirty OS pages from Windows `GetWriteWatch(WRITE_WATCH_FLAG_RESET)`
    /// into `self.dirty_os_page_bits` in a single atomic call with zero truncation risk.
    pub(super) fn drain_dirty_os_pages(&mut self, scratch: &mut Vec<*mut c_void>) {
        #[cfg(target_os = "windows")]
        if let ShadowStorage::WriteWatch { ptr, alloc_len, .. } = self.storage {
            if !self.write_watch_active || alloc_len == 0 {
                return;
            }
            let num_pages = alloc_len.div_ceil(self.os_page_size);
            if scratch.len() < num_pages {
                scratch.resize(num_pages, core::ptr::null_mut());
            }
            let mut count = num_pages;
            let mut granularity: u32 = self.os_page_size as u32;
            // SAFETY: `ptr` is a valid `MEM_WRITE_WATCH` allocation of `alloc_len` bytes, and
            // `scratch` holds at least `num_pages` entries (preventing any truncation on reset).
            let status = unsafe {
                win32_vm::GetWriteWatch(
                    win32_vm::WRITE_WATCH_FLAG_RESET,
                    ptr.cast::<c_void>(),
                    alloc_len,
                    scratch.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                self.mark_all_os_pages_dirty();
                return;
            }
            let gran = (granularity as usize).max(SHADOW_PAGE_SIZE);
            if gran != self.os_page_size && gran.is_power_of_two() {
                self.os_page_size = gran;
                self.mark_all_os_pages_dirty();
                return;
            }
            let base = ptr as usize;
            let reported = count.min(scratch.len());
            for &addr in &scratch[..reported] {
                let a = addr as usize;
                if a >= base && a < base + alloc_len {
                    let page_idx = (a - base) / self.os_page_size;
                    self.set_os_page_dirty(page_idx);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = scratch;
    }

    /// Clears dirty bits ONLY for OS pages completely contained within `[start, end)`.
    /// Partially overlapped boundary OS pages remain marked dirty so sibling writes outside
    /// `[start, end)` are never lost.
    pub(super) fn clear_fully_covered_os_pages(&mut self, start: usize, end: usize) {
        if !self.write_watch_active || start >= end || self.is_empty() {
            return;
        }
        let end = end.min(self.len());
        let page_sz = self.os_page_size;
        let first_p = start / page_sz;
        let last_p = (end - 1) / page_sz;
        for p in first_p..=last_p {
            let p_start = p * page_sz;
            let p_end = (p_start + page_sz).min(self.len());
            if start <= p_start && end >= p_end {
                self.clear_os_page_dirty(p);
            }
        }
    }

    /// Scans ONLY dirty OS pages intersecting `[start, end)` (in 256-byte `SHADOW_PAGE_SIZE`
    /// blocks), updates `page_hashes`, clears fully covered dirty OS page bits, and returns
    /// coalesced `(byte_offset, bytes)` runs strictly within `[start, end)`.
    /// Gaps up to `max_merge_gap` bytes between dirty blocks are merged into one contiguous range
    /// (caller must pass `0` when `pending_readback_ranges` is non-empty).
    pub(super) fn collect_dirty_ranges_write_watch(
        &mut self,
        page_hashes: &mut [u64],
        start: usize,
        end: usize,
        max_merge_gap: usize,
    ) -> Vec<(u64, Vec<u8>)> {
        let buf_len = self.len();
        let end = end.min(buf_len);
        if start >= end || page_hashes.is_empty() {
            return Vec::new();
        }
        let page_sz = self.os_page_size;
        let first_os_page = start / page_sz;
        let last_os_page = (end - 1) / page_sz;
        let first_word = first_os_page / 64;
        let last_word = (last_os_page / 64).min(self.dirty_os_page_bits.len().saturating_sub(1));

        let mut ranges: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut run_start: Option<usize> = None;
        let mut run_end: usize = 0;

        for word_idx in first_word..=last_word {
            let mut word = self.dirty_os_page_bits[word_idx];
            if word == 0 {
                continue;
            }
            if word_idx == first_word {
                let low_bit = first_os_page % 64;
                word &= !((1u64 << low_bit) - 1);
            }
            if word_idx == last_word {
                let high_bit = last_os_page % 64;
                if high_bit < 63 {
                    word &= (1u64 << (high_bit + 1)) - 1;
                }
            }
            let mut clear_mask = 0u64;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let os_page = word_idx * 64 + bit;
                let os_start = os_page * page_sz;
                let os_end = (os_start + page_sz).min(buf_len);
                let scan_start = os_start.max(start);
                let scan_end = os_end.min(end);
                if scan_start < scan_end {
                    let first_blk = scan_start / SHADOW_PAGE_SIZE;
                    let last_blk = ((scan_end - 1) / SHADOW_PAGE_SIZE).min(page_hashes.len() - 1);
                    let buf = self.as_slice();
                    for (offset_idx, slot) in
                        page_hashes[first_blk..=last_blk].iter_mut().enumerate()
                    {
                        let b = first_blk + offset_idx;
                        let bs = b * SHADOW_PAGE_SIZE;
                        let be = (bs + SHADOW_PAGE_SIZE).min(buf_len);
                        let h = hash_shadow_page(&buf[bs..be]);
                        if h != *slot {
                            *slot = h;
                            let cs = bs.max(start);
                            let ce = be.min(end);
                            match run_start {
                                Some(_) if cs <= run_end.saturating_add(max_merge_gap) => {
                                    run_end = run_end.max(ce);
                                }
                                Some(rs) => {
                                    ranges.push((rs as u64, buf[rs..run_end].to_vec()));
                                    run_start = Some(cs);
                                    run_end = ce;
                                }
                                None => {
                                    run_start = Some(cs);
                                    run_end = ce;
                                }
                            }
                        }
                    }
                }
                // Clear dirty bit only if `[start, end)` covered the entire OS page.
                if start <= os_start && end >= os_end {
                    clear_mask |= 1u64 << bit;
                }
            }
            self.dirty_os_page_bits[word_idx] &= !clear_mask;
        }

        if let Some(rs) = run_start {
            let buf = self.as_slice();
            ranges.push((rs as u64, buf[rs..run_end].to_vec()));
        }
        ranges
    }

    /// Writes `data` at `[start..start + data.len())` while preserving any 256-byte block with
    /// newer unflushed CPU writes (`hash != page_hashes[b]`). When `write_watch_active` is true,
    /// blocks outside dirty OS pages skip hashing in O(1).
    pub(super) fn write_range_preserving_cpu_dirty(
        &mut self,
        page_hashes: &mut [u64],
        start: usize,
        data: &[u8],
    ) {
        let end = start + data.len();
        let ww_active = self.write_watch_active;
        let os_page_sz = self.os_page_size;
        let buf_len = self.len();
        let first_block = start / SHADOW_PAGE_SIZE;
        let last_block = (end - 1) / SHADOW_PAGE_SIZE;
        for b in first_block..=last_block.min(page_hashes.len().saturating_sub(1)) {
            let bs = b * SHADOW_PAGE_SIZE;
            let be = (bs + SHADOW_PAGE_SIZE).min(buf_len);
            let check_cpu_dirty = !ww_active || self.is_os_page_dirty(bs / os_page_sz);
            if check_cpu_dirty && hash_shadow_page(&self.as_slice()[bs..be]) != page_hashes[b] {
                continue;
            }
            let cs = start.max(bs);
            let ce = end.min(be);
            self.as_mut_slice()[cs..ce].copy_from_slice(&data[cs - start..ce - start]);
            page_hashes[b] = hash_shadow_page(&self.as_slice()[bs..be]);
        }
    }

    #[cfg(test)]
    pub(super) fn enable_simulated_write_watch(&mut self) {
        let total_pages = self.len().div_ceil(self.os_page_size);
        self.dirty_os_page_bits = vec![0u64; total_pages.div_ceil(64)];
        self.write_watch_active = true;
    }

    #[cfg(test)]
    pub(super) fn mark_simulated_dirty_range(&mut self, start: usize, end: usize) {
        let end = end.min(self.len());
        if start >= end || !self.write_watch_active {
            return;
        }
        let first_p = start / self.os_page_size;
        let last_p = (end - 1) / self.os_page_size;
        for p in first_p..=last_p {
            self.set_os_page_dirty(p);
        }
    }
}

#[cfg(target_os = "windows")]
mod win32_vm {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x0000_1000;
    pub const MEM_RESERVE: u32 = 0x0000_2000;
    pub const MEM_RELEASE: u32 = 0x0000_8000;
    pub const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const WRITE_WATCH_FLAG_RESET: u32 = 0x01;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(
            lp_address: *mut c_void,
            dw_size: usize,
            fl_allocation_type: u32,
            fl_protect: u32,
        ) -> *mut c_void;
        pub fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
        pub fn GetWriteWatch(
            dw_flags: u32,
            lp_base_address: *mut c_void,
            dw_region_size: usize,
            lp_addresses: *mut *mut c_void,
            lpdw_count: *mut usize,
            lpdw_granularity: *mut u32,
        ) -> u32;
        pub fn ResetWriteWatch(lp_base_address: *mut c_void, dw_region_size: usize) -> u32;
    }
}
