//! Client-side `COHERENT_SHM` dynamic `16..=64 MiB` super-slab buddy + alignment-clamped
//! Tier 2 sub-page slab allocator (with `consumed_cmd_seq` quarantine) and transparent
//! dirty-range shadow-buffer fallback (Spec 03 §2).

use helios_proto::handle::HeliosHandle;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub const SLAB_GRANULARITY: u64 = 4096;
pub const MIN_SUPER_SLAB_SIZE: u64 = 16 * 1024 * 1024;
pub const MAX_SUPER_SLAB_SIZE: u64 = 32 * 1024 * 1024;
pub(super) const SHADOW_PAGE_SIZE: usize = 256;

/// Fast, non-cryptographic 64-bit word-mixing hash for 256-byte `HostShadow` dirty-block tracking.
#[inline]
pub(super) fn hash_shadow_page(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let (chunks, rem) = bytes.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        h ^= w;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h ^= tail;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27);
    }
    h ^ (h >> 33)
}

fn compute_page_hashes(buf: &[u8]) -> Vec<u64> {
    let pages = buf.len().div_ceil(SHADOW_PAGE_SIZE);
    let mut hashes = Vec::with_capacity(pages);
    for page in buf.chunks(SHADOW_PAGE_SIZE) {
        hashes.push(hash_shadow_page(page));
    }
    hashes
}

/// Initializes `page_hashes` for a freshly zero-allocated `len`-byte `HostShadow` buffer in O(1)
/// hashing work without touching demand-zero OS pages (preserving clean `MEM_WRITE_WATCH` state).
fn compute_zero_page_hashes(len: usize) -> Vec<u64> {
    if len == 0 {
        return Vec::new();
    }
    const ZERO_BLOCK: [u8; SHADOW_PAGE_SIZE] = [0u8; SHADOW_PAGE_SIZE];
    let full_hash = hash_shadow_page(&ZERO_BLOCK);
    let pages = len.div_ceil(SHADOW_PAGE_SIZE);
    let mut hashes = vec![full_hash; pages];
    let rem = len % SHADOW_PAGE_SIZE;
    if rem != 0 {
        if let Some(last) = hashes.last_mut() {
            *last = hash_shadow_page(&ZERO_BLOCK[..rem]);
        }
    }
    hashes
}

fn update_page_hashes_range(buf: &[u8], page_hashes: &mut [u64], start: usize, end: usize) {
    if start >= end || buf.is_empty() {
        return;
    }
    let first_page = start / SHADOW_PAGE_SIZE;
    let last_page = (end - 1) / SHADOW_PAGE_SIZE;
    for p in first_page..=last_page.min(page_hashes.len().saturating_sub(1)) {
        let ps = p * SHADOW_PAGE_SIZE;
        let pe = (ps + SHADOW_PAGE_SIZE).min(buf.len());
        page_hashes[p] = hash_shadow_page(&buf[ps..pe]);
    }
}

/// Inserts `[start, end)` into a sorted, coalesced list of half-open byte intervals.
fn merge_byte_range(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    ranges.push((start, end));
    ranges.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    *ranges = merged;
}

/// Extracts all sub-intervals of `ranges` intersecting `[win_start, win_end)` as `(offset, size)`
/// pairs and removes ONLY the covered portions from `ranges`, preserving unread sibling ranges.
fn take_overlapping_ranges(
    ranges: &mut Vec<(u64, u64)>,
    win_start: u64,
    win_end: u64,
) -> Vec<(u64, u64)> {
    if win_start >= win_end || ranges.is_empty() {
        return Vec::new();
    }
    let mut taken = Vec::new();
    let mut remaining = Vec::with_capacity(ranges.len());
    for (s, e) in ranges.drain(..) {
        let is = s.max(win_start);
        let ie = e.min(win_end);
        if is < ie {
            taken.push((is, ie - is));
            if s < is {
                remaining.push((s, is));
            }
            if ie < e {
                remaining.push((ie, e));
            }
        } else {
            remaining.push((s, e));
        }
    }
    *ranges = remaining;
    taken
}

/// Scans `buf[start..end]` in 256-byte blocks, updates `page_hashes` for any changed blocks, and
/// returns coalesced `(byte_offset, bytes)` ranges strictly within `[start..end]`.
/// Gaps up to `max_merge_gap` bytes between dirty blocks are bridged into a single contiguous range
/// (caller must pass `0` when `pending_readback_ranges` is non-empty).
fn collect_dirty_shadow_ranges(
    buf: &[u8],
    page_hashes: &mut [u64],
    start: usize,
    end: usize,
    max_merge_gap: usize,
) -> Vec<(u64, Vec<u8>)> {
    let end = end.min(buf.len());
    if start >= end || page_hashes.is_empty() {
        return Vec::new();
    }
    let first_page = start / SHADOW_PAGE_SIZE;
    let last_page = (end - 1) / SHADOW_PAGE_SIZE;
    let mut ranges: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;

    for p in first_page..=last_page.min(page_hashes.len().saturating_sub(1)) {
        let ps = p * SHADOW_PAGE_SIZE;
        let pe = (ps + SHADOW_PAGE_SIZE).min(buf.len());
        let h = hash_shadow_page(&buf[ps..pe]);
        if h != page_hashes[p] {
            page_hashes[p] = h;
            let cs = ps.max(start);
            let ce = pe.min(end);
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
    if let Some(rs) = run_start {
        ranges.push((rs as u64, buf[rs..run_end].to_vec()));
    }
    ranges
}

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

mod buddy;
mod manager;
mod shadow_sync;
#[cfg(test)]
mod tests;
mod write_watch;

pub use buddy::{SharedShmPool, ShmChunkAcquirer, ShmChunkReleaser};
pub use manager::GuestMemoryManager;
