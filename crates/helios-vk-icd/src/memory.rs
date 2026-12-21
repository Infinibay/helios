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
const SHADOW_PAGE_SIZE: usize = 256;

/// Fast, non-cryptographic 64-bit word-mixing hash for 4 KiB `HostShadow` dirty-page tracking.
#[inline]
fn hash_shadow_page(bytes: &[u8]) -> u64 {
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

/// Scans `buf[start..end]` in 4 KiB pages, updates `page_hashes` for any changed pages, and
/// returns minimal coalesced `(byte_offset, bytes)` ranges strictly within `[start..end]`.
fn collect_dirty_shadow_ranges(
    buf: &[u8],
    page_hashes: &mut [u64],
    start: usize,
    end: usize,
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
                Some(_) if cs <= run_end => {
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

/// One power-of-two buddy allocator governing a single `super_slab_size` (`16..=64 MiB`) slab.
#[derive(Debug)]
struct SuperSlabBuddy {
    slab_id: u16,
    base_offset: u64,
    slab_size: u64,
    max_order: usize,
    /// `free_lists[order]` holds byte offsets (relative to `base_offset`) for blocks of size `4096 << order`.
    free_lists: Vec<Vec<u64>>,
}

impl SuperSlabBuddy {
    fn new(slab_id: u16, slab_size: u64) -> Self {
        Self::new_at(slab_id, 0, slab_size)
    }

    fn new_at(slab_id: u16, base_offset: u64, slab_size: u64) -> Self {
        debug_assert!(slab_size.is_power_of_two() && slab_size >= SLAB_GRANULARITY);
        let max_order = (slab_size / SLAB_GRANULARITY).trailing_zeros() as usize;
        let mut free_lists = vec![Vec::new(); max_order + 1];
        free_lists[max_order].push(0);
        Self {
            slab_id,
            base_offset,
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
        Some((self.base_offset + offset, target))
    }

    fn free(&mut self, offset: u64, mut order: usize) {
        let mut offset = offset.saturating_sub(self.base_offset);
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

/// Callback used by `SharedShmPool` to lease an aligned sub-slab chunk (`(slab_id, base_offset, size)`)
/// on demand from `helios-guest-agent` when existing buddies cannot satisfy an allocation.
pub type ShmChunkAcquirer = Arc<dyn Fn(u64) -> Option<(u16, u64, u64)> + Send + Sync>;
/// Callback used by `SharedShmPool` to return a completely coalesced excess chunk back to
/// `helios-guest-agent` so sibling processes can reuse it immediately.
pub type ShmChunkReleaser = Arc<dyn Fn(u16, u64, u64) + Send + Sync>;

/// Process-shared `COHERENT_SHM` super-slab buddy & Tier 2 sub-page allocator so multiple
/// `VkDevice`s sharing a single `TransportClient` within the same guest process never collide
/// on SHM slab offsets.
pub struct SharedShmPool {
    super_slab_size: u64,
    tier2_min_slot: Option<u64>,
    buddies: Vec<SuperSlabBuddy>,
    sub_bins: HashMap<u64, Vec<SubPageBin>>,
    quarantine_by_queue: HashMap<u16, VecDeque<(ShmBlockKind, u64)>>,
    chunk_acquirer: Option<ShmChunkAcquirer>,
    chunk_releaser: Option<ShmChunkReleaser>,
}

impl SharedShmPool {
    pub fn new(
        slab_size: u64,
        slab_id_base: u16,
        slab_count: u32,
        max_coherent_buffer_alignment: u64,
        min_memory_map_alignment: u64,
    ) -> Self {
        Self::new_with_dynamic_chunks(
            slab_size,
            slab_id_base,
            slab_count,
            max_coherent_buffer_alignment,
            min_memory_map_alignment,
            None,
            None,
        )
    }

    pub fn new_with_dynamic_chunks(
        slab_size: u64,
        slab_id_base: u16,
        slab_count: u32,
        max_coherent_buffer_alignment: u64,
        min_memory_map_alignment: u64,
        chunk_acquirer: Option<ShmChunkAcquirer>,
        chunk_releaser: Option<ShmChunkReleaser>,
    ) -> Self {
        let buddies = (0..slab_count as u16)
            .map(|i| SuperSlabBuddy::new(slab_id_base.saturating_add(i), slab_size))
            .collect();
        let tier2_min_slot =
            compute_tier2_min_slot(max_coherent_buffer_alignment, min_memory_map_alignment);
        Self {
            super_slab_size: slab_size,
            tier2_min_slot,
            buddies,
            sub_bins: HashMap::new(),
            quarantine_by_queue: HashMap::new(),
            chunk_acquirer,
            chunk_releaser,
        }
    }

    pub fn drain_quarantine(&mut self, mut consumed_fn: impl FnMut(u16) -> u64) {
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
        // Release excess completely-coalesced dynamic chunks back to the broker, keeping at most
        // one warm chunk per active process so steady-state frame allocations stay zero-syscall.
        if let Some(ref releaser) = self.chunk_releaser {
            let mut idx = 0;
            while idx < self.buddies.len() && self.buddies.len() > 1 {
                if self.buddies[idx].is_fully_coalesced() {
                    let b = self.buddies.swap_remove(idx);
                    releaser(b.slab_id, b.base_offset, b.slab_size);
                } else {
                    idx += 1;
                }
            }
        }
    }

    fn find_buddy_mut(&mut self, slab_id: u16, offset: u64) -> Option<&mut SuperSlabBuddy> {
        self.buddies.iter_mut().find(|b| {
            b.slab_id == slab_id
                && offset >= b.base_offset
                && offset < b.base_offset.saturating_add(b.slab_size)
        })
    }

    fn release_block_now(&mut self, block: ShmBlockKind) {
        match block {
            ShmBlockKind::Buddy {
                slab_id,
                offset,
                order,
            } => {
                if let Some(b) = self.find_buddy_mut(slab_id, offset) {
                    b.free(offset, order);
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
                    if let Some(b) = self.find_buddy_mut(slab_id, page_offset) {
                        b.free(page_offset, 0);
                    }
                }
            }
        }
    }

    fn try_grow_dynamic_chunk(&mut self, min_bytes: u64) -> bool {
        let Some(ref acq) = self.chunk_acquirer else {
            return false;
        };
        let Some((slab_id, base_offset, chunk_size)) = acq(min_bytes) else {
            return false;
        };
        if !chunk_size.is_power_of_two() || chunk_size < SLAB_GRANULARITY {
            return false;
        }
        self.buddies
            .push(SuperSlabBuddy::new_at(slab_id, base_offset, chunk_size));
        true
    }

    fn alloc_block(
        &mut self,
        size: u64,
        consumed_fn: impl FnMut(u16) -> u64,
    ) -> Option<(u16, u64, ShmBlockKind)> {
        if size == 0 || size > self.super_slab_size {
            return None;
        }
        self.drain_quarantine(consumed_fn);

        // Tier 2 sub-page slab fast path for small allocations (`<= 2048 B`).
        if let Some(min_slot) = self.tier2_min_slot {
            if size <= SLAB_GRANULARITY / 2 {
                let slot_size = size.max(min_slot).next_power_of_two();
                if slot_size < SLAB_GRANULARITY {
                    for attempt in 0..2 {
                        let bins = self.sub_bins.entry(slot_size).or_default();
                        for bin in bins.iter_mut() {
                            if let Some((slot_idx, slab_offset)) = bin.alloc_slot() {
                                return Some((
                                    bin.slab_id,
                                    slab_offset,
                                    ShmBlockKind::SubPage {
                                        slab_id: bin.slab_id,
                                        page_offset: bin.page_offset,
                                        slot_size,
                                        slot_idx,
                                    },
                                ));
                            }
                        }
                        for buddy in &mut self.buddies {
                            if let Some((page_offset, _)) = buddy.alloc(SLAB_GRANULARITY) {
                                let slab_id = buddy.slab_id;
                                let mut new_bin =
                                    SubPageBin::new(slab_id, page_offset, slot_size);
                                let (slot_idx, slab_offset) = new_bin.alloc_slot()?;
                                bins.push(new_bin);
                                return Some((
                                    slab_id,
                                    slab_offset,
                                    ShmBlockKind::SubPage {
                                        slab_id,
                                        page_offset,
                                        slot_size,
                                        slot_idx,
                                    },
                                ));
                            }
                        }
                        if attempt == 0 && self.try_grow_dynamic_chunk(SLAB_GRANULARITY) {
                            continue;
                        }
                        return None;
                    }
                }
            }
        }

        // Tier 1 power-of-two buddy allocation (`4 KiB ..= super_slab_size`), leasing a new
        // on-demand 8/16/32 MiB chunk from the broker if existing buddies are full.
        for attempt in 0..2 {
            for buddy in &mut self.buddies {
                if let Some((slab_offset, order)) = buddy.alloc(size) {
                    let slab_id = buddy.slab_id;
                    return Some((
                        slab_id,
                        slab_offset,
                        ShmBlockKind::Buddy {
                            slab_id,
                            offset: slab_offset,
                            order,
                        },
                    ));
                }
            }
            if attempt == 0 && self.try_grow_dynamic_chunk(size) {
                continue;
            }
            break;
        }
        None
    }

    fn quarantine_block(&mut self, block: ShmBlockKind, origin_queue: u16, destroy_seq: u64) {
        self.quarantine_by_queue
            .entry(origin_queue)
            .or_default()
            .push_back((block, destroy_seq));
    }

    #[cfg(test)]
    pub fn is_fully_coalesced(&self) -> bool {
        self.quarantine_by_queue.is_empty()
            && self.sub_bins.values().all(|v| v.is_empty())
            && self.buddies.iter().all(|b| b.is_fully_coalesced())
    }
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
        let shm_pool = active.then(|| {
            Arc::new(Mutex::new(SharedShmPool::new(
                slab_size,
                eff_base,
                slab_count,
                max_coherent_buffer_alignment,
                min_memory_map_alignment,
            )))
        });
        Self::new_with_shared_pool(
            heap_raw,
            coherent_memory_type_index,
            shm_pool,
        )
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
    pub fn mark_pending_gpu_readback_range(
        &mut self,
        handle: HeliosHandle,
        offset: u64,
        len: u64,
    ) {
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
                pool.lock().quarantine_block(block, origin_queue, destroy_seq);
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
        // 228 MiB heap inside a 256 MiB SHM -> 7 x 32 MiB slabs
        assert_eq!(compute_super_slab_geometry(228 * 1024 * 1024), (32 * 1024 * 1024, 7));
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

    #[test]
    fn page_dirty_shadow_flush_uploads_only_modified_pages_and_allows_sibling_suballoc() {
        let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
        let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        // Large 128 KiB sub-allocated DXVK chunk (32 pages of 4 KiB).
        mgr.register_host_alloc(h_chunk, 128 * 1024, 0, true);
        let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 128 * 1024).unwrap();
        assert!(!is_shm);

        // First submit with 0 CPU writes -> 0 bytes uploaded!
        assert!(mgr.flush_all_mapped_shadows().is_empty());

        // Mark pending GPU readback on chunk (e.g. sub-buffer A at page 0), while CPU writes
        // a new texture into sibling sub-buffer B at pages 10..12!
        mgr.mark_pending_gpu_readback(h_chunk);
        unsafe {
            core::ptr::write_bytes(ptr.add(10 * 4096), 0xEE, 2 * 4096);
        }
        let flushes = mgr.flush_all_mapped_shadows();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].1, 10 * 4096);
        assert_eq!(flushes[0].2.len(), 2 * 4096);

        // Next submit with no new CPU writes -> 0 bytes uploaded!
        assert!(mgr.flush_all_mapped_shadows().is_empty());
    }

    #[test]
    fn shared_shm_pool_prevents_offset_collisions_across_devices() {
        let mut backing = vec![0u8; 32 * 1024 * 1024];
        let pool = Arc::new(Mutex::new(SharedShmPool::new(
            32 * 1024 * 1024,
            0,
            1,
            256,
            64,
        )));
        let mut dev1 = GuestMemoryManager::new_with_shared_pool(
            Some((backing.as_mut_ptr(), backing.len())),
            1,
            Some(pool.clone()),
        );
        let mut dev2 = GuestMemoryManager::new_with_shared_pool(
            Some((backing.as_mut_ptr(), backing.len())),
            1,
            Some(pool.clone()),
        );
        let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 2, 1, 0);
        let (s1, o1) = dev1.try_alloc_shm(h1, 8 * 1024 * 1024, |_| 0).unwrap();
        let (s2, o2) = dev2.try_alloc_shm(h2, 8 * 1024 * 1024, |_| 0).unwrap();
        assert_eq!(s1, 0);
        assert_eq!(s2, 0);
        assert_ne!(o1, o2, "sibling VkDevices in same process must get disjoint SHM offsets");
        drop(dev1);
        drop(dev2);
        assert!(pool.lock().is_fully_coalesced());
    }

    #[test]
    fn shared_shm_pool_dynamic_chunk_growth_and_reclaim() {
        let next_off = Arc::new(Mutex::new(0u64));
        let released = Arc::new(Mutex::new(Vec::<(u16, u64, u64)>::new()));
        let next_off_c = next_off.clone();
        let released_c = released.clone();
        let acq: ShmChunkAcquirer = Arc::new(move |min_bytes: u64| {
            let chunk_sz = (min_bytes.div_ceil(8 * 1024 * 1024).next_power_of_two()) * 8 * 1024 * 1024;
            let mut off = next_off_c.lock();
            if *off + chunk_sz > 32 * 1024 * 1024 {
                return None;
            }
            let base = *off;
            *off += chunk_sz;
            Some((0u16, base, chunk_sz))
        });
        let rel: ShmChunkReleaser = Arc::new(move |slab_id, base, size| {
            released_c.lock().push((slab_id, base, size));
        });

        let mut backing = vec![0u8; 32 * 1024 * 1024];
        let pool = Arc::new(Mutex::new(SharedShmPool::new_with_dynamic_chunks(
            32 * 1024 * 1024,
            0,
            0, // Start with 0 upfront chunks!
            256,
            64,
            Some(acq),
            Some(rel),
        )));
        let mut dev = GuestMemoryManager::new_with_shared_pool(
            Some((backing.as_mut_ptr(), backing.len())),
            1,
            Some(pool.clone()),
        );
        // Idle device acquired 0 chunks so far!
        assert_eq!(*next_off.lock(), 0);

        // Two 8 MiB allocations grow dynamically to two 8 MiB chunks!
        let h1 = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        let h2 = HeliosHandle::pack(HandleType::DeviceMemory, 2, 1, 0);
        let (s1, o1) = dev.try_alloc_shm(h1, 8 * 1024 * 1024, |_| 0).unwrap();
        let (s2, o2) = dev.try_alloc_shm(h2, 8 * 1024 * 1024, |_| 0).unwrap();
        assert_eq!((s1, o1), (0, 0));
        assert_eq!((s2, o2), (0, 8 * 1024 * 1024));

        // Free both and drain quarantine -> excess 2nd chunk released back to broker, 1 warm kept!
        dev.free_memory(h1, 0, 1);
        dev.free_memory(h2, 0, 1);
        dev.drain_quarantine(|_| 1);
        assert_eq!(released.lock().len(), 1);
        assert!(pool.lock().is_fully_coalesced());
    }

    #[test]
    fn range_accurate_gpu_readback_only_pulls_written_sub_buffer_without_clobbering_siblings() {
        let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
        let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        // Simulate a 128 KiB DXVK persistently mapped HostShadow memory chunk containing:
        // - Buffer A at [4096..4160): 64 B query pool readback destination
        // - Buffer B at [65536..69632): 4 KiB sibling CPU->GPU upload buffer
        mgr.register_host_alloc(h_chunk, 128 * 1024, 0, true);
        let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 128 * 1024).unwrap();
        assert!(!is_shm);

        mgr.mark_pending_gpu_readback_range(h_chunk, 4096, 64);
        // SAFETY: `ptr` covers 128 KiB of valid shadow memory.
        unsafe {
            core::ptr::write_bytes(ptr.add(65536), 0xAB, 4096);
        }

        // Fence completion must ONLY pull [4096..4160) (64 bytes), NOT the whole 128 KiB chunk!
        let readbacks = mgr.take_pending_gpu_readback_shadows();
        assert_eq!(readbacks, vec![(h_chunk, 4096, 64)]);

        // Applying host readback bytes to Buffer A must leave Buffer B untouched and dirty for next submit!
        mgr.write_shadow_range(h_chunk, 4096, &[0x42u8; 64]);
        let flushes = mgr.flush_all_mapped_shadows();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].0, h_chunk);
        assert_eq!(flushes[0].1, 65536);
        assert_eq!(flushes[0].2, vec![0xABu8; 4096]);
    }

    #[test]
    fn gpu_readback_preserves_concurrent_cpu_dirty_blocks_in_same_buffer() {
        let mut mgr = GuestMemoryManager::new(None, false, 0, 0, 0, 256, 64);
        let h_chunk = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
        mgr.register_host_alloc(h_chunk, 16 * 1024, 0, true);
        let (ptr, is_shm) = mgr.map_memory(h_chunk, 0, 16 * 1024).unwrap();
        assert!(!is_shm);

        // CPU writes a fresh UBO into [512..768) while an overlapping GPU readback arrives for [0..1024).
        unsafe {
            core::ptr::write_bytes(ptr.add(512), 0x77, 256);
        }
        let stale_host = vec![0xCDu8; 1024];
        mgr.write_shadow_range_preserving_cpu_dirty(h_chunk, 0, &stale_host);

        // Untouched blocks [0..512) and [768..1024) must receive the GPU readback bytes,
        // while CPU-dirty block [512..768) MUST retain 0x77 and still flush on the next submit!
        let snap = unsafe { core::slice::from_raw_parts(ptr, 1024) };
        assert!(snap[0..512].iter().all(|&b| b == 0xCD));
        assert!(snap[512..768].iter().all(|&b| b == 0x77));
        assert!(snap[768..1024].iter().all(|&b| b == 0xCD));

        let flushes = mgr.flush_all_mapped_shadows();
        assert_eq!(flushes.len(), 1);
        assert_eq!(flushes[0].0, h_chunk);
        assert_eq!(flushes[0].1, 512);
        assert_eq!(flushes[0].2, vec![0x77u8; 256]);
    }
}
