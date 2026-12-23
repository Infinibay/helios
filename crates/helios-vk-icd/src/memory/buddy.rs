//! `COHERENT_SHM` super-slab buddy allocator, sub-page bins, and `SharedShmPool`.

use super::*;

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
pub(super) enum ShmBlockKind {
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
    pub(super) super_slab_size: u64,
    pub(super) tier2_min_slot: Option<u64>,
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
        // Release excess completely-coalesced dynamic chunks back to the broker while keeping up
        // to 2 warm chunks per active process so transient per-frame DX12/Vulkan staging bursts
        // do not churn synchronous broker IPC round-trips.
        const WARM_DYNAMIC_CHUNKS_TO_KEEP: usize = 2;
        if let Some(ref releaser) = self.chunk_releaser {
            let mut idx = 0;
            while idx < self.buddies.len() && self.buddies.len() > WARM_DYNAMIC_CHUNKS_TO_KEEP {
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

    pub(super) fn release_block_now(&mut self, block: ShmBlockKind) {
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

    pub(super) fn alloc_block(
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
                                let mut new_bin = SubPageBin::new(slab_id, page_offset, slot_size);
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

    pub(super) fn quarantine_block(
        &mut self,
        block: ShmBlockKind,
        origin_queue: u16,
        destroy_seq: u64,
    ) {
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
