//! Queue and `COHERENT_SHM` super-slab lease allocation and RAII lease guards.

use super::protocol::BrokerLeaseReply;
use super::{
    BROKER_LEASE_MAGIC, BROKER_ONDEMAND_SLAB_MARKER, BROKER_STATUS_GRANTED, SUB_SLAB_CHUNK_SIZE,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Canonical adaptive `(super_slab_size, super_slab_count)` matching `helios-shm`, `helios-host`,
/// and `helios-vk-icd`.
pub use helios_shm::compute_super_slab_geometry;

/// Computes `super_slab_count` matching `helios-shm` & `helios-vk-icd`.
#[allow(dead_code)]
pub fn compute_super_slab_count(coherent_heap_size: u64) -> u32 {
    compute_super_slab_geometry(coherent_heap_size).1
}

/// Builds a bitmask with the lowest `count` bits set (`0..=32`) without shift overflow.
#[inline]
const fn chunk_bits_mask(count: u8) -> u32 {
    if count == 0 {
        0
    } else if count >= 32 {
        u32::MAX
    } else {
        u32::MAX >> (32 - count)
    }
}

/// Computes the bitmask for `count` contiguous chunks starting at `start_chunk` without overflow.
#[inline]
const fn chunk_run_bits(start_chunk: u8, count: u8) -> u32 {
    match chunk_bits_mask(count).checked_shl(start_chunk as u32) {
        Some(bits) => bits,
        None => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeasedChunk {
    slab_id: u16,
    start_chunk: u8,
    chunk_count: u8,
}

#[derive(Clone, Debug)]
struct ActiveLease {
    queue_id: u32,
    slab_id: Option<u32>,
    chunks: Vec<LeasedChunk>,
}

/// Tracks disjoint SPSC queue indices and `COHERENT_SHM` super-slab / 8 MiB sub-slab partitions
/// across guest processes.
#[derive(Debug)]
pub struct LeaseManager {
    shm_len: u64,
    has_slabs: bool,
    chunks_per_slab: u8,
    generation: u64,
    next_lease_id: u64,
    free_queues: Vec<u32>,
    quarantined_queues: Vec<u32>,
    free_slabs: Vec<u32>,
    /// Per-slab bitmask of free `SUB_SLAB_CHUNK_SIZE` (8 MiB) chunks (`bit c == 1` => free).
    slab_chunk_free: Vec<u32>,
    active: HashMap<u64, ActiveLease>,
}

impl LeaseManager {
    #[allow(dead_code)]
    pub fn new(total_queues: u32, total_slabs: u32, shm_len: u64) -> Self {
        Self::new_with_slab_size(total_queues, total_slabs, 32 * 1024 * 1024, shm_len)
    }

    pub fn new_with_slab_size(
        total_queues: u32,
        total_slabs: u32,
        super_slab_size: u64,
        shm_len: u64,
    ) -> Self {
        let chunks_per_slab = ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 32)) as u8;
        let full_mask = chunk_bits_mask(chunks_per_slab);
        Self {
            shm_len,
            has_slabs: total_slabs > 0,
            chunks_per_slab,
            generation: 1,
            next_lease_id: 1,
            free_queues: (0..total_queues).rev().collect(),
            quarantined_queues: Vec::new(),
            free_slabs: (0..total_slabs).rev().collect(),
            slab_chunk_free: vec![full_mask; total_slabs as usize],
            active: HashMap::new(),
        }
    }

    /// Monotonic host-epoch generation incremented atomically inside `reset_geometry`.
    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Queues quarantined in the current host epoch after a failed/timed-out crash reclaim.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn quarantined_queues(&self) -> &[u32] {
        &self.quarantined_queues
    }

    /// Attempts to grant a disjoint SPSC SHM queue (plus a disjoint `COHERENT_SHM` super-slab
    /// whenever one is available). Used by static-slab clients (e.g. Windows Named Pipe broker).
    #[allow(dead_code)]
    pub fn acquire(&mut self) -> (Option<u64>, BrokerLeaseReply) {
        let Some(queue_id) = self.free_queues.pop() else {
            return (None, BrokerLeaseReply::overflow(self.shm_len));
        };
        let slab_id = if self.has_slabs {
            self.free_slabs.pop()
        } else {
            None
        };
        if let Some(s) = slab_id {
            if let Some(mask) = self.slab_chunk_free.get_mut(s as usize) {
                *mask = 0;
            }
        }
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        self.active.insert(
            lease_id,
            ActiveLease {
                queue_id,
                slab_id,
                chunks: Vec::new(),
            },
        );
        let reply = BrokerLeaseReply {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_GRANTED,
            queue_start: queue_id,
            queue_count: 1,
            slab_start: slab_id.unwrap_or(0),
            slab_count: u32::from(slab_id.is_some()),
            shm_len: self.shm_len,
        };
        (Some(lease_id), reply)
    }

    /// Grants a disjoint SPSC SHM queue with **zero** upfront SHM slab reservation: processes that
    /// only probe GPUs or stay idle hold `0 B` of `COHERENT_SHM`, while active processes lease
    /// aligned `8 / 16 / 32 MiB` sub-slab chunks on demand via `acquire_chunk()`.
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn acquire_ondemand(&mut self) -> (Option<u64>, BrokerLeaseReply) {
        let Some(queue_id) = self.free_queues.pop() else {
            return (None, BrokerLeaseReply::overflow(self.shm_len));
        };
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        self.active.insert(
            lease_id,
            ActiveLease {
                queue_id,
                slab_id: None,
                chunks: Vec::new(),
            },
        );
        let reply = BrokerLeaseReply {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_GRANTED,
            queue_start: queue_id,
            queue_count: 1,
            slab_start: if self.has_slabs {
                BROKER_ONDEMAND_SLAB_MARKER
            } else {
                0
            },
            slab_count: 0,
            shm_len: self.shm_len,
        };
        (Some(lease_id), reply)
    }

    /// Atomically verifies `self.generation == expected_generation` under the same lock as
    /// `acquire_ondemand()`, returning `None` if `helios-host` restarted and bumped the generation.
    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn acquire_ondemand_for_generation(
        &mut self,
        expected_generation: u64,
    ) -> Option<(Option<u64>, BrokerLeaseReply)> {
        if self.generation != expected_generation {
            return None;
        }
        Some(self.acquire_ondemand())
    }

    /// Dynamically leases a naturally-aligned power-of-two run of `SUB_SLAB_CHUNK_SIZE` (8 MiB)
    /// chunks within a single host super-slab for `lease_id`.
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn acquire_chunk(&mut self, lease_id: u64, min_bytes: u64) -> Option<(u16, u32, u16)> {
        if !self.has_slabs || !self.active.contains_key(&lease_id) {
            return None;
        }
        let raw_chunks = min_bytes.max(1).div_ceil(SUB_SLAB_CHUNK_SIZE);
        let need_u64 = raw_chunks.next_power_of_two();
        if need_u64 > self.chunks_per_slab as u64 {
            return None;
        }
        let need = need_u64 as u8;
        let full_mask = chunk_bits_mask(self.chunks_per_slab);
        let run_mask = chunk_bits_mask(need);
        let chunks_per_slab = self.chunks_per_slab;

        // Best-fit pass for sub-slab requests (`need < chunks_per_slab`): pack into already-
        // partially-allocated slabs first so pristine empty super-slabs stay unfragmented for
        // large 64/128 MiB allocations and host `ensure_slab()` avoids pinning extra super-slabs.
        let passes: &[bool] = if need < chunks_per_slab {
            &[true, false]
        } else {
            &[false]
        };

        for &partial_only in passes {
            for (s_idx, mask) in self.slab_chunk_free.iter_mut().enumerate() {
                let is_pristine = *mask == full_mask;
                if partial_only == is_pristine {
                    continue;
                }
                let mut c = 0u8;
                while c.saturating_add(need) <= chunks_per_slab {
                    let bits = run_mask.checked_shl(c as u32).unwrap_or(0);
                    if bits != 0 && (*mask & bits) == bits {
                        *mask &= !bits;
                        let chunk = LeasedChunk {
                            slab_id: s_idx as u16,
                            start_chunk: c,
                            chunk_count: need,
                        };
                        if let Some(lease) = self.active.get_mut(&lease_id) {
                            lease.chunks.push(chunk);
                        }
                        let base_offset = (c as u32) * (SUB_SLAB_CHUNK_SIZE as u32);
                        return Some((s_idx as u16, base_offset, need as u16));
                    }
                    // Step by `need` so `base_offset` is naturally aligned to `need * 8 MiB`.
                    c = c.saturating_add(need);
                }
            }
        }
        None
    }

    /// Releases a previously leased sub-slab chunk range back to the shared free pool.
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn release_chunk(
        &mut self,
        lease_id: u64,
        slab_id: u16,
        base_offset: u32,
        chunk_count: u16,
    ) -> bool {
        if !base_offset.is_multiple_of(SUB_SLAB_CHUNK_SIZE as u32) {
            return false;
        }
        let start_chunk = (base_offset / (SUB_SLAB_CHUNK_SIZE as u32)) as u8;
        let target = LeasedChunk {
            slab_id,
            start_chunk,
            chunk_count: chunk_count as u8,
        };
        let Some(lease) = self.active.get_mut(&lease_id) else {
            return false;
        };
        let Some(pos) = lease.chunks.iter().position(|c| *c == target) else {
            return false;
        };
        lease.chunks.swap_remove(pos);
        if let Some(mask) = self.slab_chunk_free.get_mut(slab_id as usize) {
            let bits = chunk_run_bits(target.start_chunk, target.chunk_count);
            *mask |= bits;
        }
        true
    }

    /// Reclaims a lease (queue + static slab + ALL dynamic chunks) on client disconnect/crash.
    #[allow(dead_code)]
    pub fn release(&mut self, lease_id: u64) {
        self.release_with_quarantine(lease_id, false);
    }

    /// Reclaims a lease on client disconnect/crash; when `quarantine_queue` is `true`, the queue
    /// is quarantined (NOT returned to `free_queues`) until the next `helios-host` restart so no
    /// future client can collide with an un-reclaimed host context or corrupted SPSC ring.
    pub fn release_with_quarantine(&mut self, lease_id: u64, quarantine_queue: bool) {
        if let Some(lease) = self.active.remove(&lease_id) {
            if quarantine_queue {
                if !self.quarantined_queues.contains(&lease.queue_id) {
                    self.quarantined_queues.push(lease.queue_id);
                }
            } else {
                self.free_queues.push(lease.queue_id);
                self.free_queues.sort_unstable_by(|a, b| b.cmp(a));
            }
            if let Some(s) = lease.slab_id {
                self.free_slabs.push(s);
                self.free_slabs.sort_unstable_by(|a, b| b.cmp(a));
                if let Some(mask) = self.slab_chunk_free.get_mut(s as usize) {
                    *mask = chunk_bits_mask(self.chunks_per_slab);
                }
            }
            for ch in lease.chunks {
                if let Some(mask) = self.slab_chunk_free.get_mut(ch.slab_id as usize) {
                    let bits = chunk_run_bits(ch.start_chunk, ch.chunk_count);
                    *mask |= bits;
                }
            }
        }
    }

    /// Resets all queues, slabs, and active leases after a `helios-host` restart while bumping
    /// `generation` atomically under `mgr.lock()` and keeping `next_lease_id` strictly monotonic
    /// so late `Drop` of stale `LeaseGuard`s from the previous host epoch cannot release new leases.
    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn reset_geometry(
        &mut self,
        total_queues: u32,
        total_slabs: u32,
        super_slab_size: u64,
    ) -> u64 {
        let chunks_per_slab = ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 32)) as u8;
        let full_mask = chunk_bits_mask(chunks_per_slab);
        self.generation = self.generation.saturating_add(1);
        self.has_slabs = total_slabs > 0;
        self.chunks_per_slab = chunks_per_slab;
        self.free_queues = (0..total_queues).rev().collect();
        self.quarantined_queues.clear();
        self.free_slabs = (0..total_slabs).rev().collect();
        self.slab_chunk_free = vec![full_mask; total_slabs as usize];
        self.active.clear();
        self.generation
    }

    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// RAII lease guard ensuring crashed or exiting client threads always release their SHM queue/slabs.
pub struct LeaseGuard {
    mgr: Arc<Mutex<LeaseManager>>,
    lease_id: u64,
    quarantine_queue: bool,
}

impl LeaseGuard {
    #[allow(dead_code)]
    pub fn acquire(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr.lock().unwrap_or_else(|e| e.into_inner()).acquire();
        let guard = id_opt.map(|lease_id| Self {
            mgr,
            lease_id,
            quarantine_queue: false,
        });
        (guard, reply)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn acquire_ondemand(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire_ondemand();
        let guard = id_opt.map(|lease_id| Self {
            mgr,
            lease_id,
            quarantine_queue: false,
        });
        (guard, reply)
    }

    /// Acquires an on-demand lease iff `LeaseManager::generation()` still equals `expected_generation`
    /// under the same `mgr.lock()` critical section; returns `None` on host-restart generation mismatch.
    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn acquire_ondemand_for_generation(
        mgr: Arc<Mutex<LeaseManager>>,
        expected_generation: u64,
    ) -> Option<(Option<Self>, BrokerLeaseReply)> {
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire_ondemand_for_generation(expected_generation)?;
        let guard = id_opt.map(|lease_id| Self {
            mgr,
            lease_id,
            quarantine_queue: false,
        });
        Some((guard, reply))
    }

    /// Marks this lease's queue as quarantined so `Drop` will NOT return it to `free_queues`.
    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn quarantine_queue(&mut self) {
        self.quarantine_queue = true;
    }

    #[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
    pub fn lease_id(&self) -> u64 {
        self.lease_id
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let mut g = self.mgr.lock().unwrap_or_else(|e| e.into_inner());
        g.release_with_quarantine(self.lease_id, self.quarantine_queue);
    }
}
