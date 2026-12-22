//! Queue and `COHERENT_SHM` super-slab lease allocation and RAII lease guards.

use super::protocol::BrokerLeaseReply;
use super::{
    BROKER_LEASE_MAGIC, BROKER_ONDEMAND_SLAB_MARKER, BROKER_STATUS_GRANTED, SUB_SLAB_CHUNK_SIZE,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Computes `(super_slab_size, super_slab_count)` matching Spec 03 §2.1.1 & `helios-vk-icd`.
pub fn compute_super_slab_geometry(coherent_heap_size: u64) -> (u64, u32) {
    const MIN_SLAB: u64 = 16 * 1024 * 1024;
    const MAX_SLAB: u64 = 32 * 1024 * 1024;
    if coherent_heap_size < MIN_SLAB {
        return (0, 0);
    }
    let largest_pow2 = 1u64 << (63 - coherent_heap_size.leading_zeros());
    let slab_size = largest_pow2.clamp(MIN_SLAB, MAX_SLAB);
    (slab_size, (coherent_heap_size / slab_size) as u32)
}

/// Computes `super_slab_count` matching Spec 03 §2.1.1 & `helios-vk-icd`.
#[allow(dead_code)]
pub fn compute_super_slab_count(coherent_heap_size: u64) -> u32 {
    compute_super_slab_geometry(coherent_heap_size).1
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
    next_lease_id: u64,
    free_queues: Vec<u32>,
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
        let chunks_per_slab = ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 16)) as u8;
        let full_mask = (1u32 << chunks_per_slab) - 1;
        Self {
            shm_len,
            has_slabs: total_slabs > 0,
            chunks_per_slab,
            next_lease_id: 1,
            free_queues: (0..total_queues).rev().collect(),
            free_slabs: (0..total_slabs).rev().collect(),
            slab_chunk_free: vec![full_mask; total_slabs as usize],
            active: HashMap::new(),
        }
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
        let run_mask = (1u32 << need) - 1;

        for (s_idx, mask) in self.slab_chunk_free.iter_mut().enumerate() {
            let mut c = 0u8;
            while c.saturating_add(need) <= self.chunks_per_slab {
                let bits = run_mask << c;
                if (*mask & bits) == bits {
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
            let bits = ((1u32 << target.chunk_count) - 1) << target.start_chunk;
            *mask |= bits;
        }
        true
    }

    /// Reclaims a lease (queue + static slab + ALL dynamic chunks) on client disconnect/crash.
    pub fn release(&mut self, lease_id: u64) {
        if let Some(lease) = self.active.remove(&lease_id) {
            self.free_queues.push(lease.queue_id);
            self.free_queues.sort_unstable_by(|a, b| b.cmp(a));
            if let Some(s) = lease.slab_id {
                self.free_slabs.push(s);
                self.free_slabs.sort_unstable_by(|a, b| b.cmp(a));
                if let Some(mask) = self.slab_chunk_free.get_mut(s as usize) {
                    *mask = (1u32 << self.chunks_per_slab) - 1;
                }
            }
            for ch in lease.chunks {
                if let Some(mask) = self.slab_chunk_free.get_mut(ch.slab_id as usize) {
                    let bits = ((1u32 << ch.chunk_count) - 1) << ch.start_chunk;
                    *mask |= bits;
                }
            }
        }
    }

    /// Resets all queues, slabs, and active leases after a `helios-host` restart while keeping
    /// `next_lease_id` strictly monotonic so late `Drop` of stale `LeaseGuard`s from the previous
    /// host epoch cannot accidentally release a new epoch's leases!
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn reset_geometry(&mut self, total_queues: u32, total_slabs: u32, super_slab_size: u64) {
        let chunks_per_slab = ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 16)) as u8;
        let full_mask = (1u32 << chunks_per_slab) - 1;
        self.has_slabs = total_slabs > 0;
        self.chunks_per_slab = chunks_per_slab;
        self.free_queues = (0..total_queues).rev().collect();
        self.free_slabs = (0..total_slabs).rev().collect();
        self.slab_chunk_free = vec![full_mask; total_slabs as usize];
        self.active.clear();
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
}

impl LeaseGuard {
    #[allow(dead_code)]
    pub fn acquire(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr.lock().unwrap_or_else(|e| e.into_inner()).acquire();
        let guard = id_opt.map(|lease_id| Self { mgr, lease_id });
        (guard, reply)
    }

    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn acquire_ondemand(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire_ondemand();
        let guard = id_opt.map(|lease_id| Self { mgr, lease_id });
        (guard, reply)
    }

    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    pub fn lease_id(&self) -> u64 {
        self.lease_id
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let mut g = self.mgr.lock().unwrap_or_else(|e| e.into_inner());
        g.release(self.lease_id);
    }
}
