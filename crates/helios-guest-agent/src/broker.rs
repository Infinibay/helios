//! Multi-process SHM queue and `COHERENT_SHM` super-slab lease manager & IPC servers
//! (Linux Unix domain socket + `SCM_RIGHTS` FD passing; Windows Named Pipe broker).

use helios_shm::layout::FLAG_SYNC_REPLY;
use helios_shm::region::{ShmGuestSession, ShmRegion};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Reclaims any orphaned host contexts/devices owned by `queue_start..queue_start + queue_count`,
/// waits for the host completion ack (up to a bounded timeout), and drains/resyncs `comp_rx`
/// and `bulk_rx` before the broker returns the queue range to the free pool.
///
/// When `expected_epoch` is `Some(epoch)`, skips reclaiming if `helios-host` has already restarted
/// under a different `session_epoch` or shut down, preventing stale disconnect traffic from
/// landing in a newly initialized host session's queues.
pub fn reclaim_queues_for_epoch(
    region: &ShmRegion,
    queue_start: u32,
    queue_count: u32,
    expected_epoch: Option<u64>,
) {
    let Ok(mut sess) = ShmGuestSession::attach_existing(region.clone()) else {
        return;
    };
    if let Some(exp) = expected_epoch {
        if sess.attached_session_epoch() != exp || sess.is_host_session_stale() {
            return;
        }
    }
    let mut rx_buf = Vec::with_capacity(256);
    for q in queue_start..queue_start.saturating_add(queue_count) {
        if sess.is_host_session_stale() {
            return;
        }
        let Ok(mut ch) = sess.take_queue_channel(q, None) else {
            continue;
        };
        // Drop any unread completions/bulk slices left behind by a crashed client first.
        ch.comp_rx.resync_drop_pending();
        if let Some(ref mut bulk_rx) = ch.bulk_rx {
            bulk_rx.resync_drop_pending();
        }

        let seq = ch.cmd_tx.alloc_seq();
        if ch
            .cmd_tx
            .push_blocking(
                helios_proto::opcodes::OP_CTRL_DESTROY_CONTEXT,
                FLAG_SYNC_REPLY,
                seq,
                u64::MAX,
                &[],
                Some(Duration::from_millis(250)),
            )
            .is_ok()
        {
            let deadline = Instant::now() + Duration::from_millis(500);
            loop {
                if sess.is_host_session_stale() {
                    return;
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                match ch
                    .comp_rx
                    .pop_blocking(&mut rx_buf, Some(remaining.min(Duration::from_millis(25))))
                {
                    Ok(Some(hdr)) => {
                        if hdr.seq_id == seq {
                            break;
                        }
                    }
                    Ok(None) => continue,
                    Err(_) => break,
                }
            }
        }

        // Ensure `comp_rx` and `bulk_rx` are cleanly resynced before handing the queue to a new client.
        ch.comp_rx.resync_drop_pending();
        if let Some(ref mut bulk_rx) = ch.bulk_rx {
            bulk_rx.resync_drop_pending();
        }
    }
}

#[allow(dead_code)]
pub fn reclaim_queues_on_disconnect(region: &ShmRegion, queue_start: u32, queue_count: u32) {
    reclaim_queues_for_epoch(region, queue_start, queue_count, None);
}

/// Wire magic matching `helios-vk-icd/src/transport.rs` (`*b"HLBR"`).
pub const BROKER_LEASE_MAGIC: [u8; 4] = *b"HLBR";
pub const BROKER_STATUS_GRANTED: u32 = 0;
pub const BROKER_STATUS_OVERFLOW_VSOCK: u32 = 1;
/// Sentinel `slab_start` in `BrokerLeaseReply` (paired with `slab_count = 0`) signaling that the
/// broker manages the `COHERENT_SHM` heap dynamically in `SUB_SLAB_CHUNK_SIZE` (8 MiB) on-demand
/// chunks over the persistent client socket (`BrokerChunkReq` / `BrokerChunkResp`).
#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_ONDEMAND_SLAB_MARKER: u32 = u32::MAX;

/// Granularity of on-demand sub-slab chunks leased within each host `32 MiB` super-slab.
/// `8 MiB` fits a full `1920x1080` BGRA frame (`8,294,400 B <= 8,388,608 B`) in a single chunk
/// and multiplies concurrency 4× (e.g. `20 × 8 MiB` chunks in a `256 MiB` VM BAR2) while still
/// coalescing contiguous `16 MiB` / `32 MiB` runs for huge allocations!
pub const SUB_SLAB_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_CHUNK_MAGIC: [u8; 4] = *b"HLBC";
#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_CHUNK_OP_ACQUIRE: u32 = 1;
#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_CHUNK_OP_RELEASE: u32 = 2;
#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_CHUNK_STATUS_GRANTED: u32 = 0;
#[cfg_attr(not(unix), allow(dead_code))]
pub const BROKER_CHUNK_STATUS_EXHAUSTED: u32 = 1;

/// Fixed 16-byte little-endian on-demand SHM chunk request sent by `helios-vk-icd` over its
/// persistent broker socket.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
pub struct BrokerChunkReq {
    pub magic: [u8; 4],
    pub op: u32,
    pub arg0: u32,
    pub arg1: u32,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl BrokerChunkReq {
    pub const SIZE: usize = 16;

    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            op: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            arg0: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            arg1: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }

    #[cfg(test)]
    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.op.to_le_bytes());
        out[8..12].copy_from_slice(&self.arg0.to_le_bytes());
        out[12..16].copy_from_slice(&self.arg1.to_le_bytes());
        out
    }
}

/// Fixed 16-byte little-endian reply to `BrokerChunkReq`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(unix), allow(dead_code))]
pub struct BrokerChunkResp {
    pub magic: [u8; 4],
    pub status: u32,
    pub slab_id: u16,
    pub chunk_count: u16,
    pub base_offset: u32,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl BrokerChunkResp {
    pub const SIZE: usize = 16;

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.status.to_le_bytes());
        out[8..10].copy_from_slice(&self.slab_id.to_le_bytes());
        out[10..12].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[12..16].copy_from_slice(&self.base_offset.to_le_bytes());
        out
    }

    #[cfg(test)]
    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            status: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            slab_id: u16::from_le_bytes([raw[8], raw[9]]),
            chunk_count: u16::from_le_bytes([raw[10], raw[11]]),
            base_offset: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        }
    }
}

/// Fixed 32-byte little-endian lease grant exchanged between `helios-guest-agent` and `helios-vk-icd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrokerLeaseReply {
    pub magic: [u8; 4],
    pub status: u32,
    pub queue_start: u32,
    pub queue_count: u32,
    pub slab_start: u32,
    pub slab_count: u32,
    pub shm_len: u64,
}

impl BrokerLeaseReply {
    pub const SIZE: usize = 32;

    pub fn overflow(shm_len: u64) -> Self {
        Self {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_OVERFLOW_VSOCK,
            queue_start: 0,
            queue_count: 0,
            slab_start: 0,
            slab_count: 0,
            shm_len,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.status.to_le_bytes());
        out[8..12].copy_from_slice(&self.queue_start.to_le_bytes());
        out[12..16].copy_from_slice(&self.queue_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.slab_start.to_le_bytes());
        out[20..24].copy_from_slice(&self.slab_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.shm_len.to_le_bytes());
        out
    }

    #[cfg(test)]
    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            status: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            queue_start: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            queue_count: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            slab_start: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            slab_count: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            shm_len: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
        }
    }
}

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
    #[cfg_attr(not(unix), allow(dead_code))]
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
    #[cfg_attr(not(unix), allow(dead_code))]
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
    #[cfg_attr(not(unix), allow(dead_code))]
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
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire();
        let guard = id_opt.map(|lease_id| Self { mgr, lease_id });
        (guard, reply)
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    pub fn acquire_ondemand(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire_ondemand();
        let guard = id_opt.map(|lease_id| Self { mgr, lease_id });
        (guard, reply)
    }

    #[cfg_attr(not(unix), allow(dead_code))]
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

// ---------------------------------------------------------------------------
// Linux / Unix Domain Socket Server with `SCM_RIGHTS` BAR2 FD Passing
// ---------------------------------------------------------------------------

#[cfg(unix)]
pub mod unix_server {
    use super::{
        compute_super_slab_geometry, reclaim_queues_for_epoch, BrokerChunkReq, BrokerChunkResp,
        BrokerLeaseReply, LeaseGuard, LeaseManager, BROKER_CHUNK_MAGIC, BROKER_CHUNK_OP_ACQUIRE,
        BROKER_CHUNK_OP_RELEASE, BROKER_CHUNK_STATUS_EXHAUSTED, BROKER_CHUNK_STATUS_GRANTED,
        SUB_SLAB_CHUNK_SIZE,
    };
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
        FEAT_VRAM_PRESSURE, HOST_STATE_ACTIVE, HOST_STATE_READY,
    };
    use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, RawFd};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    pub fn discover_shm_path(explicit: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = explicit {
            if p.exists() {
                return Some(p.to_path_buf());
            }
        }
        if let Ok(p) = std::env::var("HELIOS_SHM_PATH") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let dev = PathBuf::from("/dev/helios-shm0");
        if dev.exists() {
            return Some(dev);
        }
        if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
            for entry in entries.flatten() {
                let p = entry.path();
                let v = std::fs::read_to_string(p.join("vendor")).unwrap_or_default();
                let d = std::fs::read_to_string(p.join("device")).unwrap_or_default();
                if v.trim().eq_ignore_ascii_case("0x1af4")
                    && d.trim().eq_ignore_ascii_case("0x1110")
                {
                    // Prefer Write-Combining (`resource2_wc`) so COHERENT_SHM writes and
                    // VMOVNTDQA streaming reads run at full memory bandwidth (~10-20 GB/s)
                    // instead of uncached (`UC-`) ~240 MB/s.
                    let res2_wc = p.join("resource2_wc");
                    if res2_wc.exists() {
                        return Some(res2_wc);
                    }
                    let res2 = p.join("resource2");
                    if res2.exists() {
                        return Some(res2);
                    }
                }
            }
        }
        None
    }

    pub fn send_lease_reply(
        stream: &UnixStream,
        reply: BrokerLeaseReply,
        fd_to_pass: Option<RawFd>,
    ) -> std::io::Result<()> {
        let bytes = reply.to_le_bytes();
        let mut iov = libc::iovec {
            iov_base: bytes.as_ptr() as *mut libc::c_void,
            iov_len: bytes.len(),
        };

        // SAFETY: Standard POSIX `sendmsg` with optional `SCM_RIGHTS` ancillary FD.
        unsafe {
            let mut msg: libc::msghdr = core::mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;

            let mut cmsg_space = [0u64; 8];
            if let Some(fd) = fd_to_pass {
                let space = libc::CMSG_SPACE(core::mem::size_of::<RawFd>() as u32) as usize;
                assert!(space <= core::mem::size_of_val(&cmsg_space));
                msg.msg_control = cmsg_space.as_mut_ptr().cast::<libc::c_void>();
                msg.msg_controllen = space as _;
                let cmsg = libc::CMSG_FIRSTHDR(&msg);
                (*cmsg).cmsg_level = libc::SOL_SOCKET;
                (*cmsg).cmsg_type = libc::SCM_RIGHTS;
                (*cmsg).cmsg_len = libc::CMSG_LEN(core::mem::size_of::<RawFd>() as u32) as _;
                core::ptr::copy_nonoverlapping(
                    (&fd as *const RawFd).cast::<u8>(),
                    libc::CMSG_DATA(cmsg),
                    core::mem::size_of::<RawFd>(),
                );
            }

            #[cfg(target_os = "linux")]
            let send_flags: libc::c_int = libc::MSG_NOSIGNAL;
            #[cfg(not(target_os = "linux"))]
            let send_flags: libc::c_int = 0;

            loop {
                let rc = libc::sendmsg(stream.as_raw_fd(), &msg, send_flags);
                if rc >= 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn serve_region(
        socket_path: &Path,
        region: ShmRegion,
        total_queues: u32,
        total_slabs: u32,
        stop: Arc<AtomicBool>,
    ) -> std::io::Result<()> {
        serve_region_with_slab_size(
            socket_path,
            region,
            total_queues,
            total_slabs,
            32 * 1024 * 1024,
            stop,
        )
    }

    /// Detects a `helios-host` restart (`HOST_STATE_READY` or a changed `session_epoch` on the SHM
    /// superblock), automatically completes the new SHM handshake, re-reads superblock geometry,
    /// and resets `LeaseManager` so new clients attach cleanly without restarting `helios-guest-agent`.
    fn maybe_reattach_on_host_restart(
        region: &ShmRegion,
        mgr: &Arc<Mutex<LeaseManager>>,
        current_epoch: &mut u64,
        broker_gen: &Arc<AtomicU64>,
        total_slabs_out: &mut u32,
    ) {
        let sb = region.superblock();
        let state = sb.host_state().load(Ordering::Acquire);
        let epoch = sb.session_epoch();
        let needs_reattach = state == HOST_STATE_READY
            || (state == HOST_STATE_ACTIVE && epoch != 0 && epoch != *current_epoch);
        if !needs_reattach {
            return;
        }
        let req_feats = FEAT_COHERENT_SHM
            | FEAT_BULK_ARENA
            | FEAT_MULTI_QUEUE
            | FEAT_TIMELINE_SLOTS
            | FEAT_VRAM_PRESSURE;
        let session = if state == HOST_STATE_READY {
            ShmGuestSession::attach(region.clone(), req_feats, 12, Duration::from_secs(5))
        } else {
            ShmGuestSession::attach_existing(region.clone())
        };
        match session {
            Ok(sess) => {
                let new_epoch = sess.attached_session_epoch();
                let new_queues = sess.geometry().queue_count;
                let (new_slab_sz, new_slabs) =
                    compute_super_slab_geometry(sess.geometry().coherent_heap_size);
                let eff_slab_sz = new_slab_sz.max(SUB_SLAB_CHUNK_SIZE);
                let prev_epoch = *current_epoch;
                *current_epoch = new_epoch;
                *total_slabs_out = new_slabs;
                mgr.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .reset_geometry(new_queues, new_slabs, eff_slab_sz);
                broker_gen.fetch_add(1, Ordering::Release);
                let total_chunks =
                    new_slabs * ((eff_slab_sz / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
                log::warn!(
                    "helios-guest-agent detected helios-host restart (epoch {prev_epoch:#x} -> {new_epoch:#x}); re-attached SHM (queues={new_queues}, super_slabs={new_slabs}, ondemand_8mib_chunks={total_chunks})"
                );
            }
            Err(e) => {
                log::warn!("helios-guest-agent failed to re-attach after host restart: {e}");
            }
        }
    }

    pub fn serve_region_with_slab_size(
        socket_path: &Path,
        region: ShmRegion,
        total_queues: u32,
        mut total_slabs: u32,
        super_slab_size: u64,
        stop: Arc<AtomicBool>,
    ) -> std::io::Result<()> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let _ = std::fs::remove_file(socket_path);
        let listener = UnixListener::bind(socket_path)?;
        // Allow all local guest desktop users to request a disjoint SHM queue/slab lease
        // without requiring manual group relogin (same model as /run/dbus/system_bus_socket).
        let _ = std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o666));
        listener.set_nonblocking(true)?;

        let bar2_fd = region.as_raw_fd();
        let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
            total_queues,
            total_slabs,
            super_slab_size,
            region.len() as u64,
        )));
        let mut current_epoch = region.superblock().session_epoch();
        let broker_gen = Arc::new(AtomicU64::new(1));

        let total_chunks =
            total_slabs * ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
        log::info!(
            "helios-guest-agent listening on {} (queues={}, super_slabs={}, ondemand_8mib_chunks={}, shm_bytes={}, session_epoch={:#x})",
            socket_path.display(),
            total_queues,
            total_slabs,
            total_chunks,
            region.len(),
            current_epoch
        );

        while !stop.load(Ordering::Acquire) {
            maybe_reattach_on_host_restart(
                &region,
                &mgr,
                &mut current_epoch,
                &broker_gen,
                &mut total_slabs,
            );
            match listener.accept() {
                Ok((mut stream, _)) => {
                    maybe_reattach_on_host_restart(
                        &region,
                        &mgr,
                        &mut current_epoch,
                        &broker_gen,
                        &mut total_slabs,
                    );
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
                    let mgr_clone = mgr.clone();
                    let region_keepalive = region.clone();
                    let my_epoch = current_epoch;
                    let my_gen = broker_gen.load(Ordering::Acquire);
                    let gen_clone = broker_gen.clone();
                    let slabs_enabled = total_slabs > 0;
                    thread::spawn(move || {
                        let _region = region_keepalive;
                        let (guard, reply) = LeaseGuard::acquire_ondemand(mgr_clone.clone());
                        let fd_opt = if guard.is_some() { bar2_fd } else { None };
                        if guard.is_some() {
                            log::info!(
                                "helios-guest-agent granted SHM lease: queue={} (on-demand 8 MiB chunks enabled={})",
                                reply.queue_start,
                                slabs_enabled
                            );
                        } else {
                            log::info!(
                                "helios-guest-agent SHM queues saturated; directing client to AF_VSOCK overflow"
                            );
                        }
                        if let Err(e) = send_lease_reply(&stream, reply, fd_opt) {
                            log::warn!("broker send_lease_reply failed: {e}");
                            return;
                        }
                        if let Some(ref g) = guard {
                            let lease_id = g.lease_id();
                            // Serve on-demand 8/16/32 MiB chunk acquire/release RPCs until the
                            // client closes its socket, exits/crashes (EOF), or `helios-host` restarts.
                            let mut buf = [0u8; BrokerChunkReq::SIZE];
                            let mut host_restarted = false;
                            loop {
                                if gen_clone.load(Ordering::Acquire) != my_gen {
                                    host_restarted = true;
                                    break;
                                }
                                match stream.read_exact(&mut buf) {
                                    Ok(()) => {
                                        if gen_clone.load(Ordering::Acquire) != my_gen {
                                            host_restarted = true;
                                            break;
                                        }
                                        let req = BrokerChunkReq::from_le_bytes(&buf);
                                        if req.magic != BROKER_CHUNK_MAGIC {
                                            continue;
                                        }
                                        let resp = match req.op {
                                            BROKER_CHUNK_OP_ACQUIRE => {
                                                let min_bytes = (req.arg0 as u64).max(1);
                                                let granted = mgr_clone
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner())
                                                    .acquire_chunk(lease_id, min_bytes);
                                                match granted {
                                                    Some((slab_id, base_offset, chunk_count)) => {
                                                        BrokerChunkResp {
                                                            magic: BROKER_CHUNK_MAGIC,
                                                            status: BROKER_CHUNK_STATUS_GRANTED,
                                                            slab_id,
                                                            chunk_count,
                                                            base_offset,
                                                        }
                                                    }
                                                    None => BrokerChunkResp {
                                                        magic: BROKER_CHUNK_MAGIC,
                                                        status: BROKER_CHUNK_STATUS_EXHAUSTED,
                                                        slab_id: 0,
                                                        chunk_count: 0,
                                                        base_offset: 0,
                                                    },
                                                }
                                            }
                                            BROKER_CHUNK_OP_RELEASE => {
                                                let slab_id = (req.arg0 & 0xFFFF) as u16;
                                                let chunk_count = ((req.arg0 >> 16) & 0xFFFF) as u16;
                                                let base_offset = req.arg1;
                                                let ok = mgr_clone
                                                    .lock()
                                                    .unwrap_or_else(|e| e.into_inner())
                                                    .release_chunk(
                                                        lease_id,
                                                        slab_id,
                                                        base_offset,
                                                        chunk_count,
                                                    );
                                                BrokerChunkResp {
                                                    magic: BROKER_CHUNK_MAGIC,
                                                    status: if ok {
                                                        BROKER_CHUNK_STATUS_GRANTED
                                                    } else {
                                                        BROKER_CHUNK_STATUS_EXHAUSTED
                                                    },
                                                    slab_id,
                                                    chunk_count,
                                                    base_offset,
                                                }
                                            }
                                            _ => BrokerChunkResp {
                                                magic: BROKER_CHUNK_MAGIC,
                                                status: BROKER_CHUNK_STATUS_EXHAUSTED,
                                                slab_id: 0,
                                                chunk_count: 0,
                                                base_offset: 0,
                                            },
                                        };
                                        if stream.write_all(&resp.to_le_bytes()).is_err() {
                                            break;
                                        }
                                    }
                                    Err(e)
                                        if e.kind() == std::io::ErrorKind::Interrupted
                                            || e.kind() == std::io::ErrorKind::WouldBlock
                                            || e.kind() == std::io::ErrorKind::TimedOut =>
                                    {
                                        continue;
                                    }
                                    Err(_) => break,
                                }
                            }
                            if !host_restarted && gen_clone.load(Ordering::Acquire) == my_gen {
                                // Immediately tell `helios-host` to reclaim any orphaned `VkDevice`s
                                // and CUDA resources owned by this queue (even if the client crashed
                                // or was SIGKILL'd!), wait for ack, and drain/resync rings BEFORE
                                // returning `queue_start` and all chunks to the free pool.
                                reclaim_queues_for_epoch(
                                    &_region,
                                    reply.queue_start,
                                    reply.queue_count,
                                    Some(my_epoch),
                                );
                                log::info!(
                                    "helios-guest-agent reclaimed SHM queue {} and dynamic chunks on client disconnect",
                                    reply.queue_start,
                                );
                            }
                        }
                        drop(guard);
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    log::warn!("helios-guest-agent accept error: {e}");
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
        let _ = std::fs::remove_file(socket_path);
        Ok(())
    }

    /// On x86_64 OVMF KVM VMs, firmware installs a blanket `uncachable` MTRR over the
    /// 64-bit PCI aperture (`base >= 4 GiB`), which overrides PAT `Write-Back` on
    /// `/dev/helios-shm0` (dropping BAR2 read bandwidth from ~18 GB/s to ~240 MB/s).
    /// All standard Linux PCI MMIO drivers already request explicit PAT `UC-` via `ioremap()`,
    /// so disabling a 64-bit `uncachable` MTRR covering ivshmem BAR2 is safe and enables
    /// hardware-coherent Write-Back caching for `/dev/helios-shm0`.
    #[cfg(target_os = "linux")]
    fn ensure_writeback_mtrr_for_ivshmem() {
        let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return;
        };
        let mut bar2_phys: Option<u64> = None;
        for entry in entries.flatten() {
            let p = entry.path();
            let v = std::fs::read_to_string(p.join("vendor")).unwrap_or_default();
            let d = std::fs::read_to_string(p.join("device")).unwrap_or_default();
            if v.trim().eq_ignore_ascii_case("0x1af4") && d.trim().eq_ignore_ascii_case("0x1110") {
                if let Ok(res_txt) = std::fs::read_to_string(p.join("resource")) {
                    if let Some(line) = res_txt.lines().nth(2) {
                        if let Some(start_hex) = line.split_whitespace().next() {
                            if let Ok(addr) =
                                u64::from_str_radix(start_hex.trim_start_matches("0x"), 16)
                            {
                                if addr >= (1u64 << 32) {
                                    bar2_phys = Some(addr);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        let Some(bar2_addr) = bar2_phys else {
            return;
        };
        let Ok(mtrr_txt) = std::fs::read_to_string("/proc/mtrr") else {
            return;
        };
        for line in mtrr_txt.lines() {
            if !line.contains("uncachable") {
                continue;
            }
            // Format: `reg01: base=0x380000000000 (58720256MB), size=8388608MB, count=1: uncachable`
            let Some(reg_part) = line.strip_prefix("reg").and_then(|s| s.split(':').next()) else {
                continue;
            };
            let Ok(reg_num) = reg_part.trim().parse::<u32>() else {
                continue;
            };
            let Some(base_str) = line
                .split("base=0x")
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
            else {
                continue;
            };
            let Ok(base) = u64::from_str_radix(base_str, 16) else {
                continue;
            };
            if base < (1u64 << 32) {
                continue;
            }
            let Some(size_mb_str) = line
                .split("size=")
                .nth(1)
                .and_then(|s| s.split("MB").next())
            else {
                continue;
            };
            let Ok(size_mb) = size_mb_str.trim().parse::<u64>() else {
                continue;
            };
            let end = base.saturating_add(size_mb.saturating_mul(1024 * 1024));
            if bar2_addr >= base
                && bar2_addr < end
                && std::fs::write("/proc/mtrr", format!("disable={reg_num}\n")).is_ok()
            {
                log::info!(
                    "helios-guest-agent disabled 64-bit uncachable MTRR reg{reg_num:02} (base=0x{base:x}) for Write-Back /dev/helios-shm0"
                );
            }
        }
    }

    pub fn run(socket_path: &Path, explicit_shm: Option<&Path>) -> Result<(), String> {
        let shm_path = discover_shm_path(explicit_shm)
            .ok_or_else(|| "no Helios SHM BAR2 or /dev/helios-shm0 found".to_owned())?;
        #[cfg(target_os = "linux")]
        if shm_path == Path::new("/dev/helios-shm0") {
            ensure_writeback_mtrr_for_ivshmem();
        }
        let lock_path = socket_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("/tmp"))
            .join("helios-shm-owner.lock");
        let _owner_lock = ShmOwnerLock::try_acquire(&lock_path)
            .map_err(|e| format!("failed to acquire SHM owner lock: {e}"))?
            .ok_or_else(|| "another Helios process already owns SHM".to_owned())?;

        let region =
            ShmRegion::open_file(&shm_path).map_err(|e| format!("open SHM failed: {e}"))?;
        let req_feats = FEAT_COHERENT_SHM
            | FEAT_BULK_ARENA
            | FEAT_MULTI_QUEUE
            | FEAT_TIMELINE_SLOTS
            | FEAT_VRAM_PRESSURE;
        let session = ShmGuestSession::attach_existing(region.clone())
            .or_else(|_| {
                ShmGuestSession::attach(region.clone(), req_feats, 8, Duration::from_secs(10))
            })
            .map_err(|e| format!("SHM attach/handshake failed: {e}"))?;
        let total_queues = session.geometry().queue_count;
        let (super_slab_size, total_slabs) =
            compute_super_slab_geometry(session.geometry().coherent_heap_size);
        let stop = Arc::new(AtomicBool::new(false));
        serve_region_with_slab_size(
            socket_path,
            region,
            total_queues,
            total_slabs,
            super_slab_size.max(SUB_SLAB_CHUNK_SIZE),
            stop,
        )
        .map_err(|e| format!("broker server error: {e}"))
    }
}

// ---------------------------------------------------------------------------
// Windows Named Pipe Server (`\\.\pipe\helios-shm-broker`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
pub mod windows_server {
    use super::{
        compute_super_slab_geometry, reclaim_queues_for_epoch, BrokerLeaseReply,
        BROKER_LEASE_MAGIC, BROKER_STATUS_GRANTED,
    };
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
        FEAT_VRAM_PRESSURE,
    };
    use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const INVALID_HANDLE_VALUE: isize = -1;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const SDDL_REVISION_1: u32 = 1;
    const SERVICE_WIN32_OWN_PROCESS: u32 = 0x0000_0010;
    const SERVICE_START_PENDING: u32 = 0x0000_0002;
    const SERVICE_STOP_PENDING: u32 = 0x0000_0003;
    const SERVICE_RUNNING: u32 = 0x0000_0004;
    const SERVICE_STOPPED: u32 = 0x0000_0001;
    const SERVICE_ACCEPT_STOP: u32 = 0x0000_0001;
    const SERVICE_ACCEPT_SHUTDOWN: u32 = 0x0000_0004;
    const SERVICE_CONTROL_STOP: u32 = 0x0000_0001;
    const SERVICE_CONTROL_SHUTDOWN: u32 = 0x0000_0005;
    const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: u32 = 1063;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[repr(C)]
    struct ServiceStatus {
        dw_service_type: u32,
        dw_current_state: u32,
        dw_controls_accepted: u32,
        dw_win32_exit_code: u32,
        dw_service_specific_exit_code: u32,
        dw_check_point: u32,
        dw_wait_hint: u32,
    }

    #[repr(C)]
    struct ServiceTableEntryW {
        lp_service_name: *const u16,
        lp_service_proc: Option<unsafe extern "system" fn(u32, *mut *mut u16)>,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *const SecurityAttributes,
        ) -> isize;
        fn ConnectNamedPipe(h_named_pipe: isize, lp_overlapped: *mut c_void) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: isize) -> i32;
        fn WriteFile(
            h_file: isize,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn ReadFile(
            h_file: isize,
            lp_buffer: *mut u8,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn FlushFileBuffers(h_file: isize) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
        fn GetLastError() -> u32;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_sd: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
        fn StartServiceCtrlDispatcherW(lp_service_start_table: *const ServiceTableEntryW) -> i32;
        fn RegisterServiceCtrlHandlerW(
            lp_service_name: *const u16,
            lp_handler_proc: unsafe extern "system" fn(u32),
        ) -> isize;
        fn SetServiceStatus(h_service_status: isize, lp_service_status: *const ServiceStatus)
            -> i32;
    }

    struct PipeSd(*mut c_void);
    impl Drop for PipeSd {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Allocated by `ConvertStringSecurityDescriptorToSecurityDescriptorW`.
                unsafe {
                    let _ = LocalFree(self.0);
                }
            }
        }
    }

    fn build_pipe_security_descriptor() -> Option<PipeSd> {
        // Allow Authenticated Users (AU) read/write so non-elevated apps (Steam, Blender, games)
        // can lease SHM queues when HeliosGuestAgent runs as LocalSystem.
        let sddl: Vec<u16> = "D:(A;;GRGW;;;AU)(A;;GA;;;SY)(A;;GA;;;BA)"
            .encode_utf16()
            .chain(core::iter::once(0))
            .collect();
        let mut sd: *mut c_void = core::ptr::null_mut();
        // SAFETY: Standard Win32 SDDL conversion.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                core::ptr::null_mut(),
            )
        };
        if ok != 0 && !sd.is_null() {
            Some(PipeSd(sd))
        } else {
            None
        }
    }

    static SERVICE_PIPE_NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    static SERVICE_STATUS_HANDLE: std::sync::atomic::AtomicIsize =
        std::sync::atomic::AtomicIsize::new(0);
    static SERVICE_STOP_REQUESTED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    fn report_service_status(state: u32, exit_code: u32) {
        let h = SERVICE_STATUS_HANDLE.load(Ordering::Acquire);
        if h == 0 {
            return;
        }
        let accepted = if state == SERVICE_RUNNING {
            SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN
        } else {
            0
        };
        let st = ServiceStatus {
            dw_service_type: SERVICE_WIN32_OWN_PROCESS,
            dw_current_state: state,
            dw_controls_accepted: accepted,
            dw_win32_exit_code: exit_code,
            dw_service_specific_exit_code: 0,
            dw_check_point: 0,
            dw_wait_hint: if state == SERVICE_START_PENDING { 3000 } else { 0 },
        };
        // SAFETY: `h` came from `RegisterServiceCtrlHandlerW`.
        unsafe {
            let _ = SetServiceStatus(h, &st);
        }
    }

    unsafe extern "system" fn service_ctrl_handler(ctrl: u32) {
        if ctrl == SERVICE_CONTROL_STOP || ctrl == SERVICE_CONTROL_SHUTDOWN {
            SERVICE_STOP_REQUESTED.store(true, Ordering::Release);
            report_service_status(SERVICE_STOP_PENDING, 0);
            // Unblock `ConnectNamedPipe` by opening a dummy client connection if needed.
            if let Some(pipe_name) = SERVICE_PIPE_NAME.get() {
                let _ = std::fs::OpenOptions::new().read(true).write(true).open(pipe_name);
            }
        }
    }

    unsafe extern "system" fn service_main(_argc: u32, _argv: *mut *mut u16) {
        let svc_name: Vec<u16> = "HeliosGuestAgent"
            .encode_utf16()
            .chain(core::iter::once(0))
            .collect();
        // SAFETY: Standard Win32 SCM callback registration.
        let handle = unsafe { RegisterServiceCtrlHandlerW(svc_name.as_ptr(), service_ctrl_handler) };
        if handle == 0 {
            return;
        }
        SERVICE_STATUS_HANDLE.store(handle, Ordering::Release);
        report_service_status(SERVICE_START_PENDING, 0);

        let pipe = SERVICE_PIPE_NAME
            .get()
            .map(String::as_str)
            .unwrap_or(r"\\.\pipe\helios-shm-broker");
        report_service_status(SERVICE_RUNNING, 0);
        let exit_code = match run(pipe) {
            Ok(()) => 0,
            Err(e) => {
                log::error!("HeliosGuestAgent service error: {e}");
                1
            }
        };
        report_service_status(SERVICE_STOPPED, exit_code);
    }

    /// Starts as a Windows Service when launched by SCM, or falls back transparently to
    /// foreground console mode when invoked manually from a terminal/debugger.
    pub fn run_service_or_console(pipe_name: &str) -> Result<(), String> {
        let _ = SERVICE_PIPE_NAME.set(pipe_name.to_owned());
        let svc_name: Vec<u16> = "HeliosGuestAgent"
            .encode_utf16()
            .chain(core::iter::once(0))
            .collect();
        let table = [
            ServiceTableEntryW {
                lp_service_name: svc_name.as_ptr(),
                lp_service_proc: Some(service_main),
            },
            ServiceTableEntryW {
                lp_service_name: core::ptr::null(),
                lp_service_proc: None,
            },
        ];
        // SAFETY: Standard Win32 SCM dispatcher entry point.
        let ok = unsafe { StartServiceCtrlDispatcherW(table.as_ptr()) };
        if ok != 0 {
            return Ok(());
        }
        // SAFETY: `GetLastError` immediately follows failed `StartServiceCtrlDispatcherW`.
        let err = unsafe { GetLastError() };
        if err == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT {
            run(pipe_name)
        } else {
            Err(format!("StartServiceCtrlDispatcherW failed with error {err}"))
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum WinLeasePhase {
        Idle,
        Active,
        Reclaiming,
    }

    struct WinExclusiveState {
        phase: WinLeasePhase,
        total_queues: u32,
        total_slabs: u32,
        shm_len: u64,
        current_epoch: u64,
    }

    /// Probes `ivshmem.sys`, completes/refreshes the SHM superblock handshake if needed, and
    /// immediately releases the BAR2 mapping (`Drop` -> `IOCTL_IVSHMEM_RELEASE_MMAP`).
    ///
    /// Red Hat's `ivshmem.sys` driver only allows ONE active `IOCTL_IVSHMEM_REQUEST_MMAP`
    /// mapping across the entire Windows guest (`STATUS_DEVICE_ALREADY_ATTACHED`), so the
    /// broker must NEVER hold BAR2 mapped while a client process is running.
    fn probe_ivshmem_geometry() -> Result<(u32, u32, u64, u64), String> {
        let region = ShmRegion::open_ivshmem().map_err(|e| e.to_string())?;
        let req_feats = FEAT_COHERENT_SHM
            | FEAT_BULK_ARENA
            | FEAT_MULTI_QUEUE
            | FEAT_TIMELINE_SLOTS
            | FEAT_VRAM_PRESSURE;
        let session = ShmGuestSession::attach_existing(region.clone())
            .or_else(|_| {
                ShmGuestSession::attach(region.clone(), req_feats, 12, Duration::from_secs(3))
            })
            .map_err(|e| format!("ivshmem attach failed: {e}"))?;
        let total_queues = session.geometry().queue_count;
        let (_slab_sz, total_slabs) =
            compute_super_slab_geometry(session.geometry().coherent_heap_size);
        let shm_len = region.len() as u64;
        let epoch = session.attached_session_epoch();
        drop(session);
        drop(region);
        Ok((total_queues, total_slabs, shm_len, epoch))
    }

    pub fn run(pipe_name: &str) -> Result<(), String> {
        let _owner_lock = ShmOwnerLock::try_acquire_global("Global\\HeliosShmOwner")
            .map_err(|e| format!("CreateMutexW failed: {e}"))?
            .ok_or_else(|| "another Helios Windows broker already owns SHM".to_owned())?;

        // Initial probe (immediately drops BAR2 mapping so clients can map ivshmem.sys).
        let init_state = match probe_ivshmem_geometry() {
            Ok((q, s, len, ep)) => {
                log::info!(
                    "helios-guest-agent probed ivshmem.sys successfully (queues={q}, slabs={s}, shm={} MiB, epoch={ep:#x})",
                    len / (1024 * 1024)
                );
                WinExclusiveState {
                    phase: WinLeasePhase::Idle,
                    total_queues: q,
                    total_slabs: s,
                    shm_len: len,
                    current_epoch: ep,
                }
            }
            Err(e) => {
                log::warn!(
                    "ivshmem.sys not ready at startup ({e}); will retry lazily on client connect"
                );
                WinExclusiveState {
                    phase: WinLeasePhase::Idle,
                    total_queues: 0,
                    total_slabs: 0,
                    shm_len: 0,
                    current_epoch: 0,
                }
            }
        };

        let state = Arc::new((Mutex::new(init_state), Condvar::new()));
        let wide_name: Vec<u16> = pipe_name.encode_utf16().chain(core::iter::once(0)).collect();
        let pipe_sd = build_pipe_security_descriptor();
        let pipe_sa = pipe_sd.as_ref().map(|sd| SecurityAttributes {
            n_length: core::mem::size_of::<SecurityAttributes>() as u32,
            lp_security_descriptor: sd.0,
            b_inherit_handle: 0,
        });
        log::info!(
            "helios-guest-agent Windows Named Pipe broker listening on {pipe_name} (single-owner ivshmem.sys mode)"
        );

        while !SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
            // SAFETY: Standard Win32 Named Pipe server loop.
            let pipe = unsafe {
                CreateNamedPipeW(
                    wide_name.as_ptr(),
                    PIPE_ACCESS_DUPLEX,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                    PIPE_UNLIMITED_INSTANCES,
                    256,
                    256,
                    0,
                    pipe_sa
                        .as_ref()
                        .map_or(core::ptr::null(), |sa| sa as *const SecurityAttributes),
                )
            };
            if pipe == INVALID_HANDLE_VALUE {
                return Err(format!(
                    "CreateNamedPipeW failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            // SAFETY: `pipe` is a valid named pipe handle.
            let connected = unsafe {
                let ok = ConnectNamedPipe(pipe, core::ptr::null_mut());
                ok != 0 || GetLastError() == ERROR_PIPE_CONNECTED
            };
            if !connected || SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
                unsafe {
                    let _ = CloseHandle(pipe);
                }
                if SERVICE_STOP_REQUESTED.load(Ordering::Acquire) {
                    break;
                }
                continue;
            }

            let state_clone = state.clone();
            thread::spawn(move || {
                // Acquire exclusive BAR2 lease if idle; if a previous short-lived probe
                // instance just disconnected and is finishing queue reclaim, wait briefly
                // (up to 1s) so the app's real rendering `VkInstance` receives SHM instead
                // of needlessly overflowing to `viosock`.
                let (granted, reply, my_epoch) = {
                    let (lock, cvar) = &*state_clone;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    let wait_deadline = Instant::now() + Duration::from_secs(1);
                    while st.phase == WinLeasePhase::Reclaiming {
                        let rem = wait_deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            break;
                        }
                        let (guard, _) = cvar
                            .wait_timeout(st, rem)
                            .unwrap_or_else(|e| e.into_inner());
                        st = guard;
                    }
                    if st.phase != WinLeasePhase::Idle {
                        (false, BrokerLeaseReply::overflow(st.shm_len), st.current_epoch)
                    } else {
                        match probe_ivshmem_geometry() {
                            Ok((q, s, len, ep)) if q > 0 => {
                                if st.current_epoch != 0 && ep != st.current_epoch {
                                    log::warn!(
                                        "helios-guest-agent Windows broker detected host restart (epoch {ep:#x}); refreshed SHM (queues={q}, slabs={s})"
                                    );
                                }
                                st.total_queues = q;
                                st.total_slabs = s;
                                st.shm_len = len;
                                st.current_epoch = ep;
                                st.phase = WinLeasePhase::Active;
                                (
                                    true,
                                    BrokerLeaseReply {
                                        magic: BROKER_LEASE_MAGIC,
                                        status: BROKER_STATUS_GRANTED,
                                        queue_start: 0,
                                        queue_count: q,
                                        slab_start: 0,
                                        slab_count: s,
                                        shm_len: len,
                                    },
                                    ep,
                                )
                            }
                            Ok(_) => (false, BrokerLeaseReply::overflow(0), 0),
                            Err(e) => {
                                log::warn!("ivshmem.sys probe failed ({e}); overflowing client to viosock");
                                (false, BrokerLeaseReply::overflow(st.shm_len), st.current_epoch)
                            }
                        }
                    }
                };

                let bytes = reply.to_le_bytes();
                let mut written = 0u32;
                // SAFETY: `pipe` is a connected Win32 Named Pipe handle owned by this thread.
                unsafe {
                    let _ = WriteFile(
                        pipe,
                        bytes.as_ptr(),
                        bytes.len() as u32,
                        &mut written,
                        core::ptr::null_mut(),
                    );
                    let _ = FlushFileBuffers(pipe);
                    if granted {
                        let mut buf = [0u8; 16];
                        let mut read_n = 0u32;
                        while ReadFile(
                            pipe,
                            buf.as_mut_ptr(),
                            buf.len() as u32,
                            &mut read_n,
                            core::ptr::null_mut(),
                        ) != 0
                            && read_n > 0
                        {}
                    }
                    let _ = DisconnectNamedPipe(pipe);
                    let _ = CloseHandle(pipe);
                }

                if granted {
                    {
                        let (lock, _) = &*state_clone;
                        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                        st.phase = WinLeasePhase::Reclaiming;
                    }
                    // Wait briefly for the exiting client's `ivshmem.sys` handle to close,
                    // reclaim its queues, and immediately drop the BAR2 mapping before
                    // notifying any waiting client (e.g. Blender's 2nd `VkInstance`).
                    for attempt in 0..10 {
                        match ShmRegion::open_ivshmem() {
                            Ok(reg) => {
                                reclaim_queues_for_epoch(
                                    &reg,
                                    reply.queue_start,
                                    reply.queue_count,
                                    Some(my_epoch),
                                );
                                drop(reg);
                                break;
                            }
                            Err(_) if attempt < 9 => {
                                thread::sleep(Duration::from_millis(15));
                            }
                            Err(e) => {
                                log::debug!(
                                    "ivshmem.sys reclaim skipped after client disconnect: {e}"
                                );
                            }
                        }
                    }
                    let (lock, cvar) = &*state_clone;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.phase = WinLeasePhase::Idle;
                    cvar.notify_all();
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_manager_disjoint_allocation_overflow_and_reclaim() {
        let mgr = Arc::new(Mutex::new(LeaseManager::new(4, 2, 64 * 1024 * 1024)));

        let (g1, r1) = LeaseGuard::acquire(mgr.clone());
        assert!(g1.is_some());
        assert_eq!(r1.status, BROKER_STATUS_GRANTED);
        assert_eq!(r1.queue_start, 0);
        assert_eq!(r1.slab_start, 0);
        assert_eq!(r1.slab_count, 1);

        let (g2, r2) = LeaseGuard::acquire(mgr.clone());
        assert!(g2.is_some());
        assert_eq!(r2.status, BROKER_STATUS_GRANTED);
        assert_eq!(r2.queue_start, 1);
        assert_eq!(r2.slab_start, 1);

        // 3rd client still receives queue 2 with slab_count=0 (decoupled SHM queue!)
        let (g3, r3) = LeaseGuard::acquire(mgr.clone());
        assert!(g3.is_some());
        assert_eq!(r3.status, BROKER_STATUS_GRANTED);
        assert_eq!(r3.queue_start, 2);
        assert_eq!(r3.queue_count, 1);
        assert_eq!(r3.slab_count, 0);

        // 4th client still receives queue 3 with slab_count=0
        let (g4_q, r4_q) = LeaseGuard::acquire(mgr.clone());
        assert!(g4_q.is_some());
        assert_eq!(r4_q.queue_start, 3);
        assert_eq!(r4_q.slab_count, 0);

        // 5th client overflows cleanly to AF_VSOCK once all 4 queues are leased!
        let (g5, r5) = LeaseGuard::acquire(mgr.clone());
        assert!(g5.is_none());
        assert_eq!(r5.status, BROKER_STATUS_OVERFLOW_VSOCK);
        assert_eq!(r5.queue_count, 0);

        // Drop client 1 -> queue 0 and slab 0 are immediately reclaimed!
        drop(g1);
        let (g4, r4) = LeaseGuard::acquire(mgr.clone());
        assert!(g4.is_some());
        assert_eq!(r4.status, BROKER_STATUS_GRANTED);
        assert_eq!(r4.queue_start, 0);
        assert_eq!(r4.slab_start, 0);
        assert_eq!(r4.slab_count, 1);
        assert_eq!(mgr.lock().unwrap().active_count(), 4);

        drop(g2);
        drop(g3);
        drop(g4_q);
        drop(g4);
        assert_eq!(mgr.lock().unwrap().active_count(), 0);
    }

    #[test]
    fn broker_lease_reply_le_roundtrip() {
        let orig = BrokerLeaseReply {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_GRANTED,
            queue_start: 2,
            queue_count: 1,
            slab_start: 1,
            slab_count: 1,
            shm_len: 256 * 1024 * 1024,
        };
        let bytes = orig.to_le_bytes();
        assert_eq!(BrokerLeaseReply::from_le_bytes(&bytes), orig);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unix_broker_scm_rights_passes_fd_and_reclaims_on_disconnect() {
        use helios_shm::region::ShmRegion;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::thread;
        use std::time::Duration;

        let region = ShmRegion::create_memfd("helios-broker-test", 4 * 1024 * 1024).unwrap();
        let sock_path = std::env::temp_dir().join(format!(
            "helios-guest-broker-test-{}.sock",
            std::process::id()
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = stop.clone();
        let sock_srv = sock_path.clone();

        let srv = thread::spawn(move || {
            unix_server::serve_region(&sock_srv, region, 1, 1, stop_srv).unwrap();
        });

        // Wait briefly for listener bind
        for _ in 0..100 {
            if sock_path.exists() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        let recv_lease = |stream: &UnixStream| -> (BrokerLeaseReply, Option<OwnedFd>) {
            let mut buf = [0u8; BrokerLeaseReply::SIZE];
            let mut iov = libc::iovec {
                iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buf.len(),
            };
            let mut cmsg_space = [0u64; 8];
            unsafe {
                let mut msg: libc::msghdr = core::mem::zeroed();
                msg.msg_iov = &mut iov;
                msg.msg_iovlen = 1;
                msg.msg_control = cmsg_space.as_mut_ptr().cast::<libc::c_void>();
                msg.msg_controllen = core::mem::size_of_val(&cmsg_space) as _;
                let n = libc::recvmsg(stream.as_raw_fd(), &mut msg, 0);
                assert_eq!(n as usize, BrokerLeaseReply::SIZE);
                let mut got_fd = None;
                let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
                while !cmsg.is_null() {
                    if (*cmsg).cmsg_level == libc::SOL_SOCKET
                        && (*cmsg).cmsg_type == libc::SCM_RIGHTS
                    {
                        let mut raw_fd: libc::c_int = -1;
                        core::ptr::copy_nonoverlapping(
                            libc::CMSG_DATA(cmsg),
                            (&mut raw_fd as *mut libc::c_int).cast::<u8>(),
                            core::mem::size_of::<libc::c_int>(),
                        );
                        if raw_fd >= 0 {
                            got_fd = Some(OwnedFd::from_raw_fd(raw_fd));
                        }
                    }
                    cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
                }
                (BrokerLeaseReply::from_le_bytes(&buf), got_fd)
            }
        };

        // Client 1 gets queue 0 + valid BAR2 FD
        let c1 = UnixStream::connect(&sock_path).unwrap();
        let (r1, fd1) = recv_lease(&c1);
        assert_eq!(r1.status, BROKER_STATUS_GRANTED);
        assert_eq!(r1.queue_start, 0);
        assert!(fd1.is_some());

        // Client 2 overflows to AF_VSOCK while Client 1 is connected
        let c2 = UnixStream::connect(&sock_path).unwrap();
        let (r2, fd2) = recv_lease(&c2);
        assert_eq!(r2.status, BROKER_STATUS_OVERFLOW_VSOCK);
        assert!(fd2.is_none());
        drop(c2);

        // Disconnect Client 1 -> broker reclaims queue 0 for Client 3!
        drop(c1);
        drop(fd1);
        thread::sleep(Duration::from_millis(30));

        let c3 = UnixStream::connect(&sock_path).unwrap();
        let (r3, fd3) = recv_lease(&c3);
        assert_eq!(r3.status, BROKER_STATUS_GRANTED);
        assert_eq!(r3.queue_start, 0);
        assert!(fd3.is_some());
        drop(c3);
        drop(fd3);

        stop.store(true, Ordering::Release);
        srv.join().unwrap();
    }

    #[test]
    fn ondemand_subslab_chunks_acquire_coalesce_release_and_reclaim() {
        // 5 × 32 MiB super-slabs = 20 × 8 MiB chunks!
        let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
            10,
            5,
            32 * 1024 * 1024,
            256 * 1024 * 1024,
        )));

        let (g1, r1) = LeaseGuard::acquire_ondemand(mgr.clone());
        let g1 = g1.unwrap();
        assert_eq!(r1.slab_start, BROKER_ONDEMAND_SLAB_MARKER);
        assert_eq!(r1.slab_count, 0);

        let (g2, _) = LeaseGuard::acquire_ondemand(mgr.clone());
        let g2 = g2.unwrap();

        // Client 1 leases one 8 MiB chunk (slab 0, offset 0) and one 16 MiB aligned run (slab 0, offset 16 MiB).
        let c1 = mgr.lock().unwrap().acquire_chunk(g1.lease_id(), 1024).unwrap();
        assert_eq!(c1, (0, 0, 1));
        let c2 = mgr
            .lock()
            .unwrap()
            .acquire_chunk(g1.lease_id(), 12 * 1024 * 1024)
            .unwrap();
        assert_eq!(c2, (0, 16 * 1024 * 1024, 2));

        // Client 2 leases the remaining 8 MiB slot in slab 0 (offset 8 MiB) without colliding!
        let c3 = mgr
            .lock()
            .unwrap()
            .acquire_chunk(g2.lease_id(), 8 * 1024 * 1024)
            .unwrap();
        assert_eq!(c3, (0, 8 * 1024 * 1024, 1));

        // Explicit release of c2 frees slab 0's upper 16 MiB immediately.
        assert!(mgr.lock().unwrap().release_chunk(g1.lease_id(), 0, 16 * 1024 * 1024, 2));
        let c4 = mgr
            .lock()
            .unwrap()
            .acquire_chunk(g2.lease_id(), 16 * 1024 * 1024)
            .unwrap();
        assert_eq!(c4, (0, 16 * 1024 * 1024, 2));

        // Dropping g1 and g2 reclaims all chunks so a full 32 MiB run in slab 0 can be leased!
        drop(g1);
        drop(g2);
        let (g3, _) = LeaseGuard::acquire_ondemand(mgr.clone());
        let g3 = g3.unwrap();
        let full = mgr
            .lock()
            .unwrap()
            .acquire_chunk(g3.lease_id(), 32 * 1024 * 1024)
            .unwrap();
        assert_eq!(full, (0, 0, 4));

        // Verify 16-byte wire codec round-trips cleanly.
        let req = BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_ACQUIRE,
            arg0: 8 * 1024 * 1024,
            arg1: 0,
        };
        assert_eq!(BrokerChunkReq::from_le_bytes(&req.to_le_bytes()), req);
        let resp = BrokerChunkResp {
            magic: BROKER_CHUNK_MAGIC,
            status: BROKER_CHUNK_STATUS_GRANTED,
            slab_id: 2,
            chunk_count: 1,
            base_offset: 8 * 1024 * 1024,
        };
        assert_eq!(BrokerChunkResp::from_le_bytes(&resp.to_le_bytes()), resp);
    }

    #[test]
    fn lease_manager_reset_after_host_restart_ignores_stale_guard_drops() {
        let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
            2,
            1,
            32 * 1024 * 1024,
            64 * 1024 * 1024,
        )));

        // Old epoch client holds queue 0.
        let (stale_guard, r_old) = LeaseGuard::acquire_ondemand(mgr.clone());
        assert_eq!(r_old.queue_start, 0);

        // Host restarts with 4 queues -> broker resets LeaseManager.
        mgr.lock().unwrap().reset_geometry(4, 2, 32 * 1024 * 1024);
        assert_eq!(mgr.lock().unwrap().active_count(), 0);

        // New epoch client receives queue 0 under a strictly newer monotonic lease_id.
        let (fresh_guard, r_new) = LeaseGuard::acquire_ondemand(mgr.clone());
        assert_eq!(r_new.queue_start, 0);
        assert_eq!(mgr.lock().unwrap().active_count(), 1);

        // Late drop of stale_guard from the old epoch MUST NOT release fresh_guard's lease!
        drop(stale_guard);
        assert_eq!(mgr.lock().unwrap().active_count(), 1);

        // Dropping fresh_guard releases it cleanly.
        drop(fresh_guard);
        assert_eq!(mgr.lock().unwrap().active_count(), 0);
    }
}
