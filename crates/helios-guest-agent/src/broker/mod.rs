//! Multi-process SHM queue and `COHERENT_SHM` super-slab lease manager & IPC servers
//! (Linux Unix domain socket + `SCM_RIGHTS` FD passing; Windows Named Pipe broker).

use helios_shm::layout::FLAG_SYNC_REPLY;
use helios_shm::region::{ShmGuestSession, ShmRegion};
use std::time::{Duration, Instant};

/// Reclaims any orphaned host contexts/devices owned by `queue_start..queue_start + queue_count`,
/// waits for the host completion ack (up to a bounded timeout), and drains/resyncs `comp_rx`
/// and `bulk_rx` before the broker returns the queue range to the free pool.
///
/// Returns the list of queue IDs whose `take_queue_channel`, `push_blocking`, or
/// `OP_CTRL_DESTROY_CONTEXT` ack failed or timed out while the host session was still live
/// (callers MUST quarantine those queues instead of returning them to `free_queues`).
///
/// When `expected_epoch` is `Some(epoch)`, skips reclaiming if `helios-host` has already restarted
/// under a different `session_epoch` or shut down, preventing stale disconnect traffic from
/// landing in a newly initialized host session's queues.
pub fn reclaim_queues_for_epoch(
    region: &ShmRegion,
    queue_start: u32,
    queue_count: u32,
    expected_epoch: Option<u64>,
) -> Vec<u32> {
    let mut quarantined = Vec::new();
    let Ok(mut sess) = ShmGuestSession::attach_existing(region.clone()) else {
        return quarantined;
    };
    if let Some(exp) = expected_epoch {
        if sess.attached_session_epoch() != exp || sess.is_host_session_stale() {
            return quarantined;
        }
    }
    let mut rx_buf = Vec::with_capacity(256);
    for q in queue_start..queue_start.saturating_add(queue_count) {
        if sess.is_host_session_stale() {
            return quarantined;
        }
        let Ok(mut ch) = sess.take_queue_channel(q, None) else {
            quarantined.push(q);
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
            .is_err()
        {
            if !sess.is_host_session_stale() {
                quarantined.push(q);
            }
            continue;
        }

        let deadline = Instant::now() + Duration::from_millis(500);
        let mut acked = false;
        loop {
            if sess.is_host_session_stale() {
                return quarantined;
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
                        acked = true;
                        break;
                    }
                }
                Ok(None) => continue,
                Err(_) => break,
            }
        }

        if !acked {
            if !sess.is_host_session_stale() {
                quarantined.push(q);
            }
            continue;
        }

        // Ensure `comp_rx` and `bulk_rx` are cleanly resynced before handing the queue to a new client.
        ch.comp_rx.resync_drop_pending();
        if let Some(ref mut bulk_rx) = ch.bulk_rx {
            bulk_rx.resync_drop_pending();
        }
    }
    quarantined
}

#[allow(dead_code)]
pub fn reclaim_queues_on_disconnect(
    region: &ShmRegion,
    queue_start: u32,
    queue_count: u32,
) -> Vec<u32> {
    reclaim_queues_for_epoch(region, queue_start, queue_count, None)
}

/// Wire magic matching `helios-vk-icd/src/transport.rs` (`*b"HLBR"`).
pub const BROKER_LEASE_MAGIC: [u8; 4] = *b"HLBR";
pub const BROKER_STATUS_GRANTED: u32 = 0;
pub const BROKER_STATUS_OVERFLOW_VSOCK: u32 = 1;
/// Sentinel `slab_start` in `BrokerLeaseReply` (paired with `slab_count = 0`) signaling that the
/// broker manages the `COHERENT_SHM` heap dynamically in `SUB_SLAB_CHUNK_SIZE` (8 MiB) on-demand
/// chunks over the persistent client socket/pipe (`BrokerChunkReq` / `BrokerChunkResp`).
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_ONDEMAND_SLAB_MARKER: u32 = u32::MAX;

/// Granularity of on-demand sub-slab chunks leased within each host `32 MiB` super-slab.
/// `8 MiB` fits a full `1920x1080` BGRA frame (`8,294,400 B <= 8,388,608 B`) in a single chunk
/// and multiplies concurrency 4× (e.g. `20 × 8 MiB` chunks in a `256 MiB` VM BAR2) while still
/// coalescing contiguous `16 MiB` / `32 MiB` runs for huge allocations!
pub const SUB_SLAB_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_CHUNK_MAGIC: [u8; 4] = *b"HLBC";
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_CHUNK_OP_ACQUIRE: u32 = 1;
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_CHUNK_OP_RELEASE: u32 = 2;
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_CHUNK_STATUS_GRANTED: u32 = 0;
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub const BROKER_CHUNK_STATUS_EXHAUSTED: u32 = 1;

/// Dispatches a validated 16-byte `BrokerChunkReq` against `LeaseManager` for `lease_id`
/// (shared between the Linux Unix-socket broker and Windows `helios_shm.sys` Named Pipe broker).
#[cfg_attr(not(any(unix, windows, test)), allow(dead_code))]
pub(crate) fn handle_chunk_request(
    mgr: &std::sync::Arc<std::sync::Mutex<LeaseManager>>,
    lease_id: u64,
    req: BrokerChunkReq,
) -> BrokerChunkResp {
    let opcode = req.opcode();
    let echoed_op = opcode as u8;
    let req_id = req.req_id();
    match opcode {
        BROKER_CHUNK_OP_ACQUIRE => {
            let min_bytes = (req.arg0 as u64).max(1);
            let granted = mgr
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .acquire_chunk(lease_id, min_bytes);
            match granted {
                Some((slab_id, base_offset, chunk_count)) => BrokerChunkResp {
                    magic: BROKER_CHUNK_MAGIC,
                    status: BROKER_CHUNK_STATUS_GRANTED,
                    op: echoed_op,
                    req_id,
                    slab_id,
                    chunk_count,
                    base_offset,
                },
                None => BrokerChunkResp {
                    magic: BROKER_CHUNK_MAGIC,
                    status: BROKER_CHUNK_STATUS_EXHAUSTED,
                    op: echoed_op,
                    req_id,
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
            let ok = mgr.lock().unwrap_or_else(|e| e.into_inner()).release_chunk(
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
                op: echoed_op,
                req_id,
                slab_id,
                chunk_count,
                base_offset,
            }
        }
        _ => BrokerChunkResp {
            magic: BROKER_CHUNK_MAGIC,
            status: BROKER_CHUNK_STATUS_EXHAUSTED,
            op: echoed_op,
            req_id,
            slab_id: 0,
            chunk_count: 0,
            base_offset: 0,
        },
    }
}

mod lease;
pub mod policy;
mod protocol;
pub mod steam_watch;
#[cfg(test)]
mod tests;
#[cfg(unix)]
pub mod unix_server;
#[cfg(windows)]
mod windows_multi;
#[cfg(windows)]
pub mod windows_server;

pub use lease::{compute_super_slab_geometry, LeaseGuard, LeaseManager};
pub use protocol::{BrokerChunkReq, BrokerChunkResp, BrokerLeaseReply};
