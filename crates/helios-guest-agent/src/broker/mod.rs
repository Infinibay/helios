//! Multi-process SHM queue and `COHERENT_SHM` super-slab lease manager & IPC servers
//! (Linux Unix domain socket + `SCM_RIGHTS` FD passing; Windows Named Pipe broker).

use helios_shm::layout::FLAG_SYNC_REPLY;
use helios_shm::region::{ShmGuestSession, ShmRegion};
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

mod lease;
mod protocol;
#[cfg(test)]
mod tests;
#[cfg(unix)]
pub mod unix_server;
#[cfg(windows)]
pub mod windows_server;

pub use lease::compute_super_slab_geometry;
#[cfg(any(unix, test))]
pub use lease::{LeaseGuard, LeaseManager};
pub use protocol::BrokerLeaseReply;
#[cfg(any(unix, test))]
pub use protocol::{BrokerChunkReq, BrokerChunkResp};
