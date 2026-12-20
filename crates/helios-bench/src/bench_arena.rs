//! Bench 2: Bulk Data Arena & Copy-Before-Validate TOCTOU throughput (4 KiB, 64 KiB, 1 MiB, 4 MiB).

use crate::stats::LatencyStats;
use helios_proto::opcodes::OP_VK_WRITE_MEMORY_RANGE;
use helios_shm::{
    BulkArenaRef, ShmGuestSession, ShmHostSession, ShmLayoutConfig, ShmRegion, DOORBELL_MODE_FUTEX,
    FEAT_BULK_ARENA, FLAG_BULK_REF,
};
use serde::Serialize;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct ArenaSizeResult {
    pub payload_bytes: usize,
    pub label: String,
    pub iterations: usize,
    pub total_mib: f64,
    pub throughput_gb_per_sec: f64,
    pub transfer_latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArenaBenchReport {
    pub sizes: Vec<ArenaSizeResult>,
}

pub fn run(quick: bool) -> Result<ArenaBenchReport, String> {
    let cases: &[(usize, &str, usize)] = if quick {
        &[
            (4 * 1024, "4 KiB", 256),
            (64 * 1024, "64 KiB", 128),
            (1024 * 1024, "1 MiB", 32),
            (4 * 1024 * 1024, "4 MiB", 12),
        ]
    } else {
        &[
            (4 * 1024, "4 KiB", 4_000),
            (64 * 1024, "64 KiB", 2_000),
            (1024 * 1024, "1 MiB", 256),
            (4 * 1024 * 1024, "4 MiB", 96),
        ]
    };

    // 16 MiB bulk arena -> 12 MiB G2H sub-arena -> supports up to 6 MiB single slices (<= cap/2).
    let layout = ShmLayoutConfig {
        total_shm_size: 32 * 1024 * 1024,
        queue_count: 1,
        cmd_ring_capacity: 2 * 1024 * 1024,
        comp_ring_capacity: 256 * 1024,
        bulk_per_queue_bytes: 16 * 1024 * 1024,
        coherent_heap_align: 4096,
        host_features: FEAT_BULK_ARENA,
        doorbell_mode: DOORBELL_MODE_FUTEX,
        spin_budget_ns: 50_000,
        session_epoch: 1,
    };

    let region = ShmRegion::create_memfd("helios-bench-arena", layout.total_shm_size)
        .map_err(|e| format!("create_memfd failed: {e}"))?;
    let guest_region = region.clone();
    let host =
        ShmHostSession::init(region, layout).map_err(|e| format!("ShmHostSession::init: {e}"))?;
    let host_arc = Arc::new(Mutex::new(host));
    let host_hs = Arc::clone(&host_arc);

    let hs = thread::spawn(move || {
        let h = host_hs.lock().expect("host lock poisoned");
        h.wait_guest_handshake(Duration::from_secs(5))
    });
    let mut guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA,
        1,
        Duration::from_secs(5),
    )
    .map_err(|e| format!("ShmGuestSession::attach: {e}"))?;
    hs.join()
        .map_err(|_| "arena handshake panicked".to_string())?
        .map_err(|e| format!("arena handshake failed: {e}"))?;

    let mut host = Arc::try_unwrap(host_arc)
        .map_err(|_| "unwrap host failed".to_string())?
        .into_inner()
        .map_err(|_| "host lock poisoned".to_string())?;

    let mut hq = host
        .take_queue_channel(0, None)
        .map_err(|e| format!("host take_queue_channel: {e}"))?;
    let mut gq = guest
        .take_queue_channel(0, None)
        .map_err(|e| format!("guest take_queue_channel: {e}"))?;

    let mut bulk_tx = gq
        .bulk_tx
        .take()
        .ok_or_else(|| "guest bulk_tx missing".to_string())?;
    let mut bulk_rx = hq
        .bulk_rx
        .take()
        .ok_or_else(|| "host bulk_rx missing".to_string())?;

    let mut results = Vec::with_capacity(cases.len());

    // Run each payload size through full SPSC CmdRing + BulkArena + TOCTOU copy-out.
    for &(size, label, iters) in cases {
        let mut src = vec![0u8; size];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        let expected_first = src[0];
        let expected_last = src[size - 1];

        let barrier = Arc::new(Barrier::new(2));
        let b_cons = Arc::clone(&barrier);

        let mut cmd_rx = hq.cmd_rx;
        let mut b_rx = bulk_rx;
        let cons = thread::spawn(move || -> Result<(helios_shm::RingConsumer, helios_shm::BulkArenaConsumer, u64), String> {
            let mut pkt_buf = Vec::with_capacity(128);
            let mut copy_out_buf = Vec::with_capacity(size);
            let mut checksum = 0u64;
            b_cons.wait();
            for _ in 0..iters {
                let hdr = cmd_rx
                    .pop_blocking(&mut pkt_buf, Some(Duration::from_secs(10)))
                    .map_err(|e| format!("arena cmd_rx fault: {e}"))?
                    .ok_or_else(|| "arena cmd_rx timeout".to_string())?;
                if (hdr.flags & FLAG_BULK_REF) == 0 || pkt_buf.len() < 32 + 16 {
                    return Err("missing BulkArenaRef header".into());
                }
                let arena_ref: BulkArenaRef =
                    bytemuck::pod_read_unaligned(&pkt_buf[32..32 + 16]);
                b_rx.read_copy_out(&arena_ref, &mut copy_out_buf)
                    .map_err(|e| format!("read_copy_out fault: {e}"))?;
                if copy_out_buf.len() != size
                    || copy_out_buf[0] != expected_first
                    || copy_out_buf[size - 1] != expected_last
                {
                    return Err("copy-out integrity mismatch".into());
                }
                checksum = checksum.wrapping_add(copy_out_buf[size / 2] as u64);
                cmd_rx.publish_consumed_seq(hdr.seq_id);
            }
            Ok((cmd_rx, b_rx, checksum))
        });

        let mut samples = Vec::with_capacity(iters);
        barrier.wait();
        let t_total = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            let aref = bulk_tx
                .write_blocking(&src, Some(Duration::from_secs(10)))
                .map_err(|e| format!("bulk_tx write_blocking: {e}"))?;
            let seq = gq.cmd_tx.alloc_seq();
            gq.cmd_tx
                .push_blocking(
                    OP_VK_WRITE_MEMORY_RANGE,
                    FLAG_BULK_REF,
                    seq,
                    1,
                    bytemuck::bytes_of(&aref),
                    Some(Duration::from_secs(10)),
                )
                .map_err(|e| format!("cmd_tx push_blocking: {e}"))?;
            samples.push(t0.elapsed().as_nanos() as u64);
        }

        let (returned_cmd_rx, returned_bulk_rx, checksum) = cons
            .join()
            .map_err(|_| "arena consumer panicked".to_string())??;
        let elapsed_s = t_total.elapsed().as_secs_f64().max(1e-9);
        std::hint::black_box(checksum);

        hq.cmd_rx = returned_cmd_rx;
        bulk_rx = returned_bulk_rx;

        let total_bytes = (size as f64) * (iters as f64);
        let gb_per_sec = total_bytes / (1024.0 * 1024.0 * 1024.0) / elapsed_s;

        results.push(ArenaSizeResult {
            payload_bytes: size,
            label: label.to_string(),
            iterations: iters,
            total_mib: total_bytes / (1024.0 * 1024.0),
            throughput_gb_per_sec: gb_per_sec,
            transfer_latency: LatencyStats::from_samples_ns(samples),
        });
    }

    Ok(ArenaBenchReport { sizes: results })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_bench_quick_passes() {
        let rep = run(true).expect("arena bench quick should succeed");
        assert_eq!(rep.sizes.len(), 4);
        for s in &rep.sizes {
            assert!(s.throughput_gb_per_sec > 0.0);
        }
    }
}
