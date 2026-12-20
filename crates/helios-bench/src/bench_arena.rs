//! Bench 2: Bulk Data Arena & Copy-Before-Validate TOCTOU throughput (4 KiB..4 MiB G2H)
//! plus G2H + H2G (`FLAG_BULK_REF` > 256 KiB) canonical C2 round-trip verification.

use crate::stats::{create_bench_shm, LatencyStats};
use helios_proto::opcodes::{OP_VK_READ_MEMORY_RANGE, OP_VK_WRITE_MEMORY_RANGE};
use helios_proto::{decode_bulk_ref, encode_bulk_ref};
use helios_shm::{
    ShmGuestSession, ShmHostSession, ShmLayoutConfig, DOORBELL_MODE_FUTEX, FEAT_BULK_ARENA,
    FLAG_BULK_REF, FLAG_SYNC_REPLY,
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
pub struct BulkRoundTripResult {
    pub payload_bytes: usize,
    pub iterations: usize,
    pub bidirectional_gb_per_sec: f64,
    pub rtt_latency: LatencyStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArenaBenchReport {
    pub sizes: Vec<ArenaSizeResult>,
    pub g2h_h2g_roundtrip: BulkRoundTripResult,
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

    // 16 MiB bulk arena -> 12 MiB G2H (max slice 6 MiB) + 4 MiB H2G (max slice 2 MiB).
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

    let region = create_bench_shm("helios-bench-arena", layout.total_shm_size)?;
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

    let mut g2h_tx = gq
        .bulk_tx
        .take()
        .ok_or_else(|| "guest bulk_tx missing".to_string())?;
    let mut h2g_rx = gq
        .bulk_rx
        .take()
        .ok_or_else(|| "guest bulk_rx missing".to_string())?;
    let mut g2h_rx = hq
        .bulk_rx
        .take()
        .ok_or_else(|| "host bulk_rx missing".to_string())?;
    let mut h2g_tx = hq
        .bulk_tx
        .take()
        .ok_or_else(|| "host bulk_tx missing".to_string())?;

    let mut results = Vec::with_capacity(cases.len());

    // Part 1: One-way G2H SPSC CmdRing + BulkArena + TOCTOU copy-out (4 KiB..4 MiB).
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
        let mut b_rx = g2h_rx;
        let cons = thread::spawn(
            move || -> Result<(helios_shm::RingConsumer, helios_shm::BulkArenaConsumer, u64), String> {
                let mut pkt_buf = Vec::with_capacity(128);
                let mut copy_out_buf = Vec::with_capacity(size);
                let mut checksum = 0u64;
                b_cons.wait();
                for _ in 0..iters {
                    let hdr = cmd_rx
                        .pop_blocking(&mut pkt_buf, Some(Duration::from_secs(10)))
                        .map_err(|e| format!("arena cmd_rx fault: {e}"))?
                        .ok_or_else(|| "arena cmd_rx timeout".to_string())?;
                    if (hdr.flags & FLAG_BULK_REF) == 0 {
                        return Err("missing FLAG_BULK_REF".into());
                    }
                    let arena_ref = decode_bulk_ref(&pkt_buf[32..])
                        .map_err(|e| format!("decode_bulk_ref failed: {e}"))?;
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
            },
        );

        let mut samples = Vec::with_capacity(iters);
        barrier.wait();
        let t_total = Instant::now();
        for _ in 0..iters {
            let t0 = Instant::now();
            let aref = g2h_tx
                .write_blocking(&src, Some(Duration::from_secs(10)))
                .map_err(|e| format!("bulk_tx write_blocking: {e}"))?;
            let ref_bytes = encode_bulk_ref(&aref);
            let seq = gq.cmd_tx.alloc_seq();
            gq.cmd_tx
                .push_blocking(
                    OP_VK_WRITE_MEMORY_RANGE,
                    FLAG_BULK_REF,
                    seq,
                    1,
                    &ref_bytes,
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
        g2h_rx = returned_bulk_rx;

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

    // Part 2: Canonical C2 G2H + H2G Bulk Arena round-trip (`FLAG_BULK_REF` > 256 KiB: 512 KiB).
    let rt_size = 512 * 1024usize;
    let rt_iters = if quick { 16usize } else { 128usize };
    let mut rt_src = vec![0u8; rt_size];
    for (i, b) in rt_src.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(17).wrapping_add(3);
    }

    let barrier = Arc::new(Barrier::new(2));
    let b_srv = Arc::clone(&barrier);
    let mut cmd_rx = hq.cmd_rx;
    let mut comp_tx = hq.comp_tx;

    let echo_host = thread::spawn(move || -> Result<(), String> {
        let mut pkt_buf = Vec::with_capacity(128);
        let mut g2h_copy = Vec::with_capacity(rt_size);
        b_srv.wait();
        for _ in 0..rt_iters {
            let hdr = cmd_rx
                .pop_blocking(&mut pkt_buf, Some(Duration::from_secs(10)))
                .map_err(|e| format!("rt cmd_rx fault: {e}"))?
                .ok_or_else(|| "rt cmd_rx timeout".to_string())?;
            if (hdr.flags & FLAG_BULK_REF) == 0 {
                return Err("rt missing G2H FLAG_BULK_REF".into());
            }
            let in_ref = decode_bulk_ref(&pkt_buf[32..])
                .map_err(|e| format!("rt decode G2H bulk ref: {e}"))?;
            g2h_rx
                .read_copy_out(&in_ref, &mut g2h_copy)
                .map_err(|e| format!("rt g2h read_copy_out: {e}"))?;

            // Invert first & last bytes so guest proves real host transform over H2G bulk reply.
            g2h_copy[0] ^= 0xFF;
            let last = g2h_copy.len() - 1;
            g2h_copy[last] ^= 0xFF;

            let out_ref = h2g_tx
                .write_blocking(&g2h_copy, Some(Duration::from_secs(10)))
                .map_err(|e| format!("rt h2g write_blocking: {e}"))?;
            let out_bytes = encode_bulk_ref(&out_ref);
            comp_tx
                .push_blocking(
                    hdr.opcode,
                    FLAG_BULK_REF,
                    hdr.seq_id,
                    hdr.context_id,
                    &out_bytes,
                    Some(Duration::from_secs(10)),
                )
                .map_err(|e| format!("rt comp_tx push: {e}"))?;
            cmd_rx.publish_consumed_seq(hdr.seq_id);
        }
        Ok(())
    });

    let mut comp_buf = Vec::with_capacity(128);
    let mut h2g_copy = Vec::with_capacity(rt_size);
    let mut rt_samples = Vec::with_capacity(rt_iters);
    let exp_first = rt_src[0] ^ 0xFF;
    let exp_last = rt_src[rt_size - 1] ^ 0xFF;

    barrier.wait();
    let t_rt_total = Instant::now();
    for _ in 0..rt_iters {
        let t0 = Instant::now();
        let in_ref = g2h_tx
            .write_blocking(&rt_src, Some(Duration::from_secs(10)))
            .map_err(|e| format!("rt g2h write: {e}"))?;
        let in_bytes = encode_bulk_ref(&in_ref);
        let seq = gq.cmd_tx.alloc_seq();
        gq.cmd_tx
            .push_blocking(
                OP_VK_READ_MEMORY_RANGE,
                FLAG_SYNC_REPLY | FLAG_BULK_REF,
                seq,
                1,
                &in_bytes,
                Some(Duration::from_secs(10)),
            )
            .map_err(|e| format!("rt cmd_tx push: {e}"))?;

        let resp_hdr = gq
            .comp_rx
            .pop_blocking(&mut comp_buf, Some(Duration::from_secs(10)))
            .map_err(|e| format!("rt comp_rx fault: {e}"))?
            .ok_or_else(|| "rt comp_rx timeout".to_string())?;
        if resp_hdr.seq_id != seq || (resp_hdr.flags & FLAG_BULK_REF) == 0 {
            return Err("rt missing H2G FLAG_BULK_REF or seq mismatch".into());
        }
        let out_ref = decode_bulk_ref(&comp_buf[32..])
            .map_err(|e| format!("rt decode H2G bulk ref: {e}"))?;
        h2g_rx
            .read_copy_out(&out_ref, &mut h2g_copy)
            .map_err(|e| format!("rt h2g read_copy_out: {e}"))?;
        let dt_ns = t0.elapsed().as_nanos() as u64;

        if h2g_copy.len() != rt_size
            || h2g_copy[0] != exp_first
            || h2g_copy[rt_size - 1] != exp_last
        {
            return Err("rt H2G copy-out integrity mismatch".into());
        }
        rt_samples.push(dt_ns);
    }
    let rt_elapsed_s = t_rt_total.elapsed().as_secs_f64().max(1e-9);
    echo_host
        .join()
        .map_err(|_| "rt echo host panicked".to_string())??;

    // Bidirectional bytes moved = 2 * rt_size per round-trip (G2H + H2G).
    let bidir_gb_s = (2.0 * rt_size as f64 * rt_iters as f64) / (1024.0 * 1024.0 * 1024.0) / rt_elapsed_s;

    Ok(ArenaBenchReport {
        sizes: results,
        g2h_h2g_roundtrip: BulkRoundTripResult {
            payload_bytes: rt_size,
            iterations: rt_iters,
            bidirectional_gb_per_sec: bidir_gb_s,
            rtt_latency: LatencyStats::from_samples_ns(rt_samples),
        },
    })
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
        assert_eq!(rep.g2h_h2g_roundtrip.payload_bytes, 512 * 1024);
        assert!(rep.g2h_h2g_roundtrip.bidirectional_gb_per_sec > 0.0);
    }
}
