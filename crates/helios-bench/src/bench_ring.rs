//! Bench 1: SHM lock-free SPSC ring latency & throughput vs TCP loopback (`AF_INET`) baseline.

use crate::stats::{create_bench_shm, LatencyStats};
use helios_proto::opcodes::OP_CTRL_PING;
use helios_proto::stream::{read_stream_packet, write_stream_packet, DEFAULT_POST_AUTH_LIMIT};
use helios_shm::{
    ShmGuestSession, ShmHostSession, ShmLayoutConfig, DOORBELL_MODE_FUTEX, FEAT_BULK_ARENA,
    FEAT_MULTI_QUEUE, FLAG_SYNC_REPLY,
};
use serde::Serialize;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct RingBenchReport {
    pub shm_rtt: LatencyStats,
    pub tcp_rtt: LatencyStats,
    pub rtt_speedup_p50_x: f64,
    pub rtt_speedup_p99_x: f64,
    pub shm_async_1q_ops_per_sec: f64,
    pub shm_async_1q_mb_per_sec: f64,
    pub shm_async_1q_enqueue: LatencyStats,
    pub shm_async_4q_ops_per_sec: f64,
    pub shm_async_4q_mb_per_sec: f64,
    pub tcp_pipelined_ops_per_sec: f64,
    pub tcp_pipelined_mb_per_sec: f64,
    pub throughput_speedup_1q_x: f64,
    pub throughput_speedup_4q_x: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct RingBenchConfig {
    pub rtt_warmup: usize,
    pub rtt_iters: usize,
    pub tcp_rtt_iters: usize,
    pub throughput_packets_per_queue: usize,
    pub tcp_throughput_packets: usize,
    pub payload_bytes: usize,
}

impl RingBenchConfig {
    pub fn standard() -> Self {
        Self {
            rtt_warmup: 2_000,
            rtt_iters: 20_000,
            tcp_rtt_iters: 5_000,
            throughput_packets_per_queue: 250_000,
            tcp_throughput_packets: 50_000,
            payload_bytes: 32,
        }
    }

    pub fn quick() -> Self {
        Self {
            rtt_warmup: 200,
            rtt_iters: 2_000,
            tcp_rtt_iters: 500,
            throughput_packets_per_queue: 20_000,
            tcp_throughput_packets: 5_000,
            payload_bytes: 32,
        }
    }
}

pub fn run(cfg: RingBenchConfig) -> Result<RingBenchReport, String> {
    let shm_rtt = bench_shm_rtt(cfg.rtt_warmup, cfg.rtt_iters, cfg.payload_bytes)?;
    let tcp_rtt = bench_tcp_rtt(
        cfg.rtt_warmup.min(500),
        cfg.tcp_rtt_iters,
        cfg.payload_bytes,
    )?;

    let (shm_1q_ops, shm_1q_mb, shm_1q_enq) =
        bench_shm_throughput(1, cfg.throughput_packets_per_queue, cfg.payload_bytes)?;
    let (shm_4q_ops, shm_4q_mb, _) =
        bench_shm_throughput(4, cfg.throughput_packets_per_queue, cfg.payload_bytes)?;
    let (tcp_ops, tcp_mb) = bench_tcp_throughput(cfg.tcp_throughput_packets, cfg.payload_bytes)?;

    let rtt_speedup_p50_x = if shm_rtt.p50_ns > 0 {
        tcp_rtt.p50_ns as f64 / shm_rtt.p50_ns as f64
    } else {
        0.0
    };
    let rtt_speedup_p99_x = if shm_rtt.p99_ns > 0 {
        tcp_rtt.p99_ns as f64 / shm_rtt.p99_ns as f64
    } else {
        0.0
    };
    let throughput_speedup_1q_x = if tcp_ops > 0.0 {
        shm_1q_ops / tcp_ops
    } else {
        0.0
    };
    let throughput_speedup_4q_x = if tcp_ops > 0.0 {
        shm_4q_ops / tcp_ops
    } else {
        0.0
    };

    Ok(RingBenchReport {
        shm_rtt,
        tcp_rtt,
        rtt_speedup_p50_x,
        rtt_speedup_p99_x,
        shm_async_1q_ops_per_sec: shm_1q_ops,
        shm_async_1q_mb_per_sec: shm_1q_mb,
        shm_async_1q_enqueue: shm_1q_enq,
        shm_async_4q_ops_per_sec: shm_4q_ops,
        shm_async_4q_mb_per_sec: shm_4q_mb,
        tcp_pipelined_ops_per_sec: tcp_ops,
        tcp_pipelined_mb_per_sec: tcp_mb,
        throughput_speedup_1q_x,
        throughput_speedup_4q_x,
    })
}

fn create_shm_pair(queue_count: u32) -> Result<(ShmHostSession, ShmGuestSession), String> {
    let layout = ShmLayoutConfig {
        total_shm_size: (queue_count as u64) * 4 * 1024 * 1024 + 4 * 1024 * 1024,
        queue_count,
        cmd_ring_capacity: 2 * 1024 * 1024,
        comp_ring_capacity: 256 * 1024,
        bulk_per_queue_bytes: 256 * 1024,
        coherent_heap_align: 4096,
        host_features: FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
        doorbell_mode: DOORBELL_MODE_FUTEX,
        spin_budget_ns: 50_000,
        session_epoch: 1,
    };

    let region = create_bench_shm("helios-bench-ring", layout.total_shm_size)?;
    let guest_region = region.clone();
    let host =
        ShmHostSession::init(region, layout).map_err(|e| format!("ShmHostSession::init: {e}"))?;

    let host_ref = Arc::new(std::sync::Mutex::new(host));
    let host_hs = Arc::clone(&host_ref);
    let handshake_thread = thread::spawn(move || {
        let h = host_hs.lock().expect("host lock poisoned");
        h.wait_guest_handshake(Duration::from_secs(5))
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
        queue_count,
        Duration::from_secs(5),
    )
    .map_err(|e| format!("ShmGuestSession::attach: {e}"))?;

    handshake_thread
        .join()
        .map_err(|_| "handshake thread panicked".to_string())?
        .map_err(|e| format!("host handshake failed: {e}"))?;

    let host = Arc::try_unwrap(host_ref)
        .map_err(|_| "failed to unwrap host session".to_string())?
        .into_inner()
        .map_err(|_| "host lock poisoned".to_string())?;

    Ok((host, guest))
}

fn bench_shm_rtt(
    warmup: usize,
    iters: usize,
    payload_bytes: usize,
) -> Result<LatencyStats, String> {
    let (mut host, mut guest) = create_shm_pair(1)?;
    let mut hq = host
        .take_queue_channel(0, None)
        .map_err(|e| format!("host take_queue_channel: {e}"))?;
    let mut gq = guest
        .take_queue_channel(0, None)
        .map_err(|e| format!("guest take_queue_channel: {e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let total_msgs = warmup + iters;

    let server = thread::spawn(move || -> Result<(), String> {
        let mut rx_buf = Vec::with_capacity(1024);
        let mut count = 0usize;
        while count < total_msgs && !stop_srv.load(Ordering::Relaxed) {
            match hq
                .cmd_rx
                .pop_blocking(&mut rx_buf, Some(Duration::from_millis(50)))
            {
                Ok(Some(hdr)) => {
                    hq.comp_tx
                        .push_blocking(
                            hdr.opcode,
                            0,
                            hdr.seq_id,
                            hdr.context_id,
                            &rx_buf[32..],
                            Some(Duration::from_secs(5)),
                        )
                        .map_err(|e| format!("host comp_tx push: {e}"))?;
                    hq.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    count += 1;
                }
                Ok(None) => continue,
                Err(e) => return Err(format!("host cmd_rx fault: {e}")),
            }
        }
        Ok(())
    });

    let payload = vec![0xA5u8; payload_bytes];
    let mut comp_buf = Vec::with_capacity(1024);
    let mut samples = Vec::with_capacity(iters);

    for i in 0..total_msgs {
        let seq = gq.cmd_tx.alloc_seq();
        let t0 = Instant::now();
        gq.cmd_tx
            .push_blocking(
                OP_CTRL_PING,
                FLAG_SYNC_REPLY,
                seq,
                1,
                &payload,
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("guest cmd_tx push: {e}"))?;
        let resp = gq
            .comp_rx
            .pop_blocking(&mut comp_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("guest comp_rx fault: {e}"))?
            .ok_or_else(|| "guest comp_rx timeout".to_string())?;
        let dt_ns = t0.elapsed().as_nanos() as u64;
        if resp.seq_id != seq {
            stop.store(true, Ordering::Relaxed);
            return Err(format!("seq mismatch: expected {seq}, got {}", resp.seq_id));
        }
        if i >= warmup {
            samples.push(dt_ns);
        }
    }

    stop.store(true, Ordering::Relaxed);
    server
        .join()
        .map_err(|_| "shm rtt server thread panicked".to_string())??;

    Ok(LatencyStats::from_samples_ns(samples))
}

fn bench_tcp_rtt(
    warmup: usize,
    iters: usize,
    payload_bytes: usize,
) -> Result<LatencyStats, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("tcp bind failed: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("tcp local_addr failed: {e}"))?;
    let total_msgs = warmup + iters;

    let server = thread::spawn(move || -> Result<(), String> {
        let (mut sock, _) = listener
            .accept()
            .map_err(|e| format!("tcp accept failed: {e}"))?;
        let _ = sock.set_nodelay(true);
        let mut buf = Vec::with_capacity(1024);
        for _ in 0..total_msgs {
            let hdr = read_stream_packet(&mut sock, DEFAULT_POST_AUTH_LIMIT, false, &mut buf)
                .map_err(|e| format!("tcp server read: {e}"))?;
            write_stream_packet(
                &mut sock,
                hdr.opcode,
                0,
                hdr.seq_id,
                hdr.context_id,
                &buf,
                false,
            )
            .map_err(|e| format!("tcp server write: {e}"))?;
        }
        Ok(())
    });

    let mut client = TcpStream::connect(addr).map_err(|e| format!("tcp connect failed: {e}"))?;
    let _ = client.set_nodelay(true);
    let payload = vec![0x5Au8; payload_bytes];
    let mut rx = Vec::with_capacity(1024);
    let mut samples = Vec::with_capacity(iters);

    for i in 0..total_msgs {
        let seq = (i + 1) as u64;
        let t0 = Instant::now();
        write_stream_packet(
            &mut client,
            OP_CTRL_PING,
            FLAG_SYNC_REPLY,
            seq,
            1,
            &payload,
            false,
        )
        .map_err(|e| format!("tcp client write: {e}"))?;
        let resp = read_stream_packet(&mut client, DEFAULT_POST_AUTH_LIMIT, false, &mut rx)
            .map_err(|e| format!("tcp client read: {e}"))?;
        let dt_ns = t0.elapsed().as_nanos() as u64;
        if resp.seq_id != seq {
            return Err(format!("tcp seq mismatch: {seq} != {}", resp.seq_id));
        }
        if i >= warmup {
            samples.push(dt_ns);
        }
    }

    server
        .join()
        .map_err(|_| "tcp rtt server thread panicked".to_string())??;

    Ok(LatencyStats::from_samples_ns(samples))
}

fn bench_shm_throughput(
    queues: u32,
    packets_per_queue: usize,
    payload_bytes: usize,
) -> Result<(f64, f64, LatencyStats), String> {
    let (mut host, mut guest) = create_shm_pair(queues)?;
    let start_barrier = Arc::new(Barrier::new((queues as usize) * 2 + 1));
    let mut consumer_handles = Vec::with_capacity(queues as usize);
    let mut producer_handles = Vec::with_capacity(queues as usize);
    let record_enqueue = queues == 1;

    for q in 0..queues {
        let mut hq = host
            .take_queue_channel(q, None)
            .map_err(|e| format!("host take_queue_channel({q}): {e}"))?;
        let mut gq = guest
            .take_queue_channel(q, None)
            .map_err(|e| format!("guest take_queue_channel({q}): {e}"))?;

        let b_cons = Arc::clone(&start_barrier);
        consumer_handles.push(thread::spawn(move || -> Result<(), String> {
            let mut rx_buf = Vec::with_capacity(256);
            b_cons.wait();
            let mut received = 0usize;
            let mut last_seq = 0u64;
            while received < packets_per_queue {
                match hq
                    .cmd_rx
                    .pop_blocking(&mut rx_buf, Some(Duration::from_secs(5)))
                {
                    Ok(Some(hdr)) => {
                        last_seq = hdr.seq_id;
                        received += 1;
                    }
                    Ok(None) => return Err(format!("consumer q={q} timed out at {received}")),
                    Err(e) => return Err(format!("consumer q={q} fault: {e}")),
                }
            }
            hq.cmd_rx.publish_consumed_seq(last_seq);
            Ok(())
        }));

        let b_prod = Arc::clone(&start_barrier);
        producer_handles.push(thread::spawn(move || -> Result<Vec<u64>, String> {
            let payload = vec![0x3Cu8; payload_bytes];
            let mut samples = if record_enqueue {
                Vec::with_capacity(packets_per_queue.min(20_000))
            } else {
                Vec::new()
            };
            let stride = (packets_per_queue / 20_000).max(1);
            b_prod.wait();
            for i in 0..packets_per_queue {
                let seq = gq.cmd_tx.alloc_seq();
                if record_enqueue && i % stride == 0 {
                    let t0 = Instant::now();
                    gq.cmd_tx
                        .push_blocking(
                            OP_CTRL_PING,
                            0,
                            seq,
                            1,
                            &payload,
                            Some(Duration::from_secs(5)),
                        )
                        .map_err(|e| format!("producer q={q} push: {e}"))?;
                    samples.push(t0.elapsed().as_nanos() as u64);
                } else {
                    gq.cmd_tx
                        .push_blocking(
                            OP_CTRL_PING,
                            0,
                            seq,
                            1,
                            &payload,
                            Some(Duration::from_secs(5)),
                        )
                        .map_err(|e| format!("producer q={q} push: {e}"))?;
                }
            }
            Ok(samples)
        }));
    }

    start_barrier.wait();
    let t0 = Instant::now();

    let mut enqueue_samples = Vec::new();
    for h in producer_handles {
        let s = h
            .join()
            .map_err(|_| "producer thread panicked".to_string())??;
        if enqueue_samples.is_empty() {
            enqueue_samples = s;
        }
    }
    for h in consumer_handles {
        h.join()
            .map_err(|_| "consumer thread panicked".to_string())??;
    }

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let total_pkts = (queues as usize * packets_per_queue) as f64;
    let bytes_per_pkt = (32 + payload_bytes) as f64;
    let ops_per_sec = total_pkts / elapsed_s;
    let mb_per_sec = (total_pkts * bytes_per_pkt) / (1024.0 * 1024.0) / elapsed_s;

    Ok((
        ops_per_sec,
        mb_per_sec,
        LatencyStats::from_samples_ns(enqueue_samples),
    ))
}

fn bench_tcp_throughput(packets: usize, payload_bytes: usize) -> Result<(f64, f64), String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("tcp bind failed: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("tcp local_addr failed: {e}"))?;
    let barrier = Arc::new(Barrier::new(2));
    let b_srv = Arc::clone(&barrier);

    let server = thread::spawn(move || -> Result<(), String> {
        let (sock, _) = listener
            .accept()
            .map_err(|e| format!("tcp accept failed: {e}"))?;
        let _ = sock.set_nodelay(true);
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, sock);
        let mut buf = Vec::with_capacity(256);
        b_srv.wait();
        for _ in 0..packets {
            let _ = read_stream_packet(&mut reader, DEFAULT_POST_AUTH_LIMIT, false, &mut buf)
                .map_err(|e| format!("tcp throughput read: {e}"))?;
        }
        Ok(())
    });

    let mut sock = TcpStream::connect(addr).map_err(|e| format!("tcp connect failed: {e}"))?;
    let _ = sock.set_nodelay(true);
    let payload = vec![0x77u8; payload_bytes];

    // Write each packet directly to the TCP socket (immediate visibility to receiver,
    // apples-to-apples with SPSC SHM ring per-packet atomic publish).
    barrier.wait();
    let t0 = Instant::now();
    for i in 0..packets {
        write_stream_packet(
            &mut sock,
            OP_CTRL_PING,
            0,
            (i + 1) as u64,
            1,
            &payload,
            false,
        )
        .map_err(|e| format!("tcp throughput write: {e}"))?;
    }

    server
        .join()
        .map_err(|_| "tcp throughput server panicked".to_string())??;

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
    let ops_per_sec = packets as f64 / elapsed_s;
    let mb_per_sec = (packets as f64 * (32 + payload_bytes) as f64) / (1024.0 * 1024.0) / elapsed_s;
    Ok((ops_per_sec, mb_per_sec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_bench_quick_passes() {
        let rep = run(RingBenchConfig::quick()).expect("ring bench quick should succeed");
        assert!(rep.shm_rtt.samples == 2_000);
        assert!(rep.tcp_rtt.samples == 500);
        assert!(rep.shm_async_1q_ops_per_sec > 0.0);
        assert!(rep.shm_async_4q_ops_per_sec > 0.0);
        assert!(rep.tcp_pipelined_ops_per_sec > 0.0);
    }
}
