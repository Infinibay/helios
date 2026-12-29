#![deny(unsafe_op_in_unsafe_fn)]

//! `helios-bench` — Hardware-grounded microbenchmark & end-to-end validation suite for Helios.

#[forbid(unsafe_code)]
mod bench_arena;
mod bench_gpu;
#[forbid(unsafe_code)]
mod bench_hcmd;
#[forbid(unsafe_code)]
mod bench_ring;
#[forbid(unsafe_code)]
mod stats;

use bench_arena::ArenaBenchReport;
use bench_gpu::GpuBenchReport;
use bench_hcmd::HcmdBenchReport;
use bench_ring::{RingBenchConfig, RingBenchReport};
use serde::Serialize;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuiteSelection {
    All,
    Ring,
    Arena,
    Hcmd,
    Gpu,
}

#[derive(Debug, Serialize)]
struct FullBenchReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    ring: Option<RingBenchReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arena: Option<ArenaBenchReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hcmd: Option<HcmdBenchReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu: Option<GpuBenchReport>,
}

fn print_usage() {
    eprintln!(
        "Usage: helios-bench [all|ring|arena|hcmd|gpu] [--quick] [--json [PATH]]\n\
         \n\
         Subcommands:\n\
           all     Run all benchmarks (default)\n\
           ring    Bench 1: SHM lock-free SPSC ring latency/throughput vs TCP loopback\n\
           arena   Bench 2: Bulk Data Arena + Copy-Before-Validate GB/s (4 KiB..4 MiB)\n\
           hcmd    Bench 3: HCMD binary command stream encode & zero-copy parse (10k cmds)\n\
           gpu     Bench 4: Live host GPU end-to-end (COHERENT_SHM + async + sync_slots)\n\
         \n\
         Flags:\n\
           --quick        Reduced iteration counts for fast CI smoke runs\n\
           --json [PATH]  Emit JSON report to PATH (or stdout if PATH omitted)"
    );
}

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();

    let mut selection = SuiteSelection::All;
    let mut quick = false;
    let mut json_stdout = false;
    let mut json_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1).peekable();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "all" => selection = SuiteSelection::All,
            "ring" | "ring-latency" | "ring-throughput" => selection = SuiteSelection::Ring,
            "arena" | "arena-bandwidth" => selection = SuiteSelection::Arena,
            "hcmd" => selection = SuiteSelection::Hcmd,
            "gpu" | "zero-copy-mem" => selection = SuiteSelection::Gpu,
            "--quick" => quick = true,
            "--json" => {
                if args.peek().is_some_and(|next| !next.starts_with('-')) {
                    if let Some(p) = args.next() {
                        json_path = Some(PathBuf::from(p));
                        continue;
                    }
                }
                json_stdout = true;
            }
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_usage();
                return ExitCode::FAILURE;
            }
        }
    }

    let mut report = FullBenchReport {
        ring: None,
        arena: None,
        hcmd: None,
        gpu: None,
    };

    if matches!(selection, SuiteSelection::All | SuiteSelection::Ring) {
        let cfg = if quick {
            RingBenchConfig::quick()
        } else {
            RingBenchConfig::standard()
        };
        match bench_ring::run(cfg) {
            Ok(r) => report.ring = Some(r),
            Err(e) => {
                eprintln!("Bench 1 (ring) failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if matches!(selection, SuiteSelection::All | SuiteSelection::Arena) {
        match bench_arena::run(quick) {
            Ok(r) => report.arena = Some(r),
            Err(e) => {
                eprintln!("Bench 2 (arena) failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if matches!(selection, SuiteSelection::All | SuiteSelection::Hcmd) {
        match bench_hcmd::run(quick) {
            Ok(r) => report.hcmd = Some(r),
            Err(e) => {
                eprintln!("Bench 3 (hcmd) failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if matches!(selection, SuiteSelection::All | SuiteSelection::Gpu) {
        match bench_gpu::run(quick) {
            Ok(r) => report.gpu = Some(r),
            Err(e) => {
                eprintln!("Bench 4 (gpu) failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(path) = json_path {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => {
                if let Err(e) = std::fs::write(&path, s) {
                    eprintln!("Failed to write JSON report to {}: {e}", path.display());
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize JSON report: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if json_stdout {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("Failed to serialize JSON report: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        print_markdown_report(&report);
    }

    ExitCode::SUCCESS
}

fn print_markdown_report(report: &FullBenchReport) {
    println!("# Helios Benchmark Results\n");

    if let Some(ref r) = report.ring {
        println!("## Bench 1: SHM Lock-Free SPSC Ring vs TCP Loopback (`AF_INET`)\n");
        println!("| Metric | Helios SHM Ring | TCP Loopback Baseline | Speedup |");
        println!("| :--- | ---: | ---: | ---: |");
        println!(
            "| Sync Ping-Pong RTT (p50) | {:.2} µs ({} ns) | {:.2} µs ({} ns) | **{:.1}×** |",
            r.shm_rtt.p50_us(),
            r.shm_rtt.p50_ns,
            r.tcp_rtt.p50_us(),
            r.tcp_rtt.p50_ns,
            r.rtt_speedup_p50_x
        );
        println!(
            "| Sync Ping-Pong RTT (p95) | {:.2} µs ({} ns) | {:.2} µs ({} ns) | {:.1}× |",
            r.shm_rtt.p95_us(),
            r.shm_rtt.p95_ns,
            r.tcp_rtt.p95_us(),
            r.tcp_rtt.p95_ns,
            if r.shm_rtt.p95_ns > 0 {
                r.tcp_rtt.p95_ns as f64 / r.shm_rtt.p95_ns as f64
            } else {
                0.0
            }
        );
        println!(
            "| Sync Ping-Pong RTT (p99) | {:.2} µs ({} ns) | {:.2} µs ({} ns) | **{:.1}×** |",
            r.shm_rtt.p99_us(),
            r.shm_rtt.p99_ns,
            r.tcp_rtt.p99_us(),
            r.tcp_rtt.p99_ns,
            r.rtt_speedup_p99_x
        );
        println!(
            "| Async Enqueue Latency (p50 / p99) | {} ns / {} ns | — | — |",
            r.shm_async_1q_enqueue.p50_ns, r.shm_async_1q_enqueue.p99_ns
        );
        println!(
            "| Fire-and-Forget Throughput (1Q) | {:.2}M ops/s ({:.0} MB/s) | {:.2}M ops/s ({:.0} MB/s) | **{:.1}×** |",
            r.shm_async_1q_ops_per_sec / 1e6,
            r.shm_async_1q_mb_per_sec,
            r.tcp_pipelined_ops_per_sec / 1e6,
            r.tcp_pipelined_mb_per_sec,
            r.throughput_speedup_1q_x
        );
        println!(
            "| Fire-and-Forget Throughput (4Q Striped) | {:.2}M ops/s ({:.0} MB/s) | {:.2}M ops/s ({:.0} MB/s) | **{:.1}×** |\n",
            r.shm_async_4q_ops_per_sec / 1e6,
            r.shm_async_4q_mb_per_sec,
            r.tcp_pipelined_ops_per_sec / 1e6,
            r.tcp_pipelined_mb_per_sec,
            r.throughput_speedup_4q_x
        );
    }

    if let Some(ref a) = report.arena {
        println!("## Bench 2: Bulk Data Arena + Copy-Before-Validate Throughput\n");
        println!("| Payload Size | Iterations | Throughput (GB/s) | Latency p50 / p99 |");
        println!("| :--- | ---: | ---: | ---: |");
        for s in &a.sizes {
            println!(
                "| G2H {} | {} | **{:.2} GB/s** | {:.2} µs / {:.2} µs |",
                s.label,
                s.iterations,
                s.throughput_gb_per_sec,
                s.transfer_latency.p50_us(),
                s.transfer_latency.p99_us()
            );
        }
        println!(
            "| G2H+H2G {} KiB Round-Trip (`FLAG_BULK_REF`) | {} | **{:.2} GB/s** (bidir) | {:.2} µs / {:.2} µs |\n",
            a.g2h_h2g_roundtrip.payload_bytes / 1024,
            a.g2h_h2g_roundtrip.iterations,
            a.g2h_h2g_roundtrip.bidirectional_gb_per_sec,
            a.g2h_h2g_roundtrip.rtt_latency.p50_us(),
            a.g2h_h2g_roundtrip.rtt_latency.p99_us()
        );
    }

    if let Some(ref h) = report.hcmd {
        println!(
            "## Bench 3: `HCMD` Command Stream Encode & Zero-Copy Parse ({} cmds/batch, {:.1} B/cmd)\n",
            h.cmds_per_batch, h.bytes_per_cmd
        );
        println!("| Stage | Commands / sec | Bandwidth | Batch Latency (p50 / p99) |");
        println!("| :--- | ---: | ---: | ---: |");
        println!(
            "| Guest `CmdStreamWriter` Encode | **{:.2}M cmds/s** | {:.0} MB/s | {:.1} µs / {:.1} µs |",
            h.encode_cmds_per_sec / 1e6,
            h.encode_mb_per_sec,
            h.encode_batch_latency.p50_us(),
            h.encode_batch_latency.p99_us()
        );
        println!(
            "| Host `CmdStreamReader` Zero-Copy Parse | **{:.2}M cmds/s** | {:.0} MB/s | {:.1} µs / {:.1} µs |\n",
            h.parse_cmds_per_sec / 1e6,
            h.parse_mb_per_sec,
            h.parse_batch_latency.p50_us(),
            h.parse_batch_latency.p99_us()
        );
    }

    if let Some(ref g) = report.gpu {
        println!(
            "## Bench 4: Live Host GPU End-to-End (`{}`, `COHERENT_SHM={}`, `robustness2={}`, slab={} MiB)\n",
            g.gpu_name, g.coherent_shm_active, g.robustness2_enabled, g.super_slab_size_mib
        );
        println!("| Metric | Measured Value | Baseline / Comparison |");
        println!("| :--- | ---: | ---: |");
        println!(
            "| `HostStatusBlock.sync_slots` `fence_epoch` Poll (p50 / p99) | **{} ns / {} ns** | ~15 ns target |",
            g.sync_slot_poll_latency.p50_ns, g.sync_slot_poll_latency.p99_ns
        );
        if let (Some(a), Some(s)) = (
            g.async_create_buffer_ops_per_sec,
            g.sync_create_buffer_ops_per_sec,
        ) {
            println!(
                "| Live SHM `vkCreateBuffer`/`Destroy` (Async vs Sync) | **{:.1}k ops/s** (async) | {:.1}k ops/s (sync) — **{:.1}×** |",
                a / 1e3,
                s / 1e3,
                g.async_vs_sync_speedup_x.unwrap_or(0.0)
            );
        }
        if let (Some(ref brtt), Some(bgb)) =
            (&g.live_bulk_spillover_rtt, g.live_bulk_spillover_gb_per_sec)
        {
            println!(
                "| Live SHM {} KiB G2H+H2G Bulk Spillover (C2) | **{:.2} GB/s** (p50 {:.1} µs) | p99 {:.1} µs (bit-exact) |",
                g.live_bulk_spillover_bytes / 1024,
                bgb,
                brtt.p50_us(),
                brtt.p99_us()
            );
        }
        if let (Some(ref c), Some(ref st)) = (&g.coherent_shm_compute, &g.staged_compute) {
            println!(
                "| {} KiB Vulkan 1.3 Compute (`COHERENT_SHM` vs Staged, p50) | **{:.1} µs** (p99 {:.1} µs) | {:.1} µs (p99 {:.1} µs) — **{:.2}×** |",
                g.compute_payload_bytes / 1024,
                c.p50_us(),
                c.p99_us(),
                st.p50_us(),
                st.p99_us(),
                g.coherent_vs_staged_speedup_p50_x.unwrap_or(0.0)
            );
        }
        if let (Some(ref gfx), Some(fps)) =
            (&g.graphics_triangle_readback_shm, g.graphics_triangle_fps)
        {
            println!(
                "| {} Graphics Render-Pass + Triangle + `ReadbackShm` | **{:.1} µs** p50 ({:.0} FPS) | p99 {:.1} µs (golden pixels={}) |",
                g.graphics_frame_resolution,
                gfx.p50_us(),
                fps,
                gfx.p99_us(),
                g.graphics_golden_pixels_verified
            );
        }
        if let Some(ref note) = g.note {
            println!("\n> Note: {note}");
        }
        println!();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_bench_report_serializes_and_renders_markdown() {
        let empty = FullBenchReport {
            ring: None,
            arena: None,
            hcmd: None,
            gpu: None,
        };
        let json = serde_json::to_string(&empty).unwrap();
        assert_eq!(json, "{}");
        print_markdown_report(&empty);
    }
}
