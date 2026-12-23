//! `helios-host` out-of-process multi-VM Vulkan 1.3 GPU daemon.

use helios_host::capabilities::SandboxMode;
use helios_host::control_api::{spawn_control_api_server, VmRegistry};
use helios_host::server::{
    create_shm_host_session, run_shm_session, spawn_tcp_listener, HostConfig, HostServices,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

fn print_usage() {
    println!(
        "helios-host — Helios Out-of-Process Multi-VM Vulkan 1.3 GPU Daemon\n\
         \n\
         OPTIONS:\n\
         \x20 --shm-path <PATH>             SHM ivshmem backing file (e.g. /dev/shm/helios/vm.shm)\n\
         \x20 --shm-size-mib <MIB>          SHM size in MiB (64..=4096, default 256)\n\
         \x20 --queues <N>                  SPSC queue pairs (1..=8, default 4)\n\
         \x20 --tcp-bind <HOST:PORT>        Fallback TCP listener (default 127.0.0.1:9456; 'none' to disable)\n\
         \x20 --vsock-port <PORT>           Linux AF_VSOCK port (default 9455; 'none' to disable)\n\
         \x20 --control-bind <HOST:PORT>    HTTP Control API bind (default 127.0.0.1:9454; 'none' to disable)\n\
         \x20 --worker-vm <ID>              Run as an isolated process-per-vm worker for a single VM\n\
         \x20 --sandbox-mode <MODE>         'in-process' (default) or 'process-per-vm'\n\
         \x20 --multi-tenant                Enforce strict multi-tenant BDA isolation policy\n\
         \x20 --gpu-index <IDX|auto>        Host GPU index (default 'auto': most free VRAM, PCI tie-break)\n\
         \x20 --vram-soft-mib <MIB>         Per-VM soft VRAM limit in MiB (default 4096)\n\
         \x20 --vram-hard-mib <MIB>         Per-VM hard VRAM limit in MiB (default 8192)\n\
         \x20 --present-sock <PATH>         Zero-copy HPRS socket (default /run/helios/present.sock)\n\
         \x20 --cache-dir <PATH>            Shared BLAKE3 pipeline cache directory\n\
         \x20 --vm-id <ID>                  VM identifier for SHM session\n\
         \x20 -h, --help                    Print this help message"
    );
}

fn parse_config() -> Result<Option<HostConfig>, String> {
    let mut cfg = HostConfig::default();

    // Environment defaults (Spec 05 §4.2).
    if let Ok(v) = std::env::var("HELIOS_TCP_BIND") {
        cfg.tcp_bind = if v.eq_ignore_ascii_case("none") || v.is_empty() {
            None
        } else {
            Some(v)
        };
    }
    if let Ok(v) = std::env::var("HELIOS_VSOCK_PORT") {
        cfg.vsock_port = if v.eq_ignore_ascii_case("none") || v.is_empty() {
            None
        } else {
            Some(
                v.parse()
                    .map_err(|_| format!("bad HELIOS_VSOCK_PORT '{v}'"))?,
            )
        };
    }
    if let Ok(v) = std::env::var("HELIOS_REQUIRE_TLS") {
        cfg.require_tls = matches!(v.as_str(), "1" | "true" | "TRUE");
    }
    if let Ok(v) = std::env::var("HELIOS_TLS_CERT") {
        if !v.is_empty() {
            cfg.tls_cert_path = Some(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HELIOS_TLS_KEY") {
        if !v.is_empty() {
            cfg.tls_key_path = Some(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HELIOS_CONTROL_BIND") {
        cfg.control_bind = if v.eq_ignore_ascii_case("none") || v.is_empty() {
            None
        } else {
            Some(v)
        };
    }
    if let Ok(v) = std::env::var("HELIOS_PRESENT_SOCK") {
        cfg.present_sock_path = if v.eq_ignore_ascii_case("none") || v.is_empty() {
            None
        } else {
            Some(PathBuf::from(v))
        };
    }
    if let Ok(v) = std::env::var("HELIOS_PIPELINE_CACHE_DIR") {
        if !v.is_empty() {
            cfg.cache_root = Some(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HELIOS_SANDBOX_MODE") {
        if !v.is_empty() {
            cfg.sandbox_mode = SandboxMode::parse(&v)?;
        }
    }
    if let Ok(v) = std::env::var("HELIOS_AUTH_SECRET").or_else(|_| std::env::var("HELIOS_SECRET")) {
        if !v.is_empty() {
            cfg.auth_secret = Some(v.into_bytes());
        }
    }
    if let Ok(v) = std::env::var("HELIOS_GPU_INDEX") {
        let trimmed = v.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            cfg.gpu_index = trimmed
                .parse()
                .map_err(|_| format!("bad HELIOS_GPU_INDEX '{v}'"))?;
            cfg.gpu_index_explicit = true;
        }
    }

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--shm-path" => {
                cfg.shm_path = Some(PathBuf::from(
                    args.next().ok_or("--shm-path requires a value")?,
                ));
            }
            "--shm-size-mib" => {
                let mib: u64 = args
                    .next()
                    .ok_or("--shm-size-mib requires a value")?
                    .parse()
                    .map_err(|_| "invalid --shm-size-mib")?;
                cfg.shm_size_bytes = mib.clamp(64, 4096) * 1024 * 1024;
            }
            "--queues" => {
                cfg.shm_queues = args
                    .next()
                    .ok_or("--queues requires a value")?
                    .parse()
                    .map_err(|_| "invalid --queues")?;
            }
            "--tcp-bind" => {
                let v = args.next().ok_or("--tcp-bind requires a value")?;
                cfg.tcp_bind = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(v)
                };
            }
            "--vsock-port" => {
                let v = args.next().ok_or("--vsock-port requires a value")?;
                cfg.vsock_port = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(v.parse().map_err(|_| "invalid --vsock-port")?)
                };
            }
            "--control-bind" => {
                let v = args.next().ok_or("--control-bind requires a value")?;
                cfg.control_bind = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(v)
                };
            }
            "--worker-vm" => {
                let id = args.next().ok_or("--worker-vm requires a value")?;
                cfg.vm_id = id.clone();
                cfg.worker_vm = Some(id);
                cfg.sandbox_mode = SandboxMode::ProcessPerVm;
            }
            "--sandbox-mode" => {
                let v = args.next().ok_or("--sandbox-mode requires a value")?;
                cfg.sandbox_mode = SandboxMode::parse(&v)?;
            }
            "--multi-tenant" => cfg.multi_tenant = true,
            "--gpu-index" => {
                let v = args.next().ok_or("--gpu-index requires a value")?;
                if v.eq_ignore_ascii_case("auto") {
                    cfg.gpu_index_explicit = false;
                } else {
                    cfg.gpu_index = v.parse().map_err(|_| "invalid --gpu-index")?;
                    cfg.gpu_index_explicit = true;
                }
            }
            "--vram-soft-mib" => {
                let mib: u64 = args
                    .next()
                    .ok_or("--vram-soft-mib requires a value")?
                    .parse()
                    .map_err(|_| "invalid --vram-soft-mib")?;
                cfg.vram_soft_limit_bytes = mib * 1024 * 1024;
            }
            "--vram-hard-mib" => {
                let mib: u64 = args
                    .next()
                    .ok_or("--vram-hard-mib requires a value")?
                    .parse()
                    .map_err(|_| "invalid --vram-hard-mib")?;
                cfg.vram_hard_limit_bytes = mib * 1024 * 1024;
            }
            "--present-sock" => {
                let v = args.next().ok_or("--present-sock requires a value")?;
                cfg.present_sock_path = if v.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
            }
            "--cache-dir" => {
                cfg.cache_root = Some(PathBuf::from(
                    args.next().ok_or("--cache-dir requires a value")?,
                ));
            }
            "--vm-id" => {
                cfg.vm_id = args.next().ok_or("--vm-id requires a value")?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(Some(cfg))
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let cfg = match parse_config() {
        Ok(Some(c)) => c,
        Ok(None) => return,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };

    #[cfg(target_os = "linux")]
    if cfg.worker_vm.is_some() {
        // Apply `PR_SET_NO_NEW_PRIVS` strictly inside the isolated per-VM worker process
        // (leaving the supervisor process able to spawn additional VM workers).
        helios_host::server::apply_process_sandbox_hardening();
    }

    let services = match HostServices::new(cfg.clone()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("helios-host startup failed: {e}");
            std::process::exit(1);
        }
    };

    for g in services.vk_instance.gpus() {
        let pci = g
            .pci_bus_info
            .map(|(dom, bus, dev, func)| format!("{dom:04x}:{bus:02x}:{dev:02x}.{func}"))
            .unwrap_or_else(|| "none".to_string());
        let free_mib = services.vk_instance.query_gpu_free_vram_bytes(g) / (1024 * 1024);
        let total_mib = g.device_local_vram_bytes / (1024 * 1024);
        log::info!(
            "helios-host enumerated GPU[{}]: {} (pci={}, vendor={:?}, vram_free={}/{} MiB)",
            g.gpu_index,
            g.device_name,
            pci,
            g.vendor,
            free_mib,
            total_mib
        );
    }

    let gpu = services.vk_instance.select_gpu(services.cfg.gpu_index);
    let selected_pci = gpu
        .pci_bus_info
        .map(|(dom, bus, dev, func)| format!("{dom:04x}:{bus:02x}:{dev:02x}.{func}"))
        .unwrap_or_else(|| "none".to_string());
    let selected_free_mib = services.vk_instance.query_gpu_free_vram_bytes(gpu) / (1024 * 1024);
    let selected_total_mib = gpu.device_local_vram_bytes / (1024 * 1024);
    let sel_mode = if services.cfg.gpu_index_explicit {
        "explicit"
    } else {
        "auto-vram"
    };
    log::info!(
        "helios-host initialized on GPU[{}]: {} (pci={}, selection={}, vram_free={}/{} MiB, vendor={:?}, ext_mem_host={}, robustness2={}, bda_allowed={}, worker_vm={:?})",
        gpu.gpu_index,
        gpu.device_name,
        selected_pci,
        sel_mode,
        selected_free_mib,
        selected_total_mib,
        gpu.vendor,
        gpu.supports_external_memory_host,
        gpu.supports_robustness2,
        gpu.bda_allowed(cfg.sandbox_mode, cfg.multi_tenant),
        cfg.worker_vm
    );

    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    let registry = Arc::new(VmRegistry::new());

    // Isolated `--worker-vm` mode skips network listeners and runs ONLY its assigned SHM VM!
    if cfg.worker_vm.is_none() {
        if let Some(ref bind) = cfg.control_bind {
            match spawn_control_api_server(
                bind,
                Arc::clone(&services),
                Arc::clone(&registry),
                Arc::clone(&stop),
            ) {
                Ok((_, h)) => threads.push(h),
                Err(e) => {
                    eprintln!("HTTP Control API error: {e}");
                    std::process::exit(1);
                }
            }
        }

        if let Some(ref bind) = cfg.tcp_bind {
            match spawn_tcp_listener(bind, Arc::clone(&services), Arc::clone(&stop)) {
                Ok(h) => threads.push(h),
                Err(e) => {
                    eprintln!("TCP listener error: {e}");
                    std::process::exit(1);
                }
            }
        }

        #[cfg(target_os = "linux")]
        if let Some(port) = cfg.vsock_port {
            match helios_host::server::spawn_vsock_listener(
                port,
                Arc::clone(&services),
                Arc::clone(&stop),
            ) {
                Ok(h) => threads.push(h),
                Err(e) => log::info!("AF_VSOCK skipped ({e})"),
            }
        }
    }

    if let Some(ref shm_path) = cfg.shm_path {
        let shm_host = match create_shm_host_session(shm_path, cfg.shm_size_bytes, cfg.shm_queues) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("SHM init error: {e}");
                std::process::exit(1);
            }
        };
        log::info!(
            "helios-host SHM session active at {} ({} MiB, {} queues)",
            shm_path.display(),
            cfg.shm_size_bytes / (1024 * 1024),
            cfg.shm_queues
        );
        if let Err(e) = run_shm_session(
            shm_host,
            cfg.vm_id.clone(),
            Arc::clone(&services),
            Arc::clone(&stop),
        ) {
            eprintln!("SHM session error: {e}");
        }
    } else if !threads.is_empty() {
        while !stop.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    stop.store(true, Ordering::Release);
    for h in threads {
        let _ = h.join();
    }
}
