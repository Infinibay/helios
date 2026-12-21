//! `helios-guest-agent`: multi-process SHM queue and `COHERENT_SHM` super-slab lease broker
//! for Helios Linux and Windows guests (Specs 02 §7.2 & 04 §4.3).
//!
//! - Linux: opens QEMU `ivshmem` BAR2 (`/dev/helios-shm0` or PCI `1af4:1110` `resource2`),
//!   listens on `/run/helios/guest-broker.sock` (`0660`), passes the BAR2 FD via `SCM_RIGHTS`
//!   plus a disjoint `(queue_id, slab_id)` lease per Vulkan/CUDA process, and directs overflow
//!   processes to `AF_VSOCK` (`2:9455`).
//! - Windows: coordinates `\\.\pipe\helios-shm-broker` leases for 64-bit processes using
//!   Red Hat `ivshmem.sys` and directs secondary / 32-bit WOW64 processes to `viosock`.

#![deny(unsafe_op_in_unsafe_fn)]

mod broker;

fn print_usage() {
    eprintln!(
        "helios-guest-agent — Helios multi-process SHM queue & super-slab lease broker\n\
         \n\
         USAGE:\n\
         \thelios-guest-agent [--socket <PATH_OR_PIPE>] [--shm <SHM_PATH>]\n\
         \n\
         OPTIONS:\n\
         \t--socket <PATH>  Unix socket path (default: /run/helios/guest-broker.sock)\n\
         \t                 or Windows Named Pipe (default: \\\\.\\pipe\\helios-shm-broker)\n\
         \t--shm <PATH>     Explicit SHM BAR2 / /dev/helios-shm0 path (Unix only)\n\
         \t-h, --help       Show this help message"
    );
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let mut args = std::env::args().skip(1);
    let mut socket_arg: Option<String> = None;
    let mut shm_arg: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--socket" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --socket requires an argument");
                    std::process::exit(2);
                };
                socket_arg = Some(val);
            }
            "--shm" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --shm requires an argument");
                    std::process::exit(2);
                };
                shm_arg = Some(val);
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                print_usage();
                std::process::exit(2);
            }
        }
    }

    #[cfg(unix)]
    {
        let sock = socket_arg.unwrap_or_else(|| "/run/helios/guest-broker.sock".to_owned());
        let shm_path = shm_arg.as_deref().map(std::path::Path::new);
        if let Err(e) = broker::unix_server::run(std::path::Path::new(&sock), shm_path) {
            log::error!("helios-guest-agent exited: {e}");
            std::process::exit(1);
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = shm_arg;
        let pipe = socket_arg.unwrap_or_else(|| r"\\.\pipe\helios-shm-broker".to_owned());
        if let Err(e) = broker::windows_server::run_service_or_console(&pipe) {
            log::error!("helios-guest-agent exited: {e}");
            std::process::exit(1);
        }
    }

    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = (socket_arg, shm_arg);
        log::error!("helios-guest-agent is unsupported on this OS");
        std::process::exit(1);
    }
}
